
import os
import csv
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, Subset

from . import config
from .preprocessing import preprocess_eye, preprocess_face


class GazeDataset(Dataset):
    def __init__(self, root, csv_name="labels.csv", augment=False,
                 pose_stats=None, verbose=True, aug_strength=1.0):
        self.root = root
        self.csv_path = os.path.join(root, csv_name)
        self.augment = augment
        self.aug_strength = aug_strength
        self.samples = self._load(verbose)

        if pose_stats is None:
            poses = np.array([[s["yaw"], s["pitch"], s["roll"]] for s in self.samples],
                             dtype=np.float32)
            self.pose_mean = poses.mean(axis=0)
            self.pose_std = poses.std(axis=0) + 1e-6
        else:
            self.pose_mean, self.pose_std = pose_stats

    def _load(self, verbose):
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"No labels file at {self.csv_path}")

        samples, skipped = [], 0
        with open(self.csv_path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    s = {
                        "sample_id": int(row["sample_id"]),
                        "left_eye": row["left_eye"],
                        "right_eye": row["right_eye"],
                        "face": row["face"],
                        "target_x": float(row["target_x"]),
                        "target_y": float(row["target_y"]),
                        "yaw": float(row["yaw"]),
                        "pitch": float(row["pitch"]),
                        "roll": float(row["roll"]),
                        "screen_w": float(row.get("screen_w", 1920)),
                        "screen_h": float(row.get("screen_h", 1080)),
                        "backend": row.get("backend", "unknown"),
                        "session_id": row.get("session_id", "s0"),
                        "block_id": row.get("block_id", "b0"),
                    }
                except (KeyError, ValueError):
                    skipped += 1
                    continue
                samples.append(s)

        backends = {s["backend"] for s in samples}
        if verbose:
            print(f"[dataset] {len(samples)} samples from {self.csv_path}"
                  + (f" ({skipped} malformed rows skipped)" if skipped else ""))
            print(f"[dataset] extraction backend(s): {sorted(backends)}")
        if len(backends) > 1:
            raise ValueError(
                f"Dataset mixes extraction backends {sorted(backends)}. The backends "
                f"compute head pose differently, so their pose values are not "
                f"comparable and training on the mix will not work. Keep one backend "
                f"per dataset root.")
        self.backend = next(iter(backends))
        if not samples:
            raise ValueError(f"No usable rows in {self.csv_path}")
        return samples

    def __len__(self):
        return len(self.samples)

    def _read(self, rel_path):
        path = rel_path if os.path.isabs(rel_path) else os.path.join(self.root, rel_path)
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Missing image: {path}")
        return img

    def _augment(self, img):

        h, w = img.shape[:2]

        if self.aug_strength > 0 and np.random.rand() < 0.8:
            m = 0.04 * self.aug_strength          # max shift/zoom fraction
            dx, dy = (np.random.uniform(-m, m, 2) * [w, h]).astype(int)
            z = 1.0 + np.random.uniform(-m, m)
            cx, cy = w / 2 + dx, h / 2 + dy
            hw, hh = (w / 2) / z, (h / 2) / z
            x1, y1 = int(max(0, cx - hw)), int(max(0, cy - hh))
            x2, y2 = int(min(w, cx + hw)), int(min(h, cy + hh))
            if x2 - x1 > 8 and y2 - y1 > 8:
                img = cv2.resize(img[y1:y2, x1:x2], (w, h), interpolation=cv2.INTER_LINEAR)

        f = img.astype(np.float32)
        if np.random.rand() < 0.7:
            f *= np.random.uniform(1 - 0.25 * self.aug_strength, 1 + 0.25 * self.aug_strength)
        if np.random.rand() < 0.4:
            f += np.random.uniform(-18, 18) * self.aug_strength
        if np.random.rand() < 0.3:
            mean = f.mean()
            f = mean + (f - mean) * np.random.uniform(0.8, 1.25)
        if np.random.rand() < 0.25:
            f += np.random.normal(0, 5 * self.aug_strength, f.shape).astype(np.float32)
        f = np.clip(f, 0, 255).astype(np.uint8)

        if np.random.rand() < 0.15 * self.aug_strength:
            f = cv2.GaussianBlur(f, (3, 3), 0)
        return f

    def __getitem__(self, idx):
        s = self.samples[idx]
        left, right, face = (self._read(s["left_eye"]),
                             self._read(s["right_eye"]),
                             self._read(s["face"]))
        if self.augment:
            left, right, face = self._augment(left), self._augment(right), self._augment(face)

        pose = np.array([s["yaw"], s["pitch"], s["roll"]], dtype=np.float32)
        pose = (pose - self.pose_mean) / self.pose_std

        return {
            "left_eye": preprocess_eye(left),
            "right_eye": preprocess_eye(right),
            "face": preprocess_face(face),
            "pose": torch.from_numpy(pose).float(),
            "target": torch.tensor([s["target_x"], s["target_y"]], dtype=torch.float32),
            "screen_w": torch.tensor(s["screen_w"], dtype=torch.float32),
            "screen_h": torch.tensor(s["screen_h"], dtype=torch.float32),
        }

    def pose_stats(self):
        return self.pose_mean, self.pose_std

    # ------------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------------
    def grouped_split(self, val_frac=0.15, test_frac=0.15, split_by="block", seed=42):
        rng = np.random.RandomState(seed)

        if split_by == "random":
            idx = rng.permutation(len(self.samples))
            n_val, n_test = int(len(idx) * val_frac), int(len(idx) * test_frac)
            return (idx[n_val + n_test:].tolist(), idx[:n_val].tolist(),
                    idx[n_val:n_val + n_test].tolist())

        key = "session_id" if split_by == "session" else "block_id"
        groups = {}
        for i, s in enumerate(self.samples):
            groups.setdefault(s[key], []).append(i)

        names = sorted(groups)
        if split_by == "session" and len(names) < 3:
            print(f"WARNING: split_by=session needs >=3 sessions to make train/val/test; "
                  f"found {len(names)}. Falling back to block-level splitting. Collect "
                  f"more sessions (stand up and re-seat between them) for an honest metric.")
            return self.grouped_split(val_frac, test_frac, "block", seed)

        rng.shuffle(names)
        n_val = max(1, int(len(names) * val_frac))
        n_test = max(1, int(len(names) * test_frac))
        val_g, test_g, train_g = names[:n_val], names[n_val:n_val + n_test], names[n_val + n_test:]

        if split_by == "session" and len(train_g) < 2:
            print(f"\n  !! Only {len(train_g)} session(s) left for training after holding out "
                  f"{len(val_g)} for val and {len(test_g)} for test.\n"
                  f"     Training on a single sitting defeats the purpose of session splitting:\n"
                  f"     the model sees one head position and one lighting condition, so it\n"
                  f"     learns that sitting rather than gaze.\n"
                  f"     Either collect more sessions (5+ makes session splitting worthwhile),\n"
                  f"     or use --split_by block for now, which keeps all sessions in training\n"
                  f"     while still preventing frame-level leakage.\n")

        flat = lambda gs: [i for g in gs for i in groups[g]]
        train_idx, val_idx, test_idx = flat(train_g), flat(val_g), flat(test_g)
        print(f"[split] by {key}: {len(train_g)}/{len(val_g)}/{len(test_g)} groups -> "
              f"{len(train_idx)}/{len(val_idx)}/{len(test_idx)} samples")
        return train_idx, val_idx, test_idx


def make_subsets(root, csv_name="labels.csv", val_frac=0.15, test_frac=0.15,
                 split_by="block", seed=42, aug_strength=1.0):
    base = GazeDataset(root, csv_name, augment=False)
    train_idx, val_idx, test_idx = base.grouped_split(val_frac, test_frac, split_by, seed)

    train_ds = GazeDataset(root, csv_name, augment=True,
                           pose_stats=base.pose_stats(), verbose=False,
                           aug_strength=aug_strength)
    return (Subset(train_ds, train_idx), Subset(base, val_idx), Subset(base, test_idx),
            base.pose_stats())