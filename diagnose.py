import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from gaze import config
from gaze.dataset import GazeDataset
from gaze.model import build_model
from gaze.extraction import FaceExtractor, open_camera
from gaze.preprocessing import build_model_inputs


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(dropout=ck.get("dropout", 0.3)).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return (model, np.asarray(ck["pose_mean"], dtype=np.float32),
            np.asarray(ck["pose_std"], dtype=np.float32))


def check_spread(model, loader, device):
    preds, targs = [], []
    with torch.no_grad():
        for b in loader:
            p = model(b["left_eye"].to(device), b["right_eye"].to(device),
                      b["face"].to(device), b["pose"].to(device))
            preds.append(p.cpu()); targs.append(b["target"])
    preds, targs = torch.cat(preds).numpy(), torch.cat(targs).numpy()

    print("\n=== 1. PREDICTION SPREAD ===")
    print(f"{'':10}{'pred mean':>12}{'pred std':>12}{'target std':>12}{'ratio':>9}")
    healthy = True
    for i, ax in enumerate("xy"):
        ps, ts = preds[:, i].std(), targs[:, i].std()
        ratio = ps / ts if ts else 0
        healthy &= ratio > 0.55
        print(f"{ax:10}{preds[:, i].mean():12.3f}{ps:12.3f}{ts:12.3f}{ratio:9.2f}")

    if healthy:
        print("OK: predictions vary about as much as the targets.")
    else:
        print("PROBLEM: predictions are far flatter than the targets — the model is\n"
              "collapsing toward the mean. More data (especially more sessions),\n"
              "longer training, or lower dropout are the levers; the UI is not at fault.")
    return preds, targs


def check_regions(preds, targs, sw=1920, sh=1080):
    print("\n=== 2. PER-REGION ERROR (px) ===")
    err = np.sqrt(((preds[:, 0] - targs[:, 0]) * sw) ** 2 +
                  ((preds[:, 1] - targs[:, 1]) * sh) ** 2)
    edges = [0, 1 / 3, 2 / 3, 1.001]
    grid = np.full((3, 3), np.nan)
    for r in range(3):
        for c in range(3):
            m = ((targs[:, 1] >= edges[r]) & (targs[:, 1] < edges[r + 1]) &
                 (targs[:, 0] >= edges[c]) & (targs[:, 0] < edges[c + 1]))
            if m.sum():
                grid[r, c] = err[m].mean()

    for r in range(3):
        print("   " + "".join(f"{grid[r, c]:9.0f}" if not np.isnan(grid[r, c]) else f"{'--':>9}"
                              for c in range(3)))
    print(f"   overall {np.nanmean(err):.0f}px   worst cell {np.nanmax(grid):.0f}px")
    if np.nanmax(grid) > 2.2 * np.nanmin(grid):
        print("   Note: error is quite uneven — the weak regions likely need more samples.")


def check_live(model, pose_mean, pose_std, ds, model_path, camera, device, n_frames=60, delegate="cpu", backend="auto"):
    print("\n=== 3. LIVE VS TRAINING MATCH ===")
    try:
        extractor = FaceExtractor(model_path, backend=backend, delegate=delegate)
        cap = open_camera(camera)
    except Exception as e:
        print(f"skipped ({e})")
        return

    print(f"capturing {n_frames} live frames — look around the screen naturally...")
    poses, preds = [], []
    got = 0
    while got < n_frames:
        ok, frame = cap.read()
        if not ok:
            continue
        import cv2
        res = extractor.extract(cv2.flip(frame, 1))
        if res is None:
            continue
        poses.append(res.pose)
        with torch.no_grad():
            p = model(*build_model_inputs(res, pose_mean, pose_std, device))
        preds.append(p.cpu().numpy()[0])
        got += 1
    cap.release(); extractor.close()

    poses, preds = np.array(poses), np.array(preds)
    train_pose = np.array([[s["yaw"], s["pitch"], s["roll"]] for s in ds.samples], np.float32)

    print(f"\n{'':8}{'live mean':>12}{'train mean':>12}{'train std':>12}{'z-gap':>9}")
    for i, nm in enumerate(("yaw", "pitch", "roll")):
        lm, tm, ts = poses[:, i].mean(), train_pose[:, i].mean(), train_pose[:, i].std()
        z = abs(lm - tm) / (ts + 1e-6)
        print(f"{nm:8}{lm:12.2f}{tm:12.2f}{ts:12.2f}{z:9.2f}")
    print("z-gap above ~2 means you are sitting differently than during collection.")

    print(f"\nlive prediction spread: x std {preds[:, 0].std():.3f}, y std {preds[:, 1].std():.3f}")
    if preds[:, 0].std() < 0.05 and preds[:, 1].std() < 0.05:
        print("PROBLEM: predictions barely move on live input. If check 1 looked fine,\n"
              "the live setup differs from collection — re-collect a session in the\n"
              "conditions you actually use.")
    else:
        print("OK: live predictions vary.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--model_path", default=config.DEFAULT_LANDMARKER_PATH)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--split_by", default="block")
    ap.add_argument("--no_live", action="store_true")
    ap.add_argument("--delegate", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--backend", default="auto", choices=["auto", "tasks", "mesh"])
    args = ap.parse_args()

    device = (torch.device("cuda") if torch.cuda.is_available()
              else torch.device("mps") if torch.backends.mps.is_available()
              else torch.device("cpu"))

    ds = GazeDataset(args.root)
    _, _, test_idx = ds.grouped_split(split_by=args.split_by)
    loader = DataLoader(torch.utils.data.Subset(ds, test_idx), batch_size=64)

    model, pm, ps = load_model(args.checkpoint, device)
    preds, targs = check_spread(model, loader, device)

    sw = ds.samples[0]["screen_w"]; sh = ds.samples[0]["screen_h"]
    check_regions(preds, targs, sw, sh)

    if not args.no_live:
        check_live(model, pm, ps, ds, args.model_path, args.camera, device,
                   delegate=args.delegate, backend=args.backend)


if __name__ == "__main__":
    main()