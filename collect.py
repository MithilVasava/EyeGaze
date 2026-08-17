import os
import csv
import time
import argparse
from datetime import datetime

import cv2
import numpy as np

from gaze import config
from gaze.extraction import FaceExtractor, open_camera


def build_targets(grid, margin, rng):
    coords = np.linspace(margin, 1 - margin, grid)
    pts = [(float(x), float(y)) for y in coords for x in coords]
    rng.shuffle(pts)
    return pts


def next_sample_id(root):
    face_dir = os.path.join(root, "face")
    if not os.path.isdir(face_dir):
        return 1
    ids = [int(os.path.splitext(f)[0]) for f in os.listdir(face_dir)
           if f.endswith(".jpg") and os.path.splitext(f)[0].isdigit()]
    return max(ids, default=0) + 1


def draw_screen(w, h, target, collected, need, idx, total, paused, pose=None, session_n=0):
    canvas = np.full((h, w, 3), 18, np.uint8)
    tx, ty = int(target[0] * w), int(target[1] * h)

    progress = collected / need if need else 0
    cv2.circle(canvas, (tx, ty), 30, (60, 60, 60), 2, cv2.LINE_AA)
    if progress > 0:
        cv2.ellipse(canvas, (tx, ty), (30, 30), -90, 0, int(360 * progress),
                    (0, 220, 90), 3, cv2.LINE_AA)
    cv2.circle(canvas, (tx, ty), 9, (0, 0, 235), -1, cv2.LINE_AA)
    cv2.circle(canvas, (tx, ty), 3, (255, 255, 255), -1, cv2.LINE_AA)

    bar = f"Dot {idx + 1}/{total}   frames {collected}/{need}   session #{session_n}"
    cv2.putText(canvas, bar, (28, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
    if pose is not None:
        cv2.putText(canvas, f"yaw {pose[0]:+6.1f}  pitch {pose[1]:+6.1f}  roll {pose[2]:+6.1f}",
                    (28, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 190, 235), 1, cv2.LINE_AA)

    msg = "PAUSED - press SPACE to capture" if paused else "Keep your eyes on the dot"
    cv2.putText(canvas, msg, (28, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 210, 255) if paused else (150, 150, 150), 1, cv2.LINE_AA)
    cv2.putText(canvas, "SPACE pause/resume   r redo   s skip   q quit",
                (w - 430, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 110, 110), 1, cv2.LINE_AA)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data", help="dataset root (appended to on re-runs)")
    ap.add_argument("--model_path", default=config.DEFAULT_LANDMARKER_PATH)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--screen_w", type=int, required=True, help="LOGICAL screen width in px")
    ap.add_argument("--screen_h", type=int, required=True, help="LOGICAL screen height in px")
    ap.add_argument("--grid", type=int, default=config.GRID_SIZE)
    ap.add_argument("--frames_per_target", type=int, default=config.FRAMES_PER_TARGET)
    ap.add_argument("--warmup_frames", type=int, default=config.WARMUP_FRAMES)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--delegate", default="cpu", choices=["cpu", "gpu"],
                    help="MediaPipe backend; gpu can hard-crash on Apple Silicon")
    args = ap.parse_args()

    for sub in ("left_eye", "right_eye", "face"):
        os.makedirs(os.path.join(args.root, sub), exist_ok=True)

    csv_path = os.path.join(args.root, "labels.csv")
    fresh = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    csv_file = open(csv_path, "a", newline="")
    writer = csv.writer(csv_file)
    if fresh:
        writer.writerow(config.CSV_FIELDS)
        csv_file.flush()

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    prior_sessions = set()
    if not fresh:
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                prior_sessions.add(row.get("session_id", ""))

    rng = np.random.RandomState(args.seed if args.seed is not None else int(time.time()) % 2**31)
    targets = build_targets(args.grid, config.GRID_MARGIN, rng)
    sample_id = next_sample_id(args.root)

    extractor = FaceExtractor(args.model_path, delegate=args.delegate)
    cap = open_camera(args.camera)

    win = "Gaze Collection"
    cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print(f"\nSession {session_id} · {len(targets)} dots × {args.frames_per_target} frames "
          f"= up to {len(targets) * args.frames_per_target} samples")
    print(f"Previous sessions in this dataset: {len(prior_sessions)}")
    print("Sit comfortably. SPACE to begin.\n")

    total_saved = 0
    quit_all = False

    for t_idx, target in enumerate(targets):
        if quit_all:
            break

        block_id = f"{session_id}_b{t_idx:03d}"
        collected, warmed, paused = 0, 0, True
        last_pose = None

        while collected < args.frames_per_target:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)

            res = None
            if not paused:
                res = extractor.extract(frame)
                if res is not None:
                    last_pose = (res.yaw, res.pitch, res.roll)

            canvas = draw_screen(args.screen_w, args.screen_h, target, collected,
                                 args.frames_per_target, t_idx, len(targets), paused,
                                 last_pose, len(prior_sessions) + 1)
            if not paused and res is None:
                cv2.putText(canvas, "FACE NOT DETECTED", (28, 94),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

            cv2.imshow(win, canvas)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                quit_all = True
                break
            if key == ord("s"):
                break
            if key == ord("r"):
                collected, warmed = 0, 0
                continue
            if key == 32:
                paused = not paused
                warmed = 0
                continue

            if paused or res is None:
                continue

            if warmed < args.warmup_frames:
                warmed += 1
                continue

            name = f"{sample_id:07d}.jpg"
            rel = {k: os.path.join(k, name) for k in ("left_eye", "right_eye", "face")}
            cv2.imwrite(os.path.join(args.root, rel["left_eye"]), res.left_eye)
            cv2.imwrite(os.path.join(args.root, rel["right_eye"]), res.right_eye)
            cv2.imwrite(os.path.join(args.root, rel["face"]), res.face)

            writer.writerow([sample_id, rel["left_eye"], rel["right_eye"], rel["face"],
                             round(target[0], 5), round(target[1], 5),
                             res.yaw, res.pitch, res.roll,
                             args.screen_w, args.screen_h,
                             session_id, block_id, time.time()])
            csv_file.flush()

            sample_id += 1
            collected += 1
            total_saved += 1

    cap.release()
    csv_file.close()
    cv2.destroyAllWindows()
    extractor.close()

    print(f"\nSaved {total_saved} samples this session -> {args.root}")
    print(f"Dataset now spans {len(prior_sessions) + 1} session(s).")
    if len(prior_sessions) + 1 < 3:
        print("Run collect.py again on another occasion (re-seat, vary lighting) — "
              "3+ sessions let you validate on a held-out sitting, which is the metric "
              "that actually predicts real-world accuracy.")


if __name__ == "__main__":
    main()