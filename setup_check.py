import os
import sys
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="models/face_landmarker.task")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    ok = True

    print("--- packages ---")
    for mod in ("cv2", "numpy", "torch", "mediapipe"):
        try:
            m = __import__(mod)
            print(f"  {mod:12} {getattr(m, '__version__', '?')}")
        except ImportError:
            print(f"  {mod:12} MISSING  ->  pip install -r requirements.txt")
            ok = False
    if not ok:
        sys.exit(1)

    import cv2
    import torch

    print("\n--- device ---")
    if torch.cuda.is_available():
        print(f"  cuda ({torch.cuda.get_device_name(0)})")
    elif torch.backends.mps.is_available():
        print("  mps (Apple GPU)")
    else:
        print("  cpu — training will be slow but workable")

    print("\n--- landmarker model ---")
    if os.path.exists(args.model_path):
        print(f"  found: {args.model_path} ({os.path.getsize(args.model_path) / 1e6:.1f} MB)")
    else:
        print(f"  MISSING: {args.model_path}")
        print("  download it with:")
        print("    mkdir -p models && curl -L -o models/face_landmarker.task \\")
        print("      https://storage.googleapis.com/mediapipe-models/face_landmarker/"
              "face_landmarker/float16/1/face_landmarker.task")
        ok = False

    print("\n--- camera ---")
    from gaze import config
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"  cannot open camera {args.camera}")
        ok = False
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAPTURE_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAPTURE_HEIGHT)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"  delivers {w}x{h} (pipeline expects "
              f"{config.CAPTURE_WIDTH}x{config.CAPTURE_HEIGHT})")
        if (w, h) != (config.CAPTURE_WIDTH, config.CAPTURE_HEIGHT):
            print("  MISMATCH — set CAPTURE_WIDTH/HEIGHT in gaze/config.py to these")
            print("  values, then collect and train with that setting throughout.")
        cap.release()

    print("\n--- landmarker smoke test ---")
    if os.path.exists(args.model_path):
        try:
            import numpy as np
            from gaze.extraction import FaceExtractor
            ex = FaceExtractor(args.model_path, delegate="cpu")
            ex.extract(np.zeros((config.CAPTURE_HEIGHT, config.CAPTURE_WIDTH, 3), np.uint8))
            ex.close()
            print("  CPU delegate runs without crashing")
        except Exception as e:
            print(f"  FAILED: {e}")
            ok = False
    else:
        print("  skipped (model missing)")

    print("\n--- screen ---")
    try:
        import tkinter as tk
        r = tk.Tk(); r.withdraw()
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        r.destroy()
        print(f"  logical size {sw}x{sh}")
        print(f"  use:  --screen_w {sw} --screen_h {sh}")
    except Exception:
        print("  could not detect automatically; read it from System Settings > Displays")
        print("  (use the LOGICAL/scaled resolution, not the native panel pixel count)")

    print("\nready" if ok else "\nfix the items above first")


if __name__ == "__main__":
    main()