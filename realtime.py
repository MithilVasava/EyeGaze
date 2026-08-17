import os
import time
import argparse
from collections import deque

import cv2
import numpy as np
import torch

from gaze import config
from gaze.model import build_model
from gaze.extraction import FaceExtractor, open_camera
from gaze.preprocessing import build_model_inputs

CALIB_POINTS = [(0.08, 0.08), (0.5, 0.08), (0.92, 0.08),
                (0.08, 0.5), (0.5, 0.5), (0.92, 0.5),
                (0.08, 0.92), (0.5, 0.92), (0.92, 0.92)]


class PolyCalibration:
    def __init__(self):
        self.coef = None

    @staticmethod
    def _design(p):
        x, y = p[:, 0], p[:, 1]
        return np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=1)

    def fit(self, preds, targets):
        P, T = np.asarray(preds, np.float64), np.asarray(targets, np.float64)
        if len(P) < 6:
            X = np.stack([np.ones(len(P)), P[:, 0], P[:, 1]], axis=1)
            coef, *_ = np.linalg.lstsq(X, T, rcond=None)
            self.coef = ("linear", coef)
        else:
            coef, *_ = np.linalg.lstsq(self._design(P), T, rcond=None)
            self.coef = ("poly", coef)
        resid = np.linalg.norm(self.apply_batch(P) - T, axis=1).mean()
        return resid

    def apply_batch(self, P):
        kind, coef = self.coef
        X = (np.stack([np.ones(len(P)), P[:, 0], P[:, 1]], axis=1)
             if kind == "linear" else self._design(P))
        return X @ coef

    def apply(self, p):
        if self.coef is None:
            return p
        return np.clip(self.apply_batch(np.asarray(p, np.float64)[None])[0], 0.0, 1.0)

    def save(self, path):
        if self.coef:
            np.savez(path, kind=self.coef[0], coef=self.coef[1])

    def load(self, path):
        if os.path.exists(path):
            d = np.load(path, allow_pickle=True)
            self.coef = (str(d["kind"]), d["coef"])
            return True
        return False


def draw_cursor(canvas, pt, trail, show_trail):
    if show_trail and len(trail) > 1:
        for i, p in enumerate(trail):
            f = i / len(trail)
            cv2.circle(canvas, p, int(3 + 10 * f), (int(200 * f), 90, int(230 * (1 - f))),
                       -1, cv2.LINE_AA)
    cv2.circle(canvas, pt, 26, (0, 235, 255), 2, cv2.LINE_AA)
    cv2.circle(canvas, pt, 6, (0, 235, 255), -1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--model_path", default=config.DEFAULT_LANDMARKER_PATH)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--screen_w", type=int, required=True)
    ap.add_argument("--screen_h", type=int, required=True)
    ap.add_argument("--smoothing", type=float, default=0.75,
                    help="0 = raw and jittery, 0.9 = very smooth but laggy")
    ap.add_argument("--calibration", default="calibration.npz")
    ap.add_argument("--delegate", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--backend", default=None, choices=["auto", "tasks", "mesh"],
                    help="defaults to whatever backend the checkpoint was trained with")
    args = ap.parse_args()

    device = (torch.device("cuda") if torch.cuda.is_available()
              else torch.device("mps") if torch.backends.mps.is_available()
              else torch.device("cpu"))

    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(dropout=ck.get("dropout", 0.3)).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    pose_mean = np.asarray(ck["pose_mean"], dtype=np.float32)
    pose_std = np.asarray(ck["pose_std"], dtype=np.float32)
    print(f"loaded epoch {ck.get('epoch')} · val {ck.get('val_px', float('nan')):.1f}px · {device}")

    calib = PolyCalibration()
    if calib.load(args.calibration):
        print(f"calibration loaded from {args.calibration}")
    else:
        print("no calibration yet — press 'c' once the window opens")

    backend = args.backend or ck.get("backend", "auto")
    extractor = FaceExtractor(args.model_path, backend=backend, delegate=args.delegate)
    if ck.get("backend") and extractor.backend != ck["backend"]:
        print(f"WARNING: checkpoint was trained with backend '{ck['backend']}' but "
              f"'{extractor.backend}' is active. Head-pose values differ between "
              f"backends; accuracy will suffer.")
    cap = open_camera(args.camera)

    W, H = args.screen_w, args.screen_h
    win = "Gaze"
    cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    smoothed = None
    trail = deque(maxlen=32)
    show_trail = show_debug = False
    fps_hist = deque(maxlen=30)
    prev = time.time()

    calibrating = False
    calib_idx = 0
    calib_buf = []
    calib_pairs = []
    hold_start = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = extractor.extract(cv2.flip(frame, 1))

        canvas = np.full((H, W, 3), 20, np.uint8)
        raw = None

        if res is not None:
            with torch.no_grad():
                out = model(*build_model_inputs(res, pose_mean, pose_std, device))
            raw = out.cpu().numpy()[0]
            shown = calib.apply(raw)
            smoothed = shown if smoothed is None else args.smoothing * smoothed + (1 - args.smoothing) * shown
            pt = (int(np.clip(smoothed[0], 0, 1) * W), int(np.clip(smoothed[1], 0, 1) * H))
            trail.append(pt)
            if not calibrating:
                draw_cursor(canvas, pt, trail, show_trail)
        else:
            cv2.putText(canvas, "no face detected", (W // 2 - 110, H // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 235), 2, cv2.LINE_AA)

        # ---- calibration flow: hold gaze on dot, auto-collect, auto-advance ----
        if calibrating:
            if calib_idx < len(CALIB_POINTS):
                tx, ty = CALIB_POINTS[calib_idx]
                cpt = (int(tx * W), int(ty * H))
                if hold_start is None:
                    hold_start = time.time()
                held = time.time() - hold_start

                cv2.circle(canvas, cpt, 34, (70, 70, 70), 2, cv2.LINE_AA)
                if held > 0.8 and raw is not None:
                    calib_buf.append(raw)
                    frac = min(1.0, (held - 0.8) / 1.2)
                    cv2.ellipse(canvas, cpt, (34, 34), -90, 0, int(360 * frac),
                                (0, 220, 90), 3, cv2.LINE_AA)
                    if frac >= 1.0:
                        calib_pairs.append((np.median(np.array(calib_buf), axis=0), (tx, ty)))
                        calib_buf, hold_start = [], None
                        calib_idx += 1
                cv2.circle(canvas, cpt, 10, (0, 0, 235), -1, cv2.LINE_AA)
                cv2.circle(canvas, cpt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.putText(canvas, f"look at the dot   {calib_idx + 1}/{len(CALIB_POINTS)}",
                            (W // 2 - 150, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (235, 235, 235), 1, cv2.LINE_AA)
            else:
                P = np.array([p for p, _ in calib_pairs])
                T = np.array([t for _, t in calib_pairs])
                resid = calib.fit(P, T)
                calib.save(args.calibration)
                print(f"calibrated · mean residual {resid:.3f} "
                      f"({resid * np.hypot(W, H):.0f}px) · saved to {args.calibration}")
                calibrating = False
                calib_idx, calib_pairs, hold_start = 0, [], None

        now = time.time()
        fps_hist.append(1.0 / max(now - prev, 1e-6)); prev = now
        cv2.putText(canvas, f"{sum(fps_hist) / len(fps_hist):.0f} fps", (W - 110, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (130, 130, 130), 1, cv2.LINE_AA)

        if show_debug and res is not None:
            prev_img = cv2.resize(cv2.flip(frame, 1), (256, 144))
            canvas[H - 160:H - 16, 16:272] = prev_img
            lines = [f"raw   {raw[0]:.3f}, {raw[1]:.3f}",
                     f"shown {smoothed[0]:.3f}, {smoothed[1]:.3f}",
                     f"pose  {res.yaw:+.1f} {res.pitch:+.1f} {res.roll:+.1f}",
                     f"calib {'on' if calib.coef else 'off'}"]
            for i, t in enumerate(lines):
                cv2.putText(canvas, t, (16, 40 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (150, 210, 245), 1, cv2.LINE_AA)

        if not calibrating:
            cv2.putText(canvas, "c calibrate   x clear   h trail   d debug   q quit",
                        (16, H - 180 if show_debug else H - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (95, 95, 95), 1, cv2.LINE_AA)

        cv2.imshow(win, canvas)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("c") and not calibrating:
            calibrating, calib_idx, calib_pairs, calib_buf, hold_start = True, 0, [], [], None
        elif k == ord("x"):
            calib.coef = None
            if os.path.exists(args.calibration):
                os.remove(args.calibration)
            print("calibration cleared")
        elif k == ord("h"):
            show_trail = not show_trail; trail.clear()
        elif k == ord("d"):
            show_debug = not show_debug

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()


if __name__ == "__main__":
    main()