# Eye Gaze Estimation

Tracks where you're looking on screen from your webcam.
1) Data collection
2) Train
3) Track

## Setup

```bash
pip install -r requirements.txt

mkdir -p models && curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

python setup_check.py
```

`setup_check.py` tells you your screen size and which `--backend` works on your
machine. Use those values below.

## 1. Collect

```bash
python collect.py --root data --screen_w 1710 --screen_h 1107 --backend tasks
```
Adjust screen width and hight according to your specs.
49 dots, random order, ~2000 frames. Press SPACE starts and pauses, `r` redoes a dot, `s` skips, `q` quits (follow the instructions).

Collect data on different settings and with different poses.

## 2. Train

```bash
python train.py --root data --split_by block --epochs 80 --aug_strength 1.5
```

Switch to `--split_by session` once you have 5+ sessions, otherwise block is fine.

Can add dropouts and augmentation to add more generalisation.

## 3. Check it worked

```bash
python diagnose.py --root data --checkpoint checkpoints/best.pt --backend tasks
```

Worth doing before you open the UI. The key line is the spread ratio: if the
predictions vary much less than the real targets, the model is playing safe and
hovering near the middle, and no amount of UI fiddling will fix that.

## 4. Run it

```bash
python realtime.py --checkpoint checkpoints/best.pt --backend tasks \
  --screen_w 1710 --screen_h 1107
```

Press `c` and hold your gaze on each of the nine dots. Calibration fits a
correction for how you're sitting and saves it, so you only do this once per
setup. `d` shows the raw numbers, `h` draws a trail, `x` clears calibration.

