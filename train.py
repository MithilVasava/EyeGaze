import os
import json
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from gaze.dataset import make_subsets
from gaze.model import build_model


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def px_error(pred, target, sw, sh):
    d = (pred - target)
    d = torch.stack([d[:, 0] * sw, d[:, 1] * sh], dim=1)
    return torch.sqrt((d ** 2).sum(dim=1))


def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train() if train else model.eval()
    tot_loss = tot_px = n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for b in loader:
            left, right = b["left_eye"].to(device), b["right_eye"].to(device)
            face, pose = b["face"].to(device), b["pose"].to(device)
            target = b["target"].to(device)
            sw = b["screen_w"].float().to(device)
            sh = b["screen_h"].float().to(device)

            if train:
                optimizer.zero_grad()
            pred = model(left, right, face, pose)
            loss = criterion(pred, target)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            bs = target.size(0)
            tot_loss += loss.item() * bs
            tot_px += px_error(pred.detach(), target, sw, sh).sum().item()
            n += bs

    return tot_loss / n, tot_px / n


def mean_baseline(loader, device):
    """Error from always predicting the training-set mean target."""
    targets, sws, shs = [], [], []
    for b in loader:
        targets.append(b["target"])
        sws.append(b["screen_w"].float())
        shs.append(b["screen_h"].float())
    t = torch.cat(targets)
    sw, sh = torch.cat(sws), torch.cat(shs)
    mean_pred = t.mean(dim=0, keepdim=True).expand_as(t)
    return px_error(mean_pred, t, sw, sh).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--split_by", default="block", choices=["session", "block", "random"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--aug_strength", type=float, default=1.0,
                    help="0 disables augmentation; 1.5-2.0 fights overfitting harder")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    device = pick_device()
    print(f"device: {device}")

    train_ds, val_ds, test_ds, (pose_mean, pose_std) = make_subsets(
        args.root, val_frac=0.15, test_frac=0.15, split_by=args.split_by,
        seed=args.seed, aug_strength=args.aug_strength)
    backend = train_ds.dataset.backend

    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, drop_last=True)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2)
    test_ld = DataLoader(test_ds, batch_size=args.batch_size, num_workers=2)

    np.savez(os.path.join(args.out, "pose_stats.npz"), mean=pose_mean, std=pose_std)

    baseline_px = mean_baseline(val_ld, device)
    print(f"\nMEAN-PREDICTOR BASELINE on val: {baseline_px:.1f}px")
    print("The model must land well under this to be doing anything real.\n")

    model = build_model(dropout=args.dropout).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.SmoothL1Loss(beta=0.05)  # steadier than MSE against outlier frames
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * max(1, len(train_ld)), pct_start=0.25)

    best, bad = float("inf"), 0
    hist = {"train_loss": [], "val_loss": [], "train_px": [], "val_px": [], "baseline_px": baseline_px}

    for ep in range(1, args.epochs + 1):
        model.train()
        tl = tp = n = 0
        for b in train_ld:
            left, right = b["left_eye"].to(device), b["right_eye"].to(device)
            face, pose = b["face"].to(device), b["pose"].to(device)
            target = b["target"].to(device)
            sw, sh = b["screen_w"].float().to(device), b["screen_h"].float().to(device)

            opt.zero_grad()
            pred = model(left, right, face, pose)
            loss = criterion(pred, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()

            bs = target.size(0)
            tl += loss.item() * bs
            tp += px_error(pred.detach(), target, sw, sh).sum().item()
            n += bs

        tr_loss, tr_px = tl / n, tp / n
        va_loss, va_px = run_epoch(model, val_ld, criterion, opt, device, train=False)

        hist["train_loss"].append(tr_loss); hist["val_loss"].append(va_loss)
        hist["train_px"].append(tr_px); hist["val_px"].append(va_px)

        gap = va_px / max(tr_px, 1e-6)
        if va_px >= baseline_px * 0.95:
            flag = "   <-- not beating baseline"
        elif gap > 2.5:
            flag = f"   <-- overfitting (val/train {gap:.1f}x)"
        else:
            flag = ""
        print(f"ep {ep:3d}/{args.epochs}  train {tr_loss:.5f}/{tr_px:6.1f}px   "
              f"val {va_loss:.5f}/{va_px:6.1f}px{flag}")

        if va_loss < best:
            best, bad = va_loss, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep,
                        "val_loss": va_loss, "val_px": va_px,
                        "pose_mean": [float(v) for v in pose_mean],
                        "pose_std": [float(v) for v in pose_std],
                        "dropout": args.dropout, "backend": backend},
                       os.path.join(args.out, "best.pt"))
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {ep}")
                break

    ck = torch.load(os.path.join(args.out, "best.pt"), map_location=device,
                    weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    te_loss, te_px = run_epoch(model, test_ld, criterion, opt, device, train=False)
    test_baseline = mean_baseline(test_ld, device)

    print(f"\n{'='*58}")
    print(f"TEST  error {te_px:.1f}px   baseline {test_baseline:.1f}px   "
          f"({100 * (1 - te_px / test_baseline):.0f}% better than guessing the centre)")
    print(f"split: {args.split_by}")
    if args.split_by == "random":
        print("NOTE: random splitting leaks near-duplicate frames; this number is optimistic.")
    print(f"{'='*58}")

    hist["test_px"] = te_px
    hist["test_baseline_px"] = test_baseline
    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(hist, f, indent=2)


if __name__ == "__main__":
    main()