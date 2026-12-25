"""Train a stroke classifier on VideoBadminton.

The model is selected on the VALIDATION set only (best mean per-class accuracy, which is
the fairer number when classes are imbalanced). The test set is never touched here: run
evaluate.py --split test once, at the very end.

Example (GPU):
    python train.py --root data/cache_full --model rgb_r2plus1d --epochs 15 --out runs/rgb_full
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import VideoClipDataset
from src.metrics import summarize
from src.models import build_model, count_params

NUM_CLASSES = 18


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data", help="folder that contains VideoBadminton_Dataset/")
    p.add_argument("--train-csv", default="data/splits/train.csv")
    p.add_argument("--val-csv", default="data/splits/val.csv")
    p.add_argument("--model", default="rgb_r2plus1d", choices=["rgb_r2plus1d", "rgb_r3d", "frame_resnet"])
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--resize", type=int, default=128)
    p.add_argument("--crop", type=int, default=112)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--class-weight", default="sqrt_inv", choices=["none", "inv", "sqrt_inv"],
                   help="weights of the cross-entropy loss: none, 1/n_c or 1/sqrt(n_c)")
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="use at most this many clips per class (debug)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs/exp")
    return p.parse_args()


def class_weights(labels, mode):
    # Class weights for the loss: w_c ~ 1/sqrt(n_c) by default, so rare strokes count more.
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(float)
    counts = np.maximum(counts, 1)
    if mode == "none":
        w = np.ones(NUM_CLASSES)
    elif mode == "inv":
        w = 1.0 / counts
    else:
        w = 1.0 / np.sqrt(counts)
    w = w / (w * counts).sum() * counts.sum()  # keep the average weight per sample at 1
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def run_eval(model, loader, device, crit):
    model.eval()
    scores, labels, loss_sum = [], [], 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x)
        loss_sum += crit(out.float(), y).item() * len(y)
        scores.append(out.float().softmax(1).cpu().numpy())
        labels.append(y.cpu().numpy())
    scores, labels = np.concatenate(scores), np.concatenate(labels)
    m, *_ = summarize(labels, scores, NUM_CLASSES)
    m["loss"] = loss_sum / len(labels)
    return m


def plot_history(hist, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in hist], label="val")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].set_title("Loss")
    ax[1].plot(ep, [h["train_acc"] for h in hist], label="train top-1")
    ax[1].plot(ep, [h["val_top1"] for h in hist], label="val top-1")
    ax[1].plot(ep, [h["val_mean_class_acc"] for h in hist], label="val mean class acc")
    ax[1].set_xlabel("epoch"); ax[1].set_ylim(0, 1); ax[1].legend(); ax[1].set_title("Accuracy")
    fig.tight_layout(); fig.savefig(out_png, dpi=160); plt.close(fig)


def main():
    a = get_args()
    # Fix all random seeds, so that a run can be repeated.
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kw = dict(root=a.root, num_frames=a.num_frames, resize=a.resize, crop=a.crop, limit=a.limit or None)
    # Training clips: random frame per segment, random crop and flip. Validation: deterministic.
    train_ds = VideoClipDataset(a.train_csv, train=True, seed=a.seed, **kw)
    val_ds = VideoClipDataset(a.val_csv, train=False, **kw)
    train_dl = DataLoader(train_ds, a.bs, shuffle=True, num_workers=a.workers, pin_memory=True,
                          drop_last=len(train_ds) > a.bs, persistent_workers=a.workers > 0)
    val_dl = DataLoader(val_ds, a.bs, shuffle=False, num_workers=a.workers, pin_memory=True)

    # Pretrained backbone with a new 18-way classifier; the whole network is fine-tuned.
    model = build_model(a.model, NUM_CLASSES, pretrained=not a.no_pretrained, dropout=a.dropout).to(device)
    w = class_weights(train_ds.labels, a.class_weight).to(device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=a.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    # Learning rate: linear warm-up over half an epoch, then cosine decay to zero (updated every step).
    steps = a.epochs * max(1, len(train_dl))
    warm = max(1, len(train_dl) // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    # Mixed precision: the forward pass runs in half precision, the scaler avoids gradient underflow.
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    print(f"device {device} | model {a.model} ({count_params(model) / 1e6:.1f}M params) | "
          f"train {len(train_ds)} val {len(val_ds)} | class weights {a.class_weight}")
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)

    hist, best = [], -1.0
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, n, correct, loss_sum = time.time(), 0, 0, 0.0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device)
            # Forward pass and class-weighted cross-entropy.
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)
                loss = crit(out.float(), y)
            # Backward pass, optimiser step and learning-rate step.
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            loss_sum += loss.item() * len(y); n += len(y)
            correct += (out.argmax(1) == y).sum().item()
        # Evaluate on the validation set after every epoch.
        v = run_eval(model, val_dl, device, crit)
        rec = {"epoch": ep, "train_loss": loss_sum / n, "train_acc": correct / n, "val_loss": v["loss"],
               "val_top1": v["top1"], "val_top5": v["top5"], "val_mean_class_acc": v["mean_class_acc"],
               "val_macro_f1": v["macro_f1"], "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0}
        hist.append(rec)
        flag = ""
        # Keep the epoch with the best mean per-class accuracy, our main metric because of the imbalance.
        if v["mean_class_acc"] > best:
            best, flag = v["mean_class_acc"], "  * best"
            torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep, "val": v},
                       os.path.join(a.out, "best.pt"))
        print(f"ep {ep:2d} | train loss {rec['train_loss']:.3f} acc {rec['train_acc']:.3f} | val loss {v['loss']:.3f} "
              f"top1 {v['top1']:.3f} mean-cls {v['mean_class_acc']:.3f} | {rec['sec']:.0f}s{flag}", flush=True)
        json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
        plot_history(hist, os.path.join(a.out, "curves.png"))
    print(f"best val mean class accuracy {best:.4f}; checkpoint: {os.path.join(a.out, 'best.pt')}", flush=True)


if __name__ == "__main__":
    main()
