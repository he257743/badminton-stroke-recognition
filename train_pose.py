"""Train (or evaluate) the pose stream: an LSTM on the skeletons of the two players.

Needs data/pose/players.npz from scripts/select_players.py. Small model: trains in a few
minutes, also on the CPU. As for the RGB stream, the best epoch is chosen on the
validation set (mean per-class accuracy); the test set is only used with --eval ... --split test.

Train:
    python train_pose.py --out runs/pose_lstm
Evaluate a checkpoint (writes metrics, per-class table, confusion matrix, scores):
    python train_pose.py --eval runs/pose_lstm/best.pt --split val
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.metrics import plot_confusion, summarize
from src.pose import PoseDataset, PoseLSTM
from train import class_weights, plot_history

NUM_CLASSES = 18


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--players", default="data/pose/players.npz")
    p.add_argument("--train-csv", default="data/splits/train.csv")
    p.add_argument("--val-csv", default="data/splits/val.csv")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--order", default="nearfar", choices=["nearfar", "hitter"],
                   help="player order in the features: near/far (default) or hitter first")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--class-weight", default="sqrt_inv", choices=["none", "inv", "sqrt_inv"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs/pose_lstm")
    p.add_argument("--eval", default=None, help="checkpoint to evaluate instead of training")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--classes", default="data/classes.txt")
    return p.parse_args()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return np.concatenate([model(x.to(device)).softmax(1).cpu().numpy() for x, _ in loader])


def evaluate(a, cache):
    ck = torch.load(a.eval, map_location="cpu", weights_only=False)
    t = ck["args"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PoseLSTM(NUM_CLASSES, hidden=t["hidden"], dropout=t["dropout"]).to(device)
    model.load_state_dict(ck["model"])
    ds = PoseDataset(f"data/splits/{a.split}.csv", a.players, cache=cache, order=t.get("order", "hitter"))
    scores = predict(model, DataLoader(ds, 256), device)
    out = os.path.dirname(a.eval)
    m, cm, rec, prec, f1 = summarize(ds.labels, scores, NUM_CLASSES)
    m.update(split=a.split, checkpoint=a.eval, model="pose_lstm")
    names = [l.rstrip("\n").split("\t")[1] for l in open(a.classes)]
    json.dump(m, open(os.path.join(out, f"metrics_{a.split}.json"), "w"), indent=1)
    pd.DataFrame({"label": range(NUM_CLASSES), "class_name": names, "support": cm.sum(1),
                  "recall": rec, "precision": prec, "f1": f1}).to_csv(os.path.join(out, f"per_class_{a.split}.csv"), index=False)
    plot_confusion(cm, names, os.path.join(out, f"confusion_{a.split}.png"),
                   f"pose_lstm on {a.split} (top-1 {m['top1']:.3f}, mean class {m['mean_class_acc']:.3f})")
    np.save(os.path.join(out, f"scores_{a.split}.npy"), scores)
    print(json.dumps(m, indent=1))


def main():
    a = get_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    cache = dict(np.load(a.players))
    if a.eval:
        return evaluate(a, cache)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Skeleton sequences of both players (16 frames x 108 values), with augmentation for training.
    tr = PoseDataset(a.train_csv, a.players, train=True, cache=cache, order=a.order)
    va = PoseDataset(a.val_csv, a.players, cache=cache, order=a.order)
    tl = DataLoader(tr, a.bs, shuffle=True, drop_last=True)
    vl = DataLoader(va, 256)
    model = PoseLSTM(NUM_CLASSES, hidden=a.hidden, dropout=a.dropout).to(device)
    # Same class-weighted loss as the RGB stream; AdamW with a OneCycle learning rate.
    crit = nn.CrossEntropyLoss(weight=class_weights(tr.labels, a.class_weight).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tl), pct_start=0.1)
    print(f"device {device} | pose_lstm ({sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params) | "
          f"train {len(tr)} val {len(va)} | class weights {a.class_weight}", flush=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    hist, best = [], -1.0
    for ep in range(1, a.epochs + 1):
        t0 = time.time(); model.train(); tot = cor = 0; ls = 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            out = model(x); loss = crit(out, y)
            opt.zero_grad(); loss.backward()
            # Clip the gradients: LSTMs can produce very large ones.
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            ls += loss.item() * len(y); cor += (out.argmax(1) == y).sum().item(); tot += len(y)
        scores = predict(model, vl, device)
        v, *_ = summarize(va.labels, scores, NUM_CLASSES)
        vloss = float(nn.functional.nll_loss(torch.log(torch.tensor(scores) + 1e-8), torch.tensor(va.labels)))
        rec = dict(epoch=ep, train_loss=ls / tot, train_acc=cor / tot, val_loss=vloss,
                   val_top1=v["top1"], val_mean_class_acc=v["mean_class_acc"], sec=time.time() - t0)
        hist.append(rec)
        flag = ""
        # Keep the epoch with the best mean per-class accuracy on the validation set.
        if v["mean_class_acc"] > best:
            best, flag = v["mean_class_acc"], "  * best"
            torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep, "val": v}, os.path.join(a.out, "best.pt"))
        if ep % 5 == 0 or flag or ep == 1:
            print(f"ep {ep:2d} | train loss {rec['train_loss']:.3f} acc {rec['train_acc']:.3f} | val loss {vloss:.3f} "
                  f"top1 {v['top1']:.3f} mean-cls {v['mean_class_acc']:.3f}{flag}", flush=True)
    json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
    plot_history(hist, os.path.join(a.out, "curves.png"))
    print(f"best val mean class accuracy {best:.4f}; checkpoint: {os.path.join(a.out, 'best.pt')}", flush=True)


if __name__ == "__main__":
    main()
