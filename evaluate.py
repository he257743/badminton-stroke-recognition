"""Evaluate a trained checkpoint on the validation or test split.

Outputs (in --out, default: the checkpoint's folder):
  metrics_<split>.json      top-1, top-5, mean per-class accuracy, macro F1
  per_class_<split>.csv     recall / precision / F1 per class
  confusion_<split>.png     normalised confusion matrix
  predictions_<split>.csv   predicted class and score for every clip
  scores_<split>.npy        class probabilities (clips x 18), used by fuse.py

Use --split test only once, after every design choice has been made on the validation set.

Example:
    python evaluate.py --ckpt runs/rgb_r2plus1d/best.pt --split val
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import VideoClipDataset
from src.metrics import plot_confusion, summarize
from src.models import build_model

NUM_CLASSES = 18


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--csv", default=None, help="custom csv (overrides --split's default file)")
    p.add_argument("--root", default=None, help="defaults to the --root used for training")
    p.add_argument("--classes", default="data/classes.txt")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--flip-tta", action="store_true", help="also average the horizontally flipped clip")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    # The checkpoint also stores the training arguments, so the input settings always match.
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    t = ck["args"]
    root = a.root or t["root"]
    csv = a.csv or f"data/splits/{a.split}.csv"
    out = a.out or os.path.dirname(a.ckpt)
    os.makedirs(out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(t["model"], NUM_CLASSES, pretrained=False, dropout=t["dropout"])
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    # Deterministic test-time sampling: centre frame of each segment, centre crop.
    ds = VideoClipDataset(csv, root, num_frames=t["num_frames"], resize=t["resize"], crop=t["crop"], train=False)
    dl = DataLoader(ds, a.bs, shuffle=False, num_workers=a.workers)

    scores = []
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(device)
            s = model(x).float().softmax(1)
            if a.flip_tta:
                s = (s + model(x.flip(-1)).float().softmax(1)) / 2
            scores.append(s.cpu().numpy())
    scores = np.concatenate(scores)
    y = ds.labels
    # Metrics, per-class table and confusion matrix.
    m, cm, rec, prec, f1 = summarize(y, scores, NUM_CLASSES)
    m.update(split=a.split, checkpoint=a.ckpt, model=t["model"], flip_tta=a.flip_tta)

    names = [l.rstrip("\n").split("\t")[1] for l in open(a.classes)] if os.path.exists(a.classes) \
        else [str(i) for i in range(NUM_CLASSES)]
    json.dump(m, open(os.path.join(out, f"metrics_{a.split}.json"), "w"), indent=1)
    pd.DataFrame({"label": range(NUM_CLASSES), "class_name": names, "support": cm.sum(1),
                  "recall": rec, "precision": prec, "f1": f1}).to_csv(
        os.path.join(out, f"per_class_{a.split}.csv"), index=False)
    plot_confusion(cm, names, os.path.join(out, f"confusion_{a.split}.png"),
                   f"{t['model']} on {a.split} (top-1 {m['top1']:.3f}, mean class {m['mean_class_acc']:.3f})")
    pred = ds.df[["path", "label"]].copy()
    pred["pred"] = scores.argmax(1)
    pred["score"] = scores.max(1)
    pred.to_csv(os.path.join(out, f"predictions_{a.split}.csv"), index=False)
    # The class probabilities are saved for the late fusion (fuse.py).
    if a.csv is None:
        np.save(os.path.join(out, f"scores_{a.split}.npy"), scores)
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
