"""Late fusion of the RGB and pose streams: p = alpha * p_rgb + (1 - alpha) * p_pose.

alpha is chosen on the VALIDATION set (best mean per-class accuracy) and saved; on the
test set the saved alpha is reused, never re-tuned.

Needs scores_<split>.npy from evaluate.py (RGB) and train_pose.py --eval (pose).

    python fuse.py --rgb runs/rgb_crop --pose runs/pose_lstm --out runs/fusion --split val
    python fuse.py --rgb runs/rgb_crop --pose runs/pose_lstm --out runs/fusion --split test   # once, at the end
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.metrics import plot_confusion, summarize

NUM_CLASSES = 18


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rgb", required=True, help="run folder of the RGB model (with scores_<split>.npy)")
    p.add_argument("--pose", required=True, help="run folder of the pose model")
    p.add_argument("--out", default="runs/fusion")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--classes", default="data/classes.txt")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    y = pd.read_csv(f"data/splits/{a.split}.csv")["label"].values
    r = np.load(os.path.join(a.rgb, f"scores_{a.split}.npy"))
    q = np.load(os.path.join(a.pose, f"scores_{a.split}.npy"))
    assert len(r) == len(q) == len(y), "score files do not match the split"

    alpha_file = os.path.join(a.out, "alpha.json")
    # Validation: try alpha = 0, 0.05, ..., 1 and keep the best. Test: reuse the saved alpha.
    if a.split == "val":
        grid = np.round(np.arange(0, 1.0001, 0.05), 2)
        res = []
        for al in grid:
            m, *_ = summarize(y, al * r + (1 - al) * q, NUM_CLASSES)
            res.append((al, m["mean_class_acc"], m["top1"]))
        best = max(res, key=lambda t: (t[1], t[2]))
        alpha = float(best[0])
        json.dump({"alpha": alpha, "grid": [dict(alpha=float(g), mean_class_acc=mc, top1=t1) for g, mc, t1 in res]},
                  open(alpha_file, "w"), indent=1)
        print("alpha  mean-cls  top1")
        for g, mc, t1 in res:
            print(f"{g:.2f}   {mc:.4f}   {t1:.4f}{'  <- best' if g == alpha else ''}")
    else:
        alpha = json.load(open(alpha_file))["alpha"]
        print(f"using alpha = {alpha} chosen on the validation set")

    # Weighted average of the class probabilities of the two streams.
    s = alpha * r + (1 - alpha) * q
    m, cm, rec, prec, f1 = summarize(y, s, NUM_CLASSES)
    names = [l.rstrip("\n").split("\t")[1] for l in open(a.classes)]
    m.update(split=a.split, alpha=alpha, rgb=a.rgb, pose=a.pose)
    for name, sc in (("rgb", r), ("pose", q)):
        mm, *_ = summarize(y, sc, NUM_CLASSES)
        m[f"{name}_top1"], m[f"{name}_mean_class_acc"] = mm["top1"], mm["mean_class_acc"]
    json.dump(m, open(os.path.join(a.out, f"metrics_{a.split}.json"), "w"), indent=1)
    pd.DataFrame({"label": range(NUM_CLASSES), "class_name": names, "support": cm.sum(1),
                  "recall": rec, "precision": prec, "f1": f1}).to_csv(os.path.join(a.out, f"per_class_{a.split}.csv"), index=False)
    plot_confusion(cm, names, os.path.join(a.out, f"confusion_{a.split}.png"),
                   f"fusion (alpha {alpha}) on {a.split} (top-1 {m['top1']:.3f}, mean class {m['mean_class_acc']:.3f})")
    print(f"\n{'':8s} top-1   mean-cls\nRGB      {m['rgb_top1']:.4f}  {m['rgb_mean_class_acc']:.4f}\n"
          f"pose     {m['pose_top1']:.4f}  {m['pose_mean_class_acc']:.4f}\nfusion   {m['top1']:.4f}  {m['mean_class_acc']:.4f}")


if __name__ == "__main__":
    main()
