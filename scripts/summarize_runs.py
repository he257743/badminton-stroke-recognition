"""Collect the metrics of runs/main/<model>_s<seed>/ into one table (mean +- std over seeds).

    python scripts/summarize_runs.py runs/main          # validation set
    python scripts/summarize_runs.py runs/main test     # test set (once, at the end)
"""
import glob
import json
import os
import re
import sys

import numpy as np

NAMES = [("frame_resnet", "ResNet-18, single frame (full frame)"),
         ("rgb_full", "R(2+1)D-18, full frame"),
         ("rgb_crop", "R(2+1)D-18, player crop"),
         ("pose_lstm", "Pose BiLSTM"),
         ("fusion", "Late fusion: player crop + pose"),
         ("fusion_full", "Late fusion: full frame + pose")]
KEYS = [("top1", "Top-1"), ("mean_class_acc", "Mean class acc."), ("macro_f1", "Macro F1")]


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "runs/main"
    split = sys.argv[2] if len(sys.argv) > 2 else "val"
    groups = {}
    for f in sorted(glob.glob(os.path.join(root, "*", f"metrics_{split}.json"))):
        run = os.path.basename(os.path.dirname(f))
        groups.setdefault(re.sub(r"_s\d+$", "", run), []).append((run, json.load(open(f))))
    lines = [f"{split} set", "", "| Model | Seeds | " + " | ".join(k[1] for k in KEYS) + " |",
             "|---|---|" + "---|" * len(KEYS)]
    for key, label in NAMES:
        runs = groups.get(key, [])
        if not runs:
            continue
        cells = []
        for k, _ in KEYS:
            v = np.array([m[k] for _, m in runs]) * 100
            cells.append(f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if len(v) > 1 else f"{v.mean():.1f}")
        lines.append(f"| {label} | {len(runs)} | " + " | ".join(cells) + " |")
    lines += ["", "Per run:", "", "| Run | Top-1 | Mean class acc. | Macro F1 | Fusion alpha |", "|---|---|---|---|---|"]
    for key, _ in NAMES:
        for run, m in groups.get(key, []):
            lines.append(f"| {run} | {m['top1'] * 100:.1f} | {m['mean_class_acc'] * 100:.1f} | "
                         f"{m['macro_f1'] * 100:.1f} | {m.get('alpha', '')} |")
    text = "\n".join(lines) + "\n"
    open(os.path.join(root, f"summary_{split}.md"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
