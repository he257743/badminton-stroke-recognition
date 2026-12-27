"""Test-time occlusion of the full-frame R(2+1)D-18 (report, Section IV-F).

The trained models are evaluated on the validation set with parts of the input removed. This tests
directly which parts of the video they need. All conditions change the 112 x 112 network input;
"player boxes" are the detected boxes enlarged by 25 % per side, so that the racket is included.

  orig             the clip as it is
  mask_players     player boxes filled with grey (the mean colour)
  blur_players     player boxes strongly blurred
  mask_random      control: the same boxes shifted by half the image width, filled with grey
  keep_players     everything outside the player boxes filled with grey
  static_context   outside the boxes every frame shows the temporal median of the clip: the scene
                   stays, but all motion outside the players (mainly the shuttle) is removed
  shuffle_time     the 16 frames in a random order

The test split is not used. Outputs in --out: summary.md (tables), predictions.csv, and preview/
(what the network sees in each condition).

    python scripts/occlusion_eval.py                 # needs data/cache_full, players.npz, weights
    python scripts/occlusion_eval.py --summary-only  # tables again from predictions.csv
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.gradcam import box_masks, load, to_rgb  # noqa: E402
from src.dataset import VideoClipDataset  # noqa: E402

NUM_CLASSES = 18
CONDITIONS = ["orig", "mask_players", "blur_players", "mask_random", "keep_players",
              "static_context", "shuffle_time"]
DEEP = ("Lift", "Defensive Clear", "Clear", "Long Serve")   # shuttle sent high or far to the back


class WithMasks(Dataset):
    """Validation clips together with their player-box mask (T, C, C) in network coordinates.
    Masks are rebuilt in __getitem__ (cheap), so the workers do not have to copy them."""

    KEYS = ("has", "hw", "near_box", "far_box", "near_valid", "far_valid")

    def __init__(self, base, z, index, t_args, enlarge):
        self.base, self.t_args, self.enlarge = base, t_args, enlarge
        self.z = {k: z[k] for k in self.KEYS}
        self.keep, self.n = [], []
        for i, path in enumerate(base.df["path"]):
            n = index.get(path)
            m = box_masks(self.z, n, "full", t_args, enlarge) if n is not None else None
            if m is not None and m.shape[0] == base.num_frames:
                self.keep.append(i)
                self.n.append(n)

    def __len__(self):
        return len(self.keep)

    def __getitem__(self, k):
        i = self.keep[k]
        x, y = self.base[i]
        m = box_masks(self.z, self.n[k], "full", self.t_args, self.enlarge)
        return x, y, torch.from_numpy(m), i


def apply(cond, x, m, perm):
    """x (N, 3, T, H, W) normalised clips, m (N, T, H, W) bool player masks."""
    if cond == "orig":
        return x
    mf = m[:, None].float()  # (N, 1, T, H, W)
    if cond == "mask_players":
        return x * (1 - mf)
    if cond == "blur_players":
        n, c, t, h, w = x.shape
        frames = x.transpose(1, 2).reshape(n * t, c, h, w)
        blurred = TF.gaussian_blur(frames, kernel_size=31, sigma=10.0).view(n, t, c, h, w).transpose(1, 2)
        return x * (1 - mf) + blurred * mf
    if cond == "mask_random":
        shifted = torch.roll(mf, shifts=x.shape[-1] // 2, dims=-1)
        return x * (1 - shifted)
    if cond == "keep_players":
        return x * mf
    if cond == "static_context":
        median = x.median(dim=2, keepdim=True).values.expand_as(x)
        return x * mf + median * (1 - mf)
    if cond == "shuffle_time":
        return x[:, :, perm]
    raise ValueError(cond)


def mean_class_acc(pred, y):
    n = np.bincount(y, minlength=NUM_CLASSES)
    hit = np.bincount(y, weights=(pred == y), minlength=NUM_CLASSES)
    return 100 * (hit[n > 0] / n[n > 0]).mean()


def write_summary(out, names, reps, seed):
    """Tables from predictions.csv: mean and sample standard deviation over the seeds, and the drop
    in mean per-class accuracy with a 95 % bootstrap interval (clips resampled)."""
    d = pd.read_csv(os.path.join(out, "predictions.csv"))
    y = d.label.values
    seeds = range(sum(c.endswith("_orig") for c in d.columns))
    pred = {c: [d[f"s{s}_{c}"].values for s in seeds] for c in CONDITIONS}
    recall = {c: np.array([[100 * (p[y == k] == k).mean() if (y == k).any() else np.nan
                            for k in range(NUM_CLASSES)] for p in pred[c]]) for c in CONDITIONS}
    deep = np.array([n in DEEP for n in names])
    rng = np.random.default_rng(seed)

    def pm(v):
        return f"{np.mean(v):.1f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.1f}"

    lines = [f"# Test-time occlusion of the full-frame model, validation set ({len(y)} clips, {len(seeds)} seeds)", "",
             f"Deep strokes: {', '.join(DEEP)} (the shuttle is sent high or far to the back of the court).", "",
             "| Input | Top-1 | Mean per-class | Drop | 95% interval | Deep strokes (4) | Other strokes (14) |",
             "|---|---|---|---|---|---|---|"]
    for c in CONDITIONS:
        top1 = [100 * (p == y).mean() for p in pred[c]]
        mca = [mean_class_acc(p, y) for p in pred[c]]
        drop = ci = ""
        if c != "orig":
            drop = f"{np.mean([mean_class_acc(p, y) for p in pred['orig']]) - np.mean(mca):.1f}"
            b = []
            for _ in range(reps):
                i = rng.integers(0, len(y), len(y))
                b.append(np.mean([mean_class_acc(p[i], y[i]) for p in pred["orig"]])
                         - np.mean([mean_class_acc(p[i], y[i]) for p in pred[c]]))
            ci = "[%.1f, %.1f]" % tuple(np.percentile(b, [2.5, 97.5])) if reps else ""
        lines.append(f"| {c} | {pm(top1)} | {pm(mca)} | {drop} | {ci} | {np.nanmean(recall[c][:, deep]):.1f} "
                     f"| {np.nanmean(recall[c][:, ~deep]):.1f} |")
    lines += ["", "Recall per class (%, mean over the seeds)", "",
              "| Class | Clips | " + " | ".join(CONDITIONS) + " |", "|---|---|" + "---|" * len(CONDITIONS)]
    for k, n in enumerate(names):
        lines.append(f"| {n} | {(y == k).sum()} | " + " | ".join(f"{recall[c][:, k].mean():.0f}" for c in CONDITIONS) + " |")
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def save_preview(x, m, perm, idx, names_of, out_dir, labels):
    os.makedirs(out_dir, exist_ok=True)
    show = (2, 6, 10, 14)
    for j in range(min(len(idx), x.shape[0])):
        rows = []
        for cond in CONDITIONS:
            v = apply(cond, x[j:j + 1], m[j:j + 1], perm)[0]
            rgb = to_rgb(v)  # (T, H, W, 3)
            tiles = [cv2.resize(rgb[t], (224, 224), interpolation=cv2.INTER_NEAREST) for t in show]
            row = np.concatenate(tiles, 1)
            bar = np.full((22, row.shape[1], 3), 255, np.uint8)
            cv2.putText(bar, cond, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            rows.append(np.concatenate([bar, cv2.cvtColor(row, cv2.COLOR_RGB2BGR)], 0))
        fn = os.path.join(out_dir, f"{idx[j]:04d}_{names_of[labels[j]].replace(' ', '_')}.png")
        cv2.imwrite(fn, np.concatenate(rows, 0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", default=[f"runs/main/rgb_full_s{s}/best.pt" for s in (42, 1, 2)], help="full-frame R(2+1)D checkpoints (one per seed)")
    p.add_argument("--root", default="data/cache_full")
    p.add_argument("--players", default="data/pose/players.npz")
    p.add_argument("--csv", default="data/splits/val.csv", help="validation split only")
    p.add_argument("--classes", default="data/classes.txt")
    p.add_argument("--enlarge", type=float, default=0.25, help="box enlargement per side (0.25 = racket included)")
    p.add_argument("--out", default="runs/occlusion")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--boot", type=int, default=3000, help="bootstrap resamples (0 = skip)")
    p.add_argument("--preview", type=int, default=6, help="clips written to preview/")
    p.add_argument("--limit", type=int, default=None, help="clips per class (quick test only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--summary-only", action="store_true", help="only rebuild summary.md from predictions.csv")
    a = p.parse_args()
    names = [l.rstrip("\n").split("\t")[1] for l in open(a.classes, encoding="utf-8")]
    if a.summary_only:
        return write_summary(a.out, names, a.boot, a.seed)
    if "test" in os.path.basename(a.csv):
        raise SystemExit("This diagnostic runs on the validation split only; keep the test set untouched.")

    missing = [f for f in [*a.ckpts, a.root, a.players, a.csv, a.classes] if not os.path.exists(f)]
    if missing:
        raise SystemExit("These files or folders are missing:\n  " + "\n  ".join(missing)
                         + f"\n(current folder: {os.getcwd()}; run this from the project folder)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)

    models, t_args = [], None
    for c in a.ckpts:
        m, t = load(c, device)
        if t_args is None:
            t_args = t
        for k in ("num_frames", "resize", "crop"):
            if t[k] != t_args[k]:
                raise SystemExit(f"{c}: {k}={t[k]} differs from the first checkpoint ({t_args[k]})")
        models.append(m)
    print(f"{len(models)} models, input {t_args['num_frames']}x{t_args['crop']}x{t_args['crop']}, device {device}")

    z = dict(np.load(a.players))
    index = {str(q): i for i, q in enumerate(z["paths"])}
    base = VideoClipDataset(a.csv, a.root, num_frames=t_args["num_frames"], resize=t_args["resize"],
                            crop=t_args["crop"], train=False, limit=a.limit)
    ds = WithMasks(base, z, index, t_args, a.enlarge)
    print(f"clips: {len(ds)} of {len(base)} have player boxes and are used")
    dl = DataLoader(ds, a.bs, shuffle=False, num_workers=a.workers)

    rng = np.random.default_rng(a.seed)
    perm = torch.from_numpy(rng.permutation(t_args["num_frames"])).long()
    while (perm == torch.arange(len(perm))).all():
        perm = torch.from_numpy(rng.permutation(t_args["num_frames"])).long()

    scores = {(s, c): [] for s in range(len(models)) for c in CONDITIONS}
    ys, ids, area = [], [], []
    preview_left = a.preview
    t0 = time.time()
    with torch.no_grad():
        for x, y, m, i in dl:
            x, m = x.to(device), m.to(device)
            if preview_left > 0:
                k = min(preview_left, len(y))
                save_preview(x[:k].cpu(), m[:k].cpu(), perm, i[:k].tolist(), names,
                             os.path.join(a.out, "preview"), y[:k].tolist())
                preview_left -= k
            for cond in CONDITIONS:
                xc = apply(cond, x, m, perm.to(device))
                for s, model in enumerate(models):
                    scores[(s, cond)].append(model(xc).float().softmax(1).cpu().numpy())
            ys += y.tolist()
            ids += i.tolist()
            area += m.float().mean(dim=(1, 2, 3)).cpu().tolist()
            print(f"  {len(ys)}/{len(ds)}  ({time.time() - t0:.0f}s)", flush=True)

    pred = pd.DataFrame({"path": base.df["path"].values[ids], "label": ys})
    for (k, cond), v in scores.items():
        pred[f"s{k}_{cond}"] = np.concatenate(v).argmax(1)
    pred.to_csv(os.path.join(a.out, "predictions.csv"), index=False)
    print(f"player boxes cover {100 * np.mean(area):.1f}% of the input on average\n")
    write_summary(a.out, names, a.boot, a.seed)


if __name__ == "__main__":
    main()
