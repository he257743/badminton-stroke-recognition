"""Additional checks of the main results (report, Section IV).

1. overlap     : are test clips that directly follow or precede a training clip easier?
2. bootstrap   : 95 % intervals of the main differences on the validation set
3. calibration : late fusion with temperature-scaled probabilities, 5-fold cross-validation
4. complement  : how often is the pose stream right when the RGB stream is wrong?
5. duplicates  : clips cut from the same frames twice, and the test result without the shared one
6. ensemble    : full frame + crop vs. two full-frame models (equal weights, different seeds)

Nothing is chosen on the test set here; it is only used for checks 1 and 5.
Needs scores_val.npy of the single-frame, full-frame, crop and pose models, and
predictions_test.csv of the full-frame models in runs/main/ (written by evaluate.py and
train_pose.py --eval).

    python scripts/check_results.py --runs runs/main
"""
import argparse
import os

import numpy as np
import pandas as pd

NUM_CLASSES = 18
SEEDS = (42, 1, 2)
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)


def mean_class_acc(pred, y):
    n = np.bincount(y, minlength=NUM_CLASSES)
    hit = np.bincount(y, weights=(pred == y), minlength=NUM_CLASSES)
    return 100 * (hit[n > 0] / n[n > 0]).mean()


def interval(values):
    return "[%.1f, %.1f]" % tuple(np.percentile(values, [2.5, 97.5]))


def check_overlap(runs, reps, rng):
    # A stroke starts in the frame where the previous stroke of the same rally ends.
    meta = pd.read_csv("data/metadata.csv").sort_values(["session", "start"]).reset_index(drop=True)
    prev, nxt = meta.shift(1), meta.shift(-1)
    meta["adjacent"] = (((meta.session == prev.session) & (meta.start == prev.end) & (prev.split == "train"))
                        | ((meta.session == nxt.session) & (meta.end == nxt.start) & (nxt.split == "train")))
    test = pd.read_csv("data/splits/test.csv")
    y, adj = test.label.values, meta.set_index("path").adjacent.loc[test.path].values.astype(bool)
    preds = [pd.read_csv(f"{runs}/rgb_full_s{s}/predictions_test.csv").set_index("path").pred.loc[test.path].values
             for s in SEEDS]
    correct = np.mean([p == y for p in preds], axis=0)

    def adjusted(y, adj, correct):
        """Difference per class (adjacent - other), averaged with the class sizes as weights."""
        diff, weight = [], []
        for c in range(NUM_CLASSES):
            a, b = (y == c) & adj, (y == c) & ~adj
            if a.any() and b.any():
                diff.append(correct[a].mean() - correct[b].mean())
                weight.append((y == c).sum())
        return 100 * np.average(diff, weights=weight)

    boot = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        boot.append(adjusted(y[i], adj[i], correct[i]))
    train_sessions = set(meta[meta.split == "train"].session)
    print(f"overlap: {100 * test.session.isin(train_sessions).mean():.0f}% of the test clips come from a training "
          f"session, {100 * adj.mean():.0f}% touch a training clip")
    print(f"  top-1 {100 * correct[adj].mean():.1f} (adjacent) vs {100 * correct[~adj].mean():.1f} (other); "
          f"class-adjusted difference {adjusted(y, adj, correct):.1f} {interval(boot)}")


def check_duplicates(runs):
    # Same session, start and end frame = the same piece of video stored under two file names.
    meta = pd.read_csv("data/metadata.csv")
    key = ["session", "start", "end"]
    groups = [g for _, g in meta[meta.duplicated(key, keep=False)].groupby(key)]
    shared = [g for g in groups if g.split.nunique() > 1]
    print(f"duplicates: {len(groups)} pairs, {len(shared)} of them shared by two splits")
    leaked = {q for g in shared for q in g.path[g.split == "test"]}
    test = pd.read_csv("data/splits/test.csv")
    y, keep = test.label.values, ~test.path.isin(leaked).values
    preds = [pd.read_csv(f"{runs}/rgb_full_s{s}/predictions_test.csv").set_index("path").pred.loc[test.path].values
             for s in SEEDS]
    for name, k in (("all test clips", np.ones(len(y), bool)), ("without duplicate", keep)):
        print(f"  full frame, {name} ({k.sum()}): top-1 {np.mean([100 * (p[k] == y[k]).mean() for p in preds]):.3f}, "
              f"mean per-class {np.mean([mean_class_acc(p[k], y[k]) for p in preds]):.3f}")


def check_bootstrap(y, s, reps, rng):
    pred = {k: [x.argmax(1) for x in v] for k, v in s.items()}
    for a, b in (("rgb_full", "frame"), ("rgb_full", "rgb_crop")):
        def diff(i):
            return (np.mean([mean_class_acc(p[i], y[i]) for p in pred[a]])
                    - np.mean([mean_class_acc(p[i], y[i]) for p in pred[b]]))
        boot = [diff(rng.integers(0, len(y), len(y))) for _ in range(reps)]
        print(f"bootstrap: {a} - {b}: {diff(np.arange(len(y))):.1f} {interval(boot)} (mean per-class accuracy)")


def scale(p, t):
    """Softmax probabilities at temperature t."""
    z = np.log(np.clip(p, 1e-9, 1)) / t
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit_temperature(p, y):
    return min(np.arange(0.5, 8, 0.1), key=lambda t: -np.log(scale(p, t)[np.arange(len(y)), y] + 1e-12).mean())


def check_calibration(y, s, rng):
    # Stratified folds; temperatures and alpha are fitted on four folds and applied to the fifth.
    fold = np.zeros(len(y), int)
    for c in range(NUM_CLASSES):
        i = np.where(y == c)[0]
        rng.shuffle(i)
        fold[i] = np.arange(len(i)) % 5
    res = {"rgb only": [], "plain fusion": [], "calibrated fusion": []}
    for r, q in zip(s["rgb_full"], s["pose_lstm"]):
        res["rgb only"].append(mean_class_acc(r.argmax(1), y))
        for name in ("plain fusion", "calibrated fusion"):
            pred = np.zeros(len(y), int)
            for f in range(5):
                a, b = fold != f, fold == f
                tr, tq = (1, 1) if name == "plain fusion" else (fit_temperature(r[a], y[a]), fit_temperature(q[a], y[a]))
                R, Q = scale(r, tr), scale(q, tq)
                w = max(GRID, key=lambda g: mean_class_acc((g * R[a] + (1 - g) * Q[a]).argmax(1), y[a]))
                pred[b] = (w * R[b] + (1 - w) * Q[b]).argmax(1)
            res[name].append(mean_class_acc(pred, y))
    print("calibration (5-fold, full frame + pose): "
          + ", ".join(f"{k} {np.mean(v):.1f}" for k, v in res.items()))


def check_complement(y, s):
    for seed, r, q in zip(SEEDS, s["rgb_full"], s["pose_lstm"]):
        wrong = r.argmax(1) != y
        # same choice of alpha as fuse.py: best mean per-class accuracy, then best top-1
        w = max(GRID, key=lambda g: (round(mean_class_acc((g * r + (1 - g) * q).argmax(1), y), 9),
                                     ((g * r + (1 - g) * q).argmax(1) == y).mean()))
        fused_ok = (w * r + (1 - w) * q).argmax(1) == y
        print(f"complement s{seed}: RGB wrong on {wrong.sum()} clips, pose right on "
              f"{(q.argmax(1) == y)[wrong].sum()} of them; median confidence RGB {np.median(r.max(1)):.2f}, "
              f"pose {np.median(q.max(1)):.2f}; fusion (alpha {w}) corrects {(wrong & fused_ok).sum()} "
              f"and breaks {(~wrong & ~fused_ok).sum()} clips")


def check_ensemble(y, s):
    pairs = {"full + crop": [(s["rgb_full"][i], s["rgb_crop"][(i + 1) % 3]) for i in range(3)],
             "full + full": [(s["rgb_full"][i], s["rgb_full"][(i + 1) % 3]) for i in range(3)]}
    for name, v in pairs.items():
        pred = [(a + b).argmax(1) for a, b in v]
        print(f"ensemble {name}: top-1 {100 * np.mean([(p == y).mean() for p in pred]):.2f}, "
              f"mean per-class {np.mean([mean_class_acc(p, y) for p in pred]):.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/main")
    p.add_argument("--reps", type=int, default=3000, help="bootstrap resamples")
    a = p.parse_args()
    y = pd.read_csv("data/splits/val.csv").label.values
    s = {k: [np.load(f"{a.runs}/{k}_s{i}/scores_val.npy") for i in SEEDS] for k in ("rgb_full", "rgb_crop", "pose_lstm")}
    s["frame"] = [np.load(f"{a.runs}/frame_resnet/scores_val.npy")]
    if os.path.exists(f"{a.runs}/rgb_full_s42/predictions_test.csv"):
        check_overlap(a.runs, a.reps, np.random.default_rng(0))
        check_duplicates(a.runs)
    check_bootstrap(y, s, a.reps, np.random.default_rng(0))
    check_calibration(y, s, np.random.default_rng(0))
    check_complement(y, s)
    check_ensemble(y, s)


if __name__ == "__main__":
    main()
