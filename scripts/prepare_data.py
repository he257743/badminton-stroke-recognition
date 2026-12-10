"""
Prepare the VideoBadminton dataset: build a clean clip list and train/val/test splits.

The script reads either the downloaded zip file or the extracted folder, so it can run
before unzipping. It only needs numpy, pandas and matplotlib.

What it does
1. Lists every .mp4 clip under VideoBadminton_Dataset/<NN_Class Name>/, skipping the
   macOS junk files (__MACOSX/, ._*, .DS_Store) that are inside the zip.
2. Parses each file name, e.g.
       2022-09-06_18-01-58_dataset_set1_025_002572_002601_A_00.mp4
       <session date_time>_dataset_<set>_<rally>_<start frame>_<end frame>_<player side>_<class id>
   The released clips have (end - start) frames at 30 fps. The player side is A or B
   (one session writes BB; only the first letter is kept).
3. Drops clips whose name cannot be parsed or that are shorter than --min-frames frames
   (a few clips in the release have 0 frames).
4. Splits the clips 70 / 15 / 15 into train / val / test, stratified by class, with a fixed
   seed so every member of the group (and the teacher) gets exactly the same split.
   --split-mode session keeps every recording session in a single split instead
   (a harder check that the model does not just memorise a session).
5. Writes data/metadata.csv, data/splits/{train,val,test}.csv, data/classes.txt,
   data/class_counts.csv and data/class_counts.png.

Usage
    python scripts/prepare_data.py --data /path/to/VideoBadminton_Dataset.zip
    python scripts/prepare_data.py --data /path/to/extracted_folder --verify
"""
import argparse
import os
import re
import zipfile

import numpy as np
import pandas as pd

CLASS_DIR = re.compile(r"^(\d{2})_(.+)$")
CLIP_NAME = re.compile(
    r"^(?P<session>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})_dataset_(?P<set>set\d+)_(?P<rally>\d+)_"
    r"(?P<start>\d+)_(?P<end>\d+)_(?P<side>[AB]+)_(?P<cls>\d+)\.mp4$")


def list_clips(data):
    """Return relative paths 'VideoBadminton_Dataset/<class>/<file>.mp4' of all clips."""
    if zipfile.is_zipfile(data):
        names = zipfile.ZipFile(data).namelist()
    else:
        names = []
        for d, _, files in os.walk(data):
            for f in files:
                names.append(os.path.relpath(os.path.join(d, f), data).replace(os.sep, "/"))
    keep = []
    for n in names:
        base = os.path.basename(n)
        if not n.lower().endswith(".mp4") or n.startswith("__MACOSX") or base.startswith("._"):
            continue
        keep.append(n)
    return sorted(keep)


def parse(paths):
    rows, bad = [], []
    for p in paths:
        parts = p.split("/")
        cdir = CLASS_DIR.match(parts[-2]) if len(parts) >= 2 else None
        m = CLIP_NAME.match(parts[-1])
        if cdir is None:
            bad.append((p, "class folder not recognised"))
            continue
        row = {"path": p, "label": int(cdir.group(1)), "class_name": cdir.group(2)}
        if m is None:
            bad.append((p, "file name not parsable"))
            continue
        row.update(session=m["session"], rally=int(m["rally"]), side=m["side"][0],
                   start=int(m["start"]), end=int(m["end"]), frames=int(m["end"]) - int(m["start"]),
                   note="")
        # The folder is the official label. A few file names carry a different class id
        # (e.g. 25 clips in 07_Transitional Slice end with _16); we keep the folder label
        # and record the mismatch.
        if int(m["cls"]) != row["label"]:
            row["note"] = f"class id {m['cls']} in file name, folder label used"
        rows.append(row)
    return pd.DataFrame(rows), bad


def verify_frames(df, root):
    """Optionally open every clip with OpenCV and store its real frame count."""
    import cv2
    real = []
    for p in df["path"]:
        cap = cv2.VideoCapture(os.path.join(root, p))
        real.append(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0)
        cap.release()
    df = df.copy()
    df["frames_decoded"] = real
    return df


def split_stratified(df, ratios, seed):
    rng = np.random.default_rng(seed)
    split = np.empty(len(df), dtype=object)
    for _, idx in df.groupby("label").indices.items():
        idx = rng.permutation(idx)
        n = len(idx)
        n_tr = int(round(ratios[0] * n))
        n_va = int(round(ratios[1] * n))
        split[idx[:n_tr]] = "train"
        split[idx[n_tr:n_tr + n_va]] = "val"
        split[idx[n_tr + n_va:]] = "test"
    return split


def split_by_session(df, ratios, seed):
    """Assign whole sessions to splits; greedy so that each split gets close to its share."""
    rng = np.random.default_rng(seed)
    sessions = df.groupby("session").size()
    order = rng.permutation(sessions.index.values)
    target = {"train": ratios[0] * len(df), "val": ratios[1] * len(df), "test": ratios[2] * len(df)}
    filled = {k: 0 for k in target}
    assign = {}
    for s in order:
        k = max(target, key=lambda name: (target[name] - filled[name]) / target[name])
        assign[s] = k
        filled[k] += sessions[s]
    return df["session"].map(assign).values


def plot_counts(counts, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = counts.sort_values("total", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    left = np.zeros(len(order))
    for name, color in [("train", "#1B6B4F"), ("val", "#E9822B"), ("test", "#2C7DA0")]:
        ax.barh(order["class_name"], order[name], left=left, color=color, label=name)
        left += order[name].values
    for y, t in enumerate(order["total"]):
        ax.text(t + 8, y, str(t), va="center", fontsize=8)
    ax.set_xlabel("number of clips")
    ax.set_title("VideoBadminton: clips per class and split")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="VideoBadminton_Dataset.zip or the extracted folder")
    ap.add_argument("--out", default="data", help="output folder for the csv files and the plot")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15])
    ap.add_argument("--split-mode", choices=["stratified", "session"], default="stratified")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-frames", type=int, default=8)
    ap.add_argument("--verify", action="store_true",
                    help="decode every clip header to check its frame count (extracted folder only)")
    args = ap.parse_args()
    assert abs(sum(args.ratios) - 1) < 1e-6, "ratios must sum to 1"

    paths = list_clips(args.data)
    df, bad = parse(paths)
    if args.verify:
        assert not zipfile.is_zipfile(args.data), "--verify needs the extracted folder"
        df = verify_frames(df, args.data)
        too_short = df["frames_decoded"] < args.min_frames
    else:
        too_short = df["frames"] < args.min_frames
    for p in df.loc[too_short, "path"]:
        bad.append((p, f"fewer than {args.min_frames} frames"))
    df = df.loc[~too_short].reset_index(drop=True)

    if args.split_mode == "stratified":
        df["split"] = split_stratified(df, args.ratios, args.seed)
    else:
        df["split"] = split_by_session(df, args.ratios, args.seed)

    os.makedirs(os.path.join(args.out, "splits"), exist_ok=True)
    df.to_csv(os.path.join(args.out, "metadata.csv"), index=False)
    for s in ["train", "val", "test"]:
        df[df["split"] == s].drop(columns="split").to_csv(os.path.join(args.out, "splits", f"{s}.csv"), index=False)
    classes = df.drop_duplicates("label").sort_values("label")[["label", "class_name"]]
    with open(os.path.join(args.out, "classes.txt"), "w") as f:
        for _, r in classes.iterrows():
            f.write(f"{r.label}\t{r.class_name}\n")
    pd.DataFrame(bad, columns=["path", "reason"]).to_csv(os.path.join(args.out, "dropped_clips.csv"), index=False)

    counts = df.pivot_table(index=["label", "class_name"], columns="split", values="path",
                            aggfunc="count", fill_value=0).reset_index()
    for s in ["train", "val", "test"]:
        if s not in counts:
            counts[s] = 0
    counts["total"] = counts[["train", "val", "test"]].sum(axis=1)
    counts = counts[["label", "class_name", "train", "val", "test", "total"]]
    counts.to_csv(os.path.join(args.out, "class_counts.csv"), index=False)
    plot_counts(counts, os.path.join(args.out, "class_counts.png"))

    print(f"clips found: {len(paths)}, kept: {len(df)}, dropped: {len(bad)}, "
          f"kept with a label note: {(df['note'] != '').sum()}")
    print(df["split"].value_counts().reindex(["train", "val", "test"]).to_string())
    print(f"sessions: {df['session'].nunique()}, frames per clip: min {df['frames'].min()}, "
          f"median {int(df['frames'].median())}, max {df['frames'].max()}")
    print(f"largest / smallest class: {counts['total'].max()} / {counts['total'].min()} "
          f"(imbalance {counts['total'].max() / counts['total'].min():.1f}x)")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
