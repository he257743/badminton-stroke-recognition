"""Re-encode every clip once as a small video so that training does not decode 1280x720
frames again in every epoch (decoding the full-size clips is the bottleneck on Colab).

--mode full   : the whole frame is resized to size x size (full-frame baseline).
--mode player : a square window around the players (from scripts/select_players.py) is cut
                out of every frame and resized to size x size. --target both (default) uses
                the union of both players' boxes: it removes walls, spectators and the next
                court without having to know which player hits. --target hitter uses only
                the hitting player (needs a reliable hitter, see select_players.py). The
                window is fixed for the whole clip, so the camera stays still.

The cache mirrors the original folder structure, so the same split csv files work with
--root data/cache_full.

Example:
    python scripts/build_cache.py --root data --out data/cache_full --size 128 --procs 4
    python scripts/build_cache.py --root data --mode player --players data/pose/players.npz \
        --out data/cache_player --size 128
"""
import argparse
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

ARGS = None
CROPS = {}


def player_window(z, n, target, margin, min_frac):
    """Crop window of clip n: around both players (default) or around the hitting player."""
    if target == "hitter":
        name = "near" if int(z["hitter"][n]) == 0 else "far"
        return crop_window(z[name + "_box"][n], z[name + "_valid"][n], z["hw"][n], margin, min_frac)
    box = np.concatenate([z["near_box"][n], z["far_box"][n]])
    valid = np.concatenate([z["near_valid"][n], z["far_valid"][n]])
    return crop_window(box, valid, z["hw"][n], margin, min_frac)


def crop_window(box, valid, hw, margin, min_frac):
    """Square window (x0, y0, x1, y1) around the union of the player boxes."""
    H, W = hw
    if not valid.any():
        return None
    b = box[valid]
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    side = min(max(side, min_frac * H), H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = int(np.clip(cx - side / 2, 0, W - side)); y0 = int(np.clip(cy - side / 2, 0, H - side))
    return x0, y0, x0 + int(side), y0 + int(side)


def _init(args, crops):
    """Pool initializer: on Windows the workers start fresh, so pass the settings explicitly."""
    global ARGS, CROPS
    ARGS, CROPS = args, crops


def convert(rel):
    src = os.path.join(ARGS.root, rel)
    dst = os.path.join(ARGS.out, rel)
    if os.path.exists(dst) and not ARGS.overwrite:
        return rel, "skip"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer, n = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        win = CROPS.get(rel)
        if win is not None:
            frame = frame[win[1]:win[3], win[0]:win[2]]
        small = cv2.resize(frame, (ARGS.size, ARGS.size), interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ARGS.size, ARGS.size))
        writer.write(small)
        n += 1
    cap.release()
    if writer is not None:
        writer.release()
    return rel, n


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data", help="folder that contains VideoBadminton_Dataset/")
    p.add_argument("--meta", default="data/metadata.csv")
    p.add_argument("--out", default="data/cache_full")
    p.add_argument("--mode", default="full", choices=["full", "player"])
    p.add_argument("--players", default="data/pose/players.npz")
    p.add_argument("--target", default="both", choices=["both", "hitter"],
                   help="crop around both players (default) or only the hitting player")
    p.add_argument("--margin", type=float, default=0.15, help="extra space around the players, per side")
    p.add_argument("--min-frac", type=float, default=0.3, help="smallest window, as a fraction of the image height")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    ARGS = p.parse_args()
    rels = pd.read_csv(ARGS.meta)["path"].tolist()
    if ARGS.mode == "player":
        z = np.load(ARGS.players)
        nofall = 0
        for n, path in enumerate(z["paths"]):
            win = player_window(z, n, ARGS.target, ARGS.margin, ARGS.min_frac)
            if win is None:
                nofall += 1
            CROPS[str(path)] = win
        print(f"player windows for {len(CROPS) - nofall} clips; {nofall} fall back to the full frame")
    if os.name == "nt" and not os.path.abspath(ARGS.root).isascii():
        raise SystemExit(f"OpenCV on Windows cannot read paths with non-ASCII characters: {os.path.abspath(ARGS.root)}\n"
                         "Move the project to a plain path such as D:\\badminton and run again.")
    bad = 0
    with Pool(ARGS.procs, initializer=_init, initargs=(ARGS, CROPS)) as pool:
        for k, (rel, n) in enumerate(pool.imap_unordered(convert, rels, chunksize=8), 1):
            if n == 0:
                bad += 1
                print("could not decode", rel)
            if k % 500 == 0:
                print(f"{k}/{len(rels)} done", flush=True)
    print(f"finished: {len(rels)} clips, {bad} failed, cache in {ARGS.out}")


if __name__ == "__main__":
    main()
