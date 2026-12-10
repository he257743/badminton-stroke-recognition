"""Draw the selected players, their skeletons and the crop window on a few clips, to check
scripts/select_players.py by eye (and for the skeleton figures of the report).

    python scripts/show_players.py --root /content/raw --n 6 --out runs/check_players.png
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.build_cache import player_window  # noqa: E402

EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def draw(img, kps, box, color, thick):
    x0, y0, x1, y1 = box.astype(int)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, thick)
    for a, b in EDGES:
        cv2.line(img, tuple(kps[a, :2].astype(int)), tuple(kps[b, :2].astype(int)), color, thick)
    for j in range(17):
        cv2.circle(img, tuple(kps[j, :2].astype(int)), thick + 2, color, -1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="folder with the full-size VideoBadminton_Dataset/")
    p.add_argument("--players", default="data/pose/players.npz")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--frames", type=int, default=4, help="frames per clip")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target", default="both", choices=["both", "hitter"])
    p.add_argument("--out", default="runs/check_players.png")
    a = p.parse_args()
    z = np.load(a.players)
    rng = np.random.default_rng(a.seed)
    picks = rng.choice(np.flatnonzero(z["has"]), a.n, replace=False)
    raw_idx = {}
    rows = []
    for n in picks:
        path = str(z["paths"][n])
        cap = cv2.VideoCapture(os.path.join(a.root, path))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        T = z["near_box"].shape[1]
        from src.dataset import sample_indices
        idx = sample_indices(len(frames), T, train=False)
        hit = "near" if int(z["hitter"][n]) == 0 else "far"
        win = player_window(z, n, a.target, 0.15, 0.3)
        tiles = []
        for t in np.linspace(0, T - 1, a.frames).astype(int):
            img = frames[idx[t]].copy()
            for name in ("near", "far"):
                if z[name + "_valid"][n].any():
                    col = (0, 200, 255) if name == hit else (255, 160, 0)
                    draw(img, z[name + "_kps"][n, t], z[name + "_box"][n, t], col, 3 if name == hit else 2)
            if win is not None:
                cv2.rectangle(img, win[:2], win[2:], (0, 255, 0), 3)
            tiles.append(cv2.resize(img, (480, 270)))
        row = np.hstack(tiles)
        cv2.putText(row, os.path.basename(path)[:60] + f"  hitter={hit}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        rows.append(row)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cv2.imwrite(a.out, np.vstack(rows))
    print("saved", a.out, "(orange/yellow = hitting player, blue = opponent, green = crop window)")


if __name__ == "__main__":
    main()
