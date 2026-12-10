"""Turn the raw Keypoint R-CNN detections into the two players of every clip and pick the
hitting player. Runs on the CPU in a few seconds; it can be re-run with other settings
without running the detector again.

Steps for each clip:
  1. Keep person detections that stand on the court: score >= --min-score, box height
     >= --min-height px, and feet (bottom centre of the box) inside a trapezoid that
     follows the court in the fixed rear camera view: from --court-top * H (far end,
     x within --top-x .. 1 - --top-x) down to the bottom of the image (x within
     --bottom-x .. 1 - --bottom-x). Spectators, umpire and people on the next court
     are outside it.
  2. Near player = candidate whose feet are lowest in the image; far player = candidate
     whose feet are highest. Frames where a player is missing are filled with the
     nearest frame where he was found.
  3. Hitting player. The file name says which player hits (side A or B), but not whether
     that player is on the near or the far side. We measure, for both players, how much
     the wrists move relative to body height (the racket arm swings during a stroke), and
     use it in one of two ways:
       --hitter motion : the player with more wrist motion in this clip
       --hitter side   : (default) per recording session, the side letter is mapped to
                         near/far by majority vote of the motion rule, which is more
                         robust than deciding clip by clip.

Output: data/pose/players.npz with arrays aligned to the order of data/metadata.csv.

Example:
    python scripts/select_players.py --raw data/pose_raw --out data/pose/players.npz
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

L_WRIST, R_WRIST = 9, 10


def fill_missing(arr, valid):
    """arr (T,...) with valid (T,) -> copy nearest valid frame into invalid ones."""
    if valid.all() or not valid.any():
        return arr
    good = np.flatnonzero(valid)
    out = arr.copy()
    for t in np.flatnonzero(~valid):
        out[t] = arr[good[np.abs(good - t).argmin()]]
    return out


def pick_players(boxes, scores, kps, hw, a):
    """boxes (T,K,4), scores (T,K), kps (T,K,17,3) -> near/far boxes, keypoints and valid flags."""
    T, K = scores.shape
    H, W = hw
    cx = (boxes[..., 0] + boxes[..., 2]) / 2
    bh = boxes[..., 3] - boxes[..., 1]
    feet = boxes[..., 3]
    v = feet / H
    frac = np.clip((v - a.court_top) / (1 - a.court_top), 0, 1)   # 0 at the far end, 1 at the bottom
    xmin = (a.top_x + (a.bottom_x - a.top_x) * frac) * W
    ok = (scores >= a.min_score) & (bh >= a.min_height) & (v >= a.court_top) & (cx >= xmin) & (cx <= W - xmin)
    res = {}
    for name in ("near", "far"):
        res[name + "_box"] = np.zeros((T, 4), np.float32)
        res[name + "_kps"] = np.zeros((T, 17, 3), np.float32)
        res[name + "_valid"] = np.zeros(T, bool)
    for t in range(T):
        c = np.flatnonzero(ok[t])
        if len(c) == 0:
            continue
        order = c[np.argsort(-feet[t, c])]  # lowest feet first = nearest to the camera
        res["near_box"][t], res["near_kps"][t], res["near_valid"][t] = boxes[t, order[0]], kps[t, order[0]], True
        if len(order) > 1:
            j = order[-1]
            res["far_box"][t], res["far_kps"][t], res["far_valid"][t] = boxes[t, j], kps[t, j], True
    for name in ("near", "far"):
        v = res[name + "_valid"]
        res[name + "_box"] = fill_missing(res[name + "_box"], v)
        res[name + "_kps"] = fill_missing(res[name + "_kps"], v)
    return res


def wrist_motion(kps, box, valid):
    """Total wrist movement over the clip divided by the median body height."""
    if valid.sum() < 2:
        return 0.0
    h = np.median((box[:, 3] - box[:, 1])[valid]) + 1e-6
    w = kps[:, [L_WRIST, R_WRIST], :2]
    d = np.linalg.norm(np.diff(w, axis=0), axis=-1).max(axis=1)  # faster wrist per step
    return float(d.sum() / h)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/pose_raw")
    p.add_argument("--meta", default="data/metadata.csv")
    p.add_argument("--out", default="data/pose/players.npz")
    p.add_argument("--min-score", type=float, default=0.6)
    p.add_argument("--min-height", type=float, default=30)
    p.add_argument("--court-top", type=float, default=0.40, help="feet must be below this fraction of the image height")
    p.add_argument("--top-x", type=float, default=0.18, help="left limit of the court area at the far end (fraction of W)")
    p.add_argument("--bottom-x", type=float, default=-0.05, help="left limit at the bottom of the image")
    p.add_argument("--hitter", default="side", choices=["side", "motion"])
    a = p.parse_args()

    files = sorted(glob.glob(os.path.join(a.raw, "shard_*.npz")))
    if not files:
        raise SystemExit(f"no shards in {a.raw}")
    raw = {}
    for f in files:
        z = np.load(f, allow_pickle=False)
        for i, path in enumerate(z["paths"]):
            raw[str(path)] = (z["boxes"][i].astype(np.float32), z["scores"][i].astype(np.float32),
                              z["kps"][i].astype(np.float32), z["hw"][i])
    meta = pd.read_csv(a.meta)
    missing = [q for q in meta["path"] if q not in raw]
    if missing:
        print(f"warning: {len(missing)} clips have no detections yet (extraction not finished?)")

    N, T = len(meta), next(iter(raw.values()))[1].shape[0]
    out = {k: np.zeros((N, T, 4), np.float32) for k in ("near_box", "far_box")}
    out.update({k: np.zeros((N, T, 17, 3), np.float32) for k in ("near_kps", "far_kps")})
    out.update({k: np.zeros((N, T), bool) for k in ("near_valid", "far_valid")})
    hw = np.zeros((N, 2), np.int32)
    motion = np.zeros((N, 2), np.float32)
    has = np.zeros(N, bool)
    for n, path in enumerate(meta["path"]):
        if path not in raw:
            continue
        b, s, k, size = raw[path]
        r = pick_players(b, s, k, size, a)
        for key in out:
            out[key][n] = r[key]
        hw[n], has[n] = size, True
        motion[n] = [wrist_motion(r["near_kps"], r["near_box"], r["near_valid"]),
                     wrist_motion(r["far_kps"], r["far_box"], r["far_valid"])]

    both = has & out["near_valid"].any(1) & out["far_valid"].any(1)
    hit_motion = (motion[:, 1] > motion[:, 0]).astype(np.int8)  # 0 = near, 1 = far
    hit_motion[~out["far_valid"].any(1)] = 0
    side = meta["side"].astype(str).str[0].values
    # per session: does side "A" mean the near or the far player?
    a_is_near = {}
    print("\nsession              clips  A=near agreement")
    for sess, g in meta[has].groupby("session"):
        idx = g.index.values
        agree = np.mean((side[idx] == "A") == (hit_motion[idx] == 0))
        a_is_near[sess] = agree >= 0.5
        print(f"{sess}  {len(idx):5d}  {agree:.2f}  -> A is {'near' if agree >= 0.5 else 'far'}")
    hit_side = np.array([0 if ((sd == "A") == a_is_near.get(ss, True)) else 1
                         for sd, ss in zip(side, meta["session"])], np.int8)
    hitter = hit_side if a.hitter == "side" else hit_motion

    print(f"\nclips with detections: {has.sum()}/{N}; both players found: {both.sum()}/{N}")
    print(f"frames with near player: {out['near_valid'][has].mean():.3f}, far player: {out['far_valid'][has].mean():.3f}")
    print(f"motion rule agrees with side rule on {np.mean(hit_motion[has] == hit_side[has]):.3f} of clips")
    print(f"hitter = near in {np.mean(hitter[has] == 0):.3f} of clips ({a.hitter} rule)")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, paths=np.array(meta["path"].tolist(), dtype=str), hw=hw, has=has, motion=motion,
                        hitter=hitter, hitter_motion=hit_motion, hitter_side=hit_side, **out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
