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
  2. Near player = candidate whose feet are lowest in the image; far player = the largest
     remaining candidate further away (spectators behind the far end are smaller). Frames where a player is missing are filled with the
     nearest frame where he was found.
  3. Hitting player. The file name says which player hits (side A or B) but not whether
     that player is on the near or the far side, so the letter has to be mapped to
     near/far once per recording session. Three rules:
       --hitter overhead : (default) in the TRAINING clips of overhead strokes (clear, smash,
                           drop shot, cut) the hitter is the player whose wrist goes highest
                           above his shoulders. These clips vote whether "A" is the near or the
                           far player. Players change ends between games, so every clip uses the
                           --window votes closest to it in time within its recording session.
                           Only training labels are used, never val/test labels.
       --hitter side     : the same per-session vote, but with the wrist-motion rule below.
       --hitter motion   : clip by clip, the player whose wrists move more (weak cue: the
                           opponent also runs and moves his arms).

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
        i = order[0]
        res["near_box"][t], res["near_kps"][t], res["near_valid"][t] = boxes[t, i], kps[t, i], True
        # far player: among the others standing further away, the LARGEST person (people behind the
        # far baseline or beside the court are further away and therefore smaller)
        rest = [j for j in order[1:] if feet[t, j] < feet[t, i] - 0.03 * H]
        if rest:
            j = max(rest, key=lambda q: bh[t, q] * scores[t, q])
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


OVERHEAD = {5, 8, 12, 14}  # Drop Shot, Cut, Clear, Smash


def wrist_height(kps, valid):
    """Highest wrist position above the shoulders over the clip, in torso lengths."""
    if not valid.any():
        return -9.0
    k = kps[valid]
    sho = k[:, [5, 6], 1].mean(1)
    hip = k[:, [11, 12], 1].mean(1)
    torso = np.median(np.abs(hip - sho)) + 1e-6
    w = k[:, [L_WRIST, R_WRIST]]
    good = w[..., 2] > -1.0  # keypoint logit: drop very unsure wrists
    if not good.any():
        return -9.0
    elev = np.where(good, (sho[:, None] - w[..., 1]) / torso, -9.0)
    return float(elev.max())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/pose_raw")
    p.add_argument("--meta", default="data/metadata.csv")
    p.add_argument("--out", default="data/pose/players.npz")
    p.add_argument("--min-score", type=float, default=0.6)
    p.add_argument("--min-height", type=float, default=30)
    p.add_argument("--court-top", type=float, default=0.40, help="feet must be below this fraction of the image height")
    p.add_argument("--top-x", type=float, default=0.25, help="left limit of the court area at the far end (fraction of W)")
    p.add_argument("--bottom-x", type=float, default=-0.05, help="left limit at the bottom of the image")
    p.add_argument("--hitter", default="overhead", choices=["overhead", "side", "motion"])
    p.add_argument("--train-csv", default="data/splits/train.csv")
    p.add_argument("--window", type=int, default=15, help="overhead votes (closest in time) used per clip")
    p.add_argument("--min-margin", type=float, default=0.3, help="overhead vote only when one wrist is this much higher (torso lengths)")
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
    height = np.zeros((N, 2), np.float32)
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
        height[n] = [wrist_height(r["near_kps"], r["near_valid"]), wrist_height(r["far_kps"], r["far_valid"])]

    both = has & out["near_valid"].any(1) & out["far_valid"].any(1)
    hit_motion = (motion[:, 1] > motion[:, 0]).astype(np.int8)  # 0 = near, 1 = far
    hit_motion[~out["far_valid"].any(1)] = 0
    side = meta["side"].astype(str).str[0].values
    is_a = side == "A"
    train = set(pd.read_csv(a.train_csv)["path"])
    labels = meta["label"].values

    def session_vote(hit_guess, use):
        """Per session: fraction of voting clips where (side A) == (guess is near)."""
        res = {}
        for sess, g in meta.groupby("session"):
            idx = np.array([i for i in g.index.values if use[i]])
            res[sess] = (np.mean(is_a[idx] == (hit_guess[idx] == 0)), len(idx)) if len(idx) else (0.5, 0)
        return res

    # overhead rule: training clips of overhead strokes with a clear height difference
    hit_over = (height[:, 1] > height[:, 0]).astype(np.int8)
    use_over = has & both & np.isin(labels, list(OVERHEAD)) & meta["path"].isin(train).values \
        & (np.abs(height[:, 0] - height[:, 1]) >= a.min_margin)
    vote_over = session_vote(hit_over, use_over)
    vote_motion = session_vote(hit_motion, has & both)
    vote = vote_over if a.hitter == "overhead" else vote_motion

    # Players change ends between games, so "A is near" can flip inside one recording.
    # Each clip therefore uses the --window overhead votes closest to it in time (same session,
    # its own vote left out). Sessions without overhead votes fall back to the motion vote.
    start = meta["start"].values.astype(float)
    hit_side = np.zeros(N, np.int8)
    loo_ok, loo_n, flips, fallback = 0, 0, 0, 0
    print("\nsession              clips  votes  A=near  (motion)  ends switched")
    for sess, g in meta.groupby("session"):
        idx = g.index.values
        vidx = np.array([i for i in idx if use_over[i]]) if a.hitter == "overhead" else np.array([], int)
        votes = (is_a[vidx] == (hit_over[vidx] == 0)).astype(float) if len(vidx) else np.array([])
        local = {}
        for i in idx:
            if len(vidx) >= 3:
                d = np.abs(start[vidx] - start[i]) + np.where(vidx == i, 1e12, 0)  # leave its own vote out
                near_votes = votes[np.argsort(d)[:a.window]]
                local[i] = near_votes.mean() >= 0.5
            else:
                local[i] = vote_motion[sess][0] >= 0.5
        if len(vidx) < 3:
            fallback += 1
        for j, i in enumerate(vidx):
            loo_ok += local[i] == bool(votes[j]); loo_n += 1
        seq = [local[i] for i in idx[np.argsort(start[idx])]]
        sw = sum(x != y for x, y in zip(seq, seq[1:]))
        flips += sw > 0
        for i in idx:
            hit_side[i] = 0 if (is_a[i] == local[i]) else 1
        frac = votes.mean() if len(votes) else float("nan")
        print(f"{sess}  {len(idx):5d}  {len(vidx):5d}   {frac:.2f}   ({vote_motion[sess][0]:.2f})   {sw}"
              f"{'   <- no overhead votes, motion fallback' if len(vidx) < 3 else ''}")
    hitter = hit_motion if a.hitter == "motion" else hit_side
    if loo_n:
        print(f"\nleave-one-out check on {loo_n} overhead training clips: the time-local A/near mapping "
              f"agrees with the clip's own wrist cue in {loo_ok / loo_n:.3f} of them")
    print(f"sessions where the players changed ends: {flips}; sessions on the motion fallback: {fallback}")
    # how often does the chosen hitter raise the wrist higher in overhead TRAINING clips (sanity check)
    chk = use_over
    print(f"overhead training clips used for voting: {chk.sum()}; chosen hitter = higher wrist in "
          f"{np.mean(hitter[chk] == hit_over[chk]):.3f} of them")
    print(f"\nclips with detections: {has.sum()}/{N}; both players found: {both.sum()}/{N}")
    print(f"frames with near player: {out['near_valid'][has].mean():.3f}, far player: {out['far_valid'][has].mean():.3f}")
    print(f"motion rule agrees with the chosen rule on {np.mean(hit_motion[has] == hitter[has]):.3f} of clips")
    print(f"hitter = near in {np.mean(hitter[has] == 0):.3f} of clips ({a.hitter} rule)")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, paths=np.array(meta["path"].tolist(), dtype=str), hw=hw, has=has, motion=motion, wrist_height=height,
                        hitter=hitter, hitter_motion=hit_motion, hitter_side=hit_side, hitter_overhead=hit_over, **out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
