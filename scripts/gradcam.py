"""Grad-CAM for the R(2+1)D models: where in the clip does the network look?

For every validation clip, Grad-CAM (Selvaraju et al., 2017) is computed on the last
convolutional block (layer4) for the true class and up-sampled to the input size
(16 x 112 x 112). The player boxes from scripts/select_players.py are mapped into the same
view, and we measure how much of the Grad-CAM mass falls inside them:

    inside  = sum(cam inside the player boxes) / sum(cam)
    area    = fraction of the image covered by the player boxes
    ratio   = inside / area   (1 = no preference for the players, > 1 = looks at the players)

This is done for the full-frame model and, if given, for the player-crop model, both with
the boxes as detected ("box") and enlarged by 25 % per side so that the racket is included
("box+25%").

Outputs in --out:
    summary.json          mean inside / area / ratio for each model, also split into
                          correctly and wrongly classified clips
    per_class.csv         the same per class
    examples/*.png        one clip per class (and a few mistakes): 4 of the 16 frames with the
                          Grad-CAM overlay and the player boxes (white), full frame on top,
                          player crop below
    overview.png          6 classes in one figure, for the report
    videos/*.mp4          a few clips as videos (full frame | player crop), for the demo

    python scripts/gradcam.py --full runs/main/rgb_full_s42/best.pt \
        --crop runs/main/rgb_crop_s42/best.pt --out runs/gradcam
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.build_cache import player_window  # noqa: E402
from src.dataset import KINETICS_MEAN, KINETICS_STD, VideoClipDataset  # noqa: E402
from src.models import build_model  # noqa: E402

NUM_CLASSES = 18
SHOW_FRAMES = (2, 6, 10, 14)
OVERVIEW = ("Short Serve", "Clear", "Smash", "Drop Shot", "Push Shot", "Lift")


def load(ckpt, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    t = ck["args"]
    model = build_model(t["model"], NUM_CLASSES, pretrained=False, dropout=t["dropout"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), t


class GradCAM:
    def __init__(self, model):
        self.model = model
        model.layer4.register_forward_hook(self._keep)

    def _keep(self, module, inp, out):
        self.act = out
        out.register_hook(self._grad)

    def _grad(self, g):
        self.grad = g

    def __call__(self, x, target):
        """x (N, 3, T, H, W), target (N,) -> cam (N, T, H, W) in [0, 1], probabilities (N, C)."""
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            out = self.model(x)
            out.gather(1, target[:, None]).sum().backward()
        a, g = self.act.detach(), self.grad.detach()
        cam = F.relu((g.mean(dim=(2, 3, 4), keepdim=True) * a).sum(1))  # (N, t, h, w)
        cam = F.interpolate(cam[:, None], size=x.shape[2:], mode="trilinear", align_corners=False)[:, 0]
        cam = cam / (cam.flatten(1).max(1).values.view(-1, 1, 1, 1) + 1e-8)
        return cam.float().cpu().numpy(), out.detach().float().softmax(1).cpu().numpy()


def box_masks(z, n, view, t_args, enlarge):
    """Player boxes of clip n mapped into the network input: (T, crop, crop) bool, or None."""
    if not bool(z["has"][n]):
        return None
    H, W = z["hw"][n]
    R, C = t_args["resize"], t_args["crop"]
    o = (R - C) // 2
    if view == "crop":
        win = player_window(z, n, "both", 0.15, 0.3)
        if win is None:
            return None
        x0, y0, x1, y1 = win
        sx, sy, ox, oy = R / (x1 - x0), R / (y1 - y0), x0, y0
    else:
        sx, sy, ox, oy = R / W, R / H, 0, 0
    T = z["near_box"].shape[1]
    m = np.zeros((T, C, C), bool)
    for side in ("near", "far"):
        for t in range(T):
            if not z[side + "_valid"][n][t]:
                continue
            bx0, by0, bx1, by1 = z[side + "_box"][n][t]
            dw, dh = (bx1 - bx0) * enlarge, (by1 - by0) * enlarge
            c = [(bx0 - dw - ox) * sx - o, (by0 - dh - oy) * sy - o, (bx1 + dw - ox) * sx - o, (by1 + dh - oy) * sy - o]
            c = [int(round(np.clip(v, 0, C))) for v in c]
            m[t, c[1]:c[3], c[0]:c[2]] = True
    return m if m.any() else None


def to_rgb(x):
    """Normalised clip (3, T, H, W) tensor -> (T, H, W, 3) uint8."""
    mean = torch.tensor(KINETICS_MEAN).view(3, 1, 1, 1)
    std = torch.tensor(KINETICS_STD).view(3, 1, 1, 1)
    return ((x.cpu() * std + mean).clamp(0, 1) * 255).byte().permute(1, 2, 3, 0).numpy()


def overlay(rgb, cam, view, h=224, mask=None):
    """Grad-CAM on top of one frame (BGR). The full frame is shown at 16:9 again, and the
    player boxes are outlined in white."""
    w = int(round(h * 16 / 9)) if view == "full" else h
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap((cv2.resize(cam, (w, h)) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    img = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.55, heat, 0.45, 0)
    if mask is not None:
        m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, (255, 255, 255), 1)
    return img


def pad_to(img, width):
    if img.shape[1] >= width:
        return img
    return np.concatenate([img, np.full((img.shape[0], width - img.shape[1], 3), 255, np.uint8)], 1)


def run_model(name, ckpt, root, csv, z, index, a, device):
    model, t = load(ckpt, device)
    gc = GradCAM(model)
    ds = VideoClipDataset(csv, root, num_frames=t["num_frames"], resize=t["resize"], crop=t["crop"], train=False)
    dl = DataLoader(ds, a.bs, shuffle=False, num_workers=a.workers)
    rows, keep, k = [], {}, 0
    for x, y in dl:
        cams, prob = gc(x.to(device), y.to(device))
        for j in range(len(y)):
            path = ds.df["path"].iloc[k]
            rec = dict(path=path, label=int(y[j]), pred=int(prob[j].argmax()), prob_true=float(prob[j, y[j]]))
            n = index.get(path)
            for tag, enl in (("box", 0.0), ("box25", 0.25)):
                m = box_masks(z, n, name, t, enl) if n is not None else None
                if m is not None and m.shape[0] == cams.shape[1]:
                    cam = cams[j]
                    rec[f"inside_{tag}"] = float(cam[m].sum() / max(cam.sum(), 1e-8))
                    rec[f"area_{tag}"] = float(m.mean())
            rows.append(rec)
            if path in a.keep_paths:
                keep[path] = (to_rgb(x[j]), cams[j], box_masks(z, n, name, t, 0.0) if n is not None else None)
            k += 1
        print(f"    {name}: {k}/{len(ds)}", flush=True)
    return pd.DataFrame(rows), keep


def stats(df):
    out = {"clips": int(len(df)), "accuracy": float((df.label == df.pred).mean())}
    for tag in ("box", "box25"):
        d = df.dropna(subset=[f"inside_{tag}"])
        s = {"clips_with_boxes": int(len(d)), "inside": float(d[f"inside_{tag}"].mean()),
             "area": float(d[f"area_{tag}"].mean()),
             "ratio": float((d[f"inside_{tag}"] / d[f"area_{tag}"]).mean())}
        for ok, nm in ((True, "correct"), (False, "wrong")):
            e = d[(d.label == d.pred) == ok]
            s[f"inside_{nm}"] = float(e[f"inside_{tag}"].mean()) if len(e) else None
        out[tag] = s
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full", required=True, help="checkpoint of the full-frame R(2+1)D")
    p.add_argument("--crop", default=None, help="checkpoint of the player-crop R(2+1)D")
    p.add_argument("--full-root", default="data/cache_full")
    p.add_argument("--crop-root", default="data/cache_player")
    p.add_argument("--players", default="data/pose/players.npz")
    p.add_argument("--split", default="val", choices=["val"], help="Grad-CAM is only looked at on validation")
    p.add_argument("--classes", default="data/classes.txt")
    p.add_argument("--out", default="runs/gradcam")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--videos", type=int, default=6, help="number of example clips written as mp4")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(a.out, "examples"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "videos"), exist_ok=True)

    csv = f"data/splits/{a.split}.csv"
    df = pd.read_csv(csv)
    names = [l.rstrip("\n").split("\t")[1] for l in open(a.classes)]
    z = dict(np.load(a.players))
    index = {q: i for i, q in enumerate(z["paths"])}

    # Example clips: one random clip per class (chosen before looking at any prediction).
    rng = np.random.default_rng(a.seed)
    examples = [df[df.label == c].path.iloc[rng.integers((df.label == c).sum())] for c in range(NUM_CLASSES)]
    a.keep_paths = set(examples)

    models = [("full", a.full, a.full_root)] + ([("crop", a.crop, a.crop_root)] if a.crop else [])
    res, kept, summary = {}, {}, {}
    for name, ckpt, root in models:
        print(f"Grad-CAM: {name} ({ckpt})", flush=True)
        res[name], kept[name] = run_model(name, ckpt, root, csv, z, index, a, device)
        res[name].to_csv(os.path.join(a.out, f"clips_{name}.csv"), index=False)
        summary[name] = stats(res[name])
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

    per_class = []
    for name in res:
        d = res[name]
        for c in range(NUM_CLASSES):
            e = d[d.label == c]
            per_class.append(dict(model=name, label=c, class_name=names[c], n=len(e),
                                  recall=float((e.pred == c).mean()),
                                  inside_box=float(e.inside_box.mean()), area_box=float(e.area_box.mean()),
                                  inside_box25=float(e.inside_box25.mean()), area_box25=float(e.area_box25.mean())))
    pd.DataFrame(per_class).to_csv(os.path.join(a.out, "per_class.csv"), index=False)

    # Figures: one per example class (full frame on top, player crop below) and an overview.
    def strip(name, path):
        rgb, cam, mask = kept[name][path]
        d = res[name].set_index("path").loc[path]
        tiles = [overlay(rgb[t], cam[t], name, mask=None if mask is None else mask[t]) for t in SHOW_FRAMES]
        img = np.concatenate(tiles, 1)
        txt = f"{name}: true {names[int(d.label)]}, pred {names[int(d.pred)]} ({d.prob_true:.2f})"
        bar = np.full((28, img.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        return np.concatenate([bar, img], 0)

    for c, path in enumerate(examples):
        rows = [strip(name, path) for name in res]
        width = max(r.shape[1] for r in rows)
        img = np.concatenate([pad_to(r, width) for r in rows], 0)
        cv2.imwrite(os.path.join(a.out, "examples", f"{c:02d}_{names[c].replace(' ', '_')}.png"), img)
    over = [strip("full", examples[names.index(n)]) for n in OVERVIEW if n in names]
    cv2.imwrite(os.path.join(a.out, "overview.png"), np.concatenate(over, 0))
    if "crop" in res:
        over = [strip("crop", examples[names.index(n)]) for n in OVERVIEW if n in names]
        cv2.imwrite(os.path.join(a.out, "overview_crop.png"), np.concatenate(over, 0))

    # Videos for the demo: full frame | player crop, 16 frames at 6 fps, each frame shown twice.
    for c, path in enumerate(examples[:a.videos] if a.videos else []):
        rgb_f, cam_f, _ = kept["full"][path]
        fn = os.path.join(a.out, "videos", f"{c:02d}_{names[c].replace(' ', '_')}.mp4")
        frames = []
        for t in range(len(cam_f)):
            tiles = [overlay(rgb_f[t], cam_f[t], "full", 336)]
            if "crop" in kept:
                rgb_c, cam_c, _ = kept["crop"][path]
                tiles.append(overlay(rgb_c[t], cam_c[t], "crop", 336))
            frames.append(np.concatenate(tiles, 1))
        w = cv2.VideoWriter(fn, cv2.VideoWriter_fourcc(*"mp4v"), 6, (frames[0].shape[1], frames[0].shape[0]))
        for f in frames:
            w.write(f)
            w.write(f)
        w.release()

    print(json.dumps(summary, indent=1))
    print(f"Grad-CAM results in {a.out}")


if __name__ == "__main__":
    main()
