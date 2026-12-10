"""Detect people and their 17 COCO body keypoints in every clip (Keypoint R-CNN, torchvision).

For each clip the same 16 frames that the models see at test time are taken (segment-based
sampling, middle frame of each segment). Up to --max-people detections per frame are kept,
so choosing the two players (and the hitting one) can be redone later on the CPU with
scripts/select_players.py, without running the detector again.

Results are written in shards of --shard-size clips. A finished shard is never redone, so the
run can simply be started again after a Colab disconnect.

Example (Colab, GPU, ~2-3 h for all 7,797 clips on a T4):
    python scripts/extract_pose.py --root /content/raw --out data/pose_raw
Quick test on a few clips:
    python scripts/extract_pose.py --root /content/raw --out /content/pose_test --limit 20
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import sample_indices  # noqa: E402


class ClipFrames(Dataset):
    """Decodes one clip and returns its T sampled frames (RGB, full resolution)."""

    def __init__(self, root, paths, num_frames):
        self.root, self.paths, self.T = root, paths, num_frames

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        cap = cv2.VideoCapture(os.path.join(self.root, self.paths[i]))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if not frames:
            return i, None, None, 0
        idx = sample_indices(len(frames), self.T, train=False)
        x = np.stack([cv2.cvtColor(frames[j], cv2.COLOR_BGR2RGB) for j in idx])  # T,H,W,3
        return i, torch.from_numpy(x), torch.from_numpy(idx.astype(np.int16)), len(frames)


def load_detector(min_size, device):
    from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn
    model = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1,
                                      min_size=min_size, max_size=int(min_size * 16 / 9) + 1,
                                      box_score_thresh=0.3)
    return model.eval().to(device)


@torch.no_grad()
def detect(model, frames, device, k, amp):
    """frames: (T,H,W,3) uint8 -> boxes (T,k,4), scores (T,k), keypoints (T,k,17,3)."""
    T = frames.shape[0]
    imgs = [f.permute(2, 0, 1).float().div(255).to(device) for f in frames]
    with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
        outs = model(imgs)
    boxes = np.zeros((T, k, 4), np.float32)
    scores = np.zeros((T, k), np.float32)
    kps = np.zeros((T, k, 17, 3), np.float32)
    for t, o in enumerate(outs):
        keep = (o["labels"] == 1).nonzero().flatten()[:k]  # person class, already sorted by score
        n = len(keep)
        if n:
            boxes[t, :n] = o["boxes"][keep].float().cpu().numpy()
            scores[t, :n] = o["scores"][keep].float().cpu().numpy()
            kp = o["keypoints"][keep].float().cpu().numpy()          # x, y, visibility
            kp[..., 2] = o["keypoints_scores"][keep].float().cpu().numpy()  # per-joint score instead
            kps[t, :n] = kp
    return boxes, scores, kps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="folder that contains VideoBadminton_Dataset/ (full-size videos)")
    p.add_argument("--meta", default="data/metadata.csv")
    p.add_argument("--out", default="data/pose_raw")
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--max-people", type=int, default=4)
    p.add_argument("--min-size", type=int, default=720, help="detector input height (720 = native)")
    p.add_argument("--shard-size", type=int, default=250)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="only the first N clips (test)")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    paths = pd.read_csv(a.meta)["path"].tolist()
    if a.limit:
        paths = paths[:a.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_detector(a.min_size, device)
    T, K = a.num_frames, a.max_people
    shards = [paths[s:s + a.shard_size] for s in range(0, len(paths), a.shard_size)]
    print(f"{len(paths)} clips, {len(shards)} shards, device {device}", flush=True)

    t_all = time.time()
    for si, sp in enumerate(shards):
        fn = os.path.join(a.out, f"shard_{si:03d}.npz")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        n = len(sp)
        res = dict(boxes=np.zeros((n, T, K, 4), np.float32), scores=np.zeros((n, T, K), np.float32),
                   kps=np.zeros((n, T, K, 17, 3), np.float32), frame_idx=np.zeros((n, T), np.int16),
                   n_frames=np.zeros(n, np.int32), hw=np.zeros((n, 2), np.int32))
        dl = DataLoader(ClipFrames(a.root, sp, T), batch_size=None, num_workers=a.workers)
        for i, frames, idx, nf in dl:
            if frames is None:
                print("could not decode", sp[i], flush=True)
                continue
            b, s, k = detect(model, frames, device, K, not a.no_amp)
            res["boxes"][i], res["scores"][i], res["kps"][i] = b, s, k
            res["frame_idx"][i], res["n_frames"][i] = idx.numpy(), nf
            res["hw"][i] = frames.shape[1:3]
        tmp = fn + ".tmp.npz"
        np.savez_compressed(tmp, paths=np.array(sp), **{k: v.astype(np.float16) if v.dtype == np.float32 else v
                                                        for k, v in res.items()})
        os.replace(tmp, fn)
        el = time.time() - t0
        print(f"shard {si + 1}/{len(shards)} done: {n} clips in {el:.0f}s ({n * T / el:.1f} frames/s)", flush=True)
    print(f"finished in {(time.time() - t_all) / 60:.1f} min -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
