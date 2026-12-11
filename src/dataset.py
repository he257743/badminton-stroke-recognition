"""Video clip dataset for VideoBadminton.

Each item is one stroke clip turned into a tensor of shape (3, T, H, W):
  * T frames are sampled with segment-based sampling: the clip is split into T equal
    segments and one frame is taken from each (a random one when training, the middle
    one when testing). Clips are short (median 31 frames at 30 fps), so 16 frames cover
    the whole stroke.
  * The full 1280x720 frame is resized to resize x resize and then cropped to
    crop x crop (random crop + horizontal flip for training, centre crop for testing).
  * Pixels are normalised with the Kinetics-400 mean / std used by torchvision video models.

Player-centric cropping is done beforehand: scripts/build_cache.py --mode player writes the
cropped clips, which are then read with this same class.
"""
import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)


def sample_indices(n_frames, num_samples, train, rng=None):
    """Segment-based sampling of `num_samples` frame indices out of `n_frames`."""
    n_frames = max(int(n_frames), 1)
    edges = np.linspace(0, n_frames, num_samples + 1)
    if train:
        rng = rng or np.random
        idx = [int(rng.uniform(edges[i], max(edges[i + 1], edges[i] + 1e-6))) for i in range(num_samples)]
    else:
        idx = [int((edges[i] + edges[i + 1]) / 2) for i in range(num_samples)]
    return np.clip(idx, 0, n_frames - 1)


def read_frames(path, indices, size):
    """Decode a clip once and keep only the requested frames, resized to (size, size), RGB."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    wanted = {}
    for k, i in enumerate(indices):
        wanted.setdefault(int(i), []).append(k)
    out = [None] * len(indices)
    i, last = 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            small = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
            small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            for k in wanted[i]:
                out[k] = small
        last = frame
        i += 1
        if i > max(wanted):
            break
    cap.release()
    if last is None:
        raise IOError(f"no frames decoded from {path}")
    # If the real clip is shorter than the name says, repeat the last decoded frame.
    filler = next((f for f in reversed(out) if f is not None), None)
    if filler is None:
        filler = cv2.cvtColor(cv2.resize(last, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    out = [f if f is not None else filler for f in out]
    return np.stack(out)  # (T, size, size, 3) uint8


class VideoClipDataset(Dataset):
    def __init__(self, csv_file, root, num_frames=16, resize=128, crop=112, train=False, limit=None, seed=0):
        df = pd.read_csv(csv_file)
        if limit:
            df = df.groupby("label", group_keys=False).head(limit).reset_index(drop=True)
        self.df = df
        self.root = root
        self.num_frames = num_frames
        self.resize = resize
        self.crop = crop
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.mean = torch.tensor(KINETICS_MEAN).view(3, 1, 1, 1)
        self.std = torch.tensor(KINETICS_STD).view(3, 1, 1, 1)

    def __len__(self):
        return len(self.df)

    @property
    def labels(self):
        return self.df["label"].values

    def __getitem__(self, i):
        row = self.df.iloc[i]
        n = int(row["frames"]) if "frames" in row and row["frames"] > 0 else 32
        idx = sample_indices(n, self.num_frames, self.train, self.rng)
        frames = read_frames(os.path.join(self.root, row["path"]), idx, self.resize)
        x = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0  # (3, T, H, W)
        if self.train:
            top = int(self.rng.integers(0, self.resize - self.crop + 1))
            left = int(self.rng.integers(0, self.resize - self.crop + 1))
            x = x[:, :, top:top + self.crop, left:left + self.crop]
            if self.rng.random() < 0.5:
                x = x.flip(-1)
        else:
            o = (self.resize - self.crop) // 2
            x = x[:, :, o:o + self.crop, o:o + self.crop]
        x = (x - self.mean) / self.std
        return x, int(row["label"])
