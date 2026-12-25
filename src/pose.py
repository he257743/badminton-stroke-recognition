"""Pose stream: skeleton features and an LSTM classifier.

Input per frame (T = 16 frames):
  for both players (near player first, then far player; or hitter first with order="hitter"):
    17 joints x (x, y, score), with x, y relative to the player's hip centre and divided by
    the torso length (so the features do not depend on where the player stands or how far
    he is from the camera),
  plus the player's position in the image: box centre x / W, feet y / H, box height / H.
=> 2 x (17 x 3 + 3) = 108 numbers per frame.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset

FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
FEAT_DIM = 2 * (17 * 3 + 3)


def player_features(kps, box, hw):
    """kps (T,17,3), box (T,4), hw (H,W) -> (T, 54)."""
    H, W = float(hw[0]), float(hw[1])
    # Normalise the skeleton: origin at the hip centre, unit = median torso length of the clip.
    hip = kps[:, [11, 12], :2].mean(1)                     # T,2
    sho = kps[:, [5, 6], :2].mean(1)
    torso = np.median(np.linalg.norm(sho - hip, axis=1))
    if not np.isfinite(torso) or torso < 1:
        torso = max(np.median(box[:, 3] - box[:, 1]) / 3, 1.0)
    xy = (kps[..., :2] - hip[:, None]) / torso             # T,17,2
    conf = kps[..., 2:3]
    conf = 1 / (1 + np.exp(-conf))                          # keypoint logits -> 0..1
    # Keep where the player stands and how large he appears (3 values).
    pos = np.stack([(box[:, 0] + box[:, 2]) / 2 / W, box[:, 3] / H, (box[:, 3] - box[:, 1]) / H], 1)
    return np.concatenate([np.concatenate([xy, conf], -1).reshape(len(kps), -1), pos], 1).astype(np.float32)


def clip_features(z, n, order="nearfar"):
    """Features of clip n from players.npz -> (T, 108)."""
    if order == "hitter" and int(z["hitter"][n]) == 1:
        names = ("far", "near")
    else:
        names = ("near", "far")
    f = [player_features(z[k + "_kps"][n], z[k + "_box"][n], z["hw"][n]) for k in names]
    return np.concatenate(f, 1)


def flip_features(x):
    """Horizontal flip of a (T, 108) feature array."""
    x = x.copy()
    for p in range(2):
        o = p * 54
        j = x[:, o:o + 51].reshape(len(x), 17, 3)
        # Mirror x and swap the left and right joints.
        j[..., 0] *= -1
        for a, b in FLIP_PAIRS:
            j[:, [a, b]] = j[:, [b, a]]
        x[:, o:o + 51] = j.reshape(len(x), -1)
        x[:, o + 51] = 1 - x[:, o + 51]
    return x


class PoseDataset(Dataset):
    def __init__(self, csv_file, players_npz, train=False, cache=None, order="nearfar"):
        self.df = pd.read_csv(csv_file)
        z = cache if cache is not None else dict(np.load(players_npz))
        index = {str(p): i for i, p in enumerate(z["paths"])}
        rows = [index[p] for p in self.df["path"]]
        self.x = np.stack([clip_features(z, n, order) for n in rows])
        self.x = np.nan_to_num(self.x, nan=0.0, posinf=0.0, neginf=0.0)
        self.y = self.df["label"].values.astype(np.int64)
        self.train = train

    @property
    def labels(self):
        return self.y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i]
        if self.train:
            # Augmentation: mirror, random scale, small Gaussian noise.
            if np.random.rand() < 0.5:
                x = flip_features(x)
            x = x * np.float32(np.random.uniform(0.9, 1.1)) + np.random.normal(0, 0.02, x.shape).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), int(self.y[i])


class PoseLSTM(nn.Module):
    def __init__(self, num_classes=18, in_dim=FEAT_DIM, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        # Per-frame projection -> two-layer bidirectional LSTM -> classifier.
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(hidden, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, num_classes))

    def forward(self, x):  # x: B,T,D
        # Pool the LSTM outputs over time: mean and maximum, 2 x 256 = 512 values.
        h, _ = self.lstm(self.inp(x))
        return self.head(torch.cat([h.mean(1), h.max(1).values], 1))
