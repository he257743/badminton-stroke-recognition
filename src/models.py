"""Models for badminton stroke recognition.

rgb_r2plus1d : R(2+1)D-18 pretrained on Kinetics-400 (RGB stream of our two-stream model).
rgb_r3d      : R3D-18 pretrained on Kinetics-400 (an extra 3D-CNN reference).
frame_resnet : single-frame baseline. A ResNet-18 pretrained on ImageNet looks at every
               frame on its own and the frame scores are averaged over time
               (the "single-frame / late fusion" baseline of Lecture 16), so it has no
               access to motion between frames.
All models take x of shape (N, 3, T, H, W) and return class scores of shape (N, num_classes).
"""
import warnings

import torch
import torch.nn as nn
import torchvision


def _load(fn, weights, pretrained):
    if not pretrained:
        return fn(weights=None)
    try:
        return fn(weights=weights)
    except Exception as e:  # no internet: fall back to random init but say so loudly
        warnings.warn(f"could not load pretrained weights ({e}); using random initialisation")
        return fn(weights=None)


class FrameResNet(nn.Module):
    def __init__(self, num_classes, pretrained=True, dropout=0.5):
        super().__init__()
        net = _load(torchvision.models.resnet18, "IMAGENET1K_V1", pretrained)
        dim = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, x):
        n, c, t, h, w = x.shape
        frames = x.transpose(1, 2).reshape(n * t, c, h, w)
        # The video normalisation (Kinetics) is close to ImageNet's, so frames are used as they are.
        feats = self.backbone(frames).view(n, t, -1)
        return self.head(feats).mean(dim=1)  # average the per-frame class scores


def build_model(name, num_classes, pretrained=True, dropout=0.5):
    if name == "rgb_r2plus1d":
        net = _load(torchvision.models.video.r2plus1d_18, "KINETICS400_V1", pretrained)
    elif name == "rgb_r3d":
        net = _load(torchvision.models.video.r3d_18, "KINETICS400_V1", pretrained)
    elif name == "frame_resnet":
        return FrameResNet(num_classes, pretrained, dropout)
    else:
        raise ValueError(f"unknown model {name}")
    # Replace the Kinetics classifier by dropout and an 18-way linear layer.
    net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(net.fc.in_features, num_classes))
    return net


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    x = torch.randn(2, 3, 16, 112, 112)
    for n in ["rgb_r2plus1d", "rgb_r3d", "frame_resnet"]:
        m = build_model(n, 18, pretrained=False).eval()
        with torch.no_grad():
            print(f"{n:14s} out {tuple(m(x).shape)}  params {count_params(m) / 1e6:.1f}M")
