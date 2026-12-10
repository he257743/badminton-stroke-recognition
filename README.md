# Badminton Stroke Recognition with RGB and Pose Two-Stream Networks

CS460 Computer Vision final project. Given a short video clip of one badminton stroke, the
model predicts which of 18 stroke types it is (short serve, long serve, smash, drop shot, ...).
We compare a single-frame baseline, a 3D-CNN RGB stream, a skeleton (pose) stream and their
fusion on the public **VideoBadminton** dataset.

> Status: data preparation and the RGB baselines are done (validation: R(2+1)D-18 87.7% top-1,
> 81.7% mean per-class accuracy). Player-centric cropping, the pose stream and fusion are in
> progress (stage 2 below). Results and trained weights will be added below.

## 1. Requirements

* Python 3.10+, a CUDA GPU for training (we use the free Google Colab T4).
* Install the packages:

```bash
pip install -r requirements.txt
```

## 2. Data preparation

1. Download `VideoBadminton_Dataset.zip` (1.3 GB) from the authors' page
   <https://github.com/qilimk/VideoBadminton> (Google Drive id `1KW5Q8Hd8-J75FdnehMjHw1WvdXDv1UxB`):

   ```bash
   gdown 1KW5Q8Hd8-J75FdnehMjHw1WvdXDv1UxB -O VideoBadminton_Dataset.zip
   unzip -q VideoBadminton_Dataset.zip -d data/ -x "__MACOSX/*"
   ```

2. The train / val / test split is already in `data/splits/` (fixed seed, so everybody uses the
   same split). To rebuild it from the zip:

   ```bash
   python scripts/prepare_data.py --data VideoBadminton_Dataset.zip --out data
   ```

   It keeps 7,797 of the 7,822 clips (25 clips with fewer than 8 frames are dropped and listed in
   `data/dropped_clips.csv`) and splits them 70 / 15 / 15 per class:
   5,458 train, 1,169 val, 1,170 test. The classes are imbalanced (990 Long Serve vs. 108
   Defensive Clear clips); see `data/class_counts.png`.

   Notes on the released data: clips are 1280×720 at 30 fps, 8–104 frames (median 31).
   25 clips in `07_Transitional Slice` end with `_16` in their file name; we keep the folder
   label, as the folder is the official annotation.

3. Build the small-video cache once (about 10× faster loading during training):

   ```bash
   python scripts/build_cache.py --root data --out data/cache_full --size 128 --procs 4
   ```

## 3. Training

```bash
# RGB stream: R(2+1)D-18 pretrained on Kinetics-400
python train.py --root data/cache_full --model rgb_r2plus1d --epochs 15 --out runs/rgb_r2plus1d
# single-frame baseline: ResNet-18 (ImageNet) on each frame, scores averaged over time
python train.py --root data/cache_full --model frame_resnet --epochs 15 --out runs/frame_resnet
```

* 16 frames per clip (segment-based sampling), 112×112 crops, AdamW, cosine learning rate.
* Class-weighted cross-entropy (`--class-weight sqrt_inv`, weights ∝ 1/√n_c) against the imbalance.
* The best epoch is chosen on the **validation** set by mean per-class accuracy.

## 4. Stage 2: player crop, pose stream and fusion

Notebook: `notebooks/colab_stage2_pose_crop_fusion.ipynb`.

```bash
# 1. people + 17 keypoints in the 16 test-time frames of every clip (Keypoint R-CNN, resumable)
python scripts/extract_pose.py --root /content/raw --out data/pose_raw
# 2. near / far player and the hitting player of every clip
python scripts/select_players.py --raw data/pose_raw --out data/pose/players.npz
python scripts/show_players.py --root /content/raw --n 6 --out runs/check_players.png
# 3. RGB stream on a fixed square window around the hitting player
python scripts/build_cache.py --root /content/raw --mode player --players data/pose/players.npz --out /content/cache_player
python train.py --root /content/cache_player --model rgb_r2plus1d --out runs/rgb_crop
# 4. pose stream (2-layer bidirectional LSTM on both players' normalised skeletons)
python train_pose.py --out runs/pose_lstm
# 5. late fusion, alpha chosen on the validation set
python evaluate.py --ckpt runs/rgb_crop/best.pt --split val --root /content/cache_player
python train_pose.py --eval runs/pose_lstm/best.pt --split val
python fuse.py --rgb runs/rgb_crop --pose runs/pose_lstm --out runs/fusion --split val
```

Running the remaining experiments on a local Windows GPU (ablation without class weights,
32 frames x 160 px, extra seeds): see `docs/windows_5090.md` and `scripts/run_experiments.py`.

## 5. Pretrained models

Trained checkpoints will be published on this repository's Releases page:

| Model | File | Val top-1 | Val mean class acc |
|---|---|---|---|
| R(2+1)D-18 RGB stream | `rgb_r2plus1d_best.pt` | to be added | to be added |
| Single-frame ResNet-18 | `frame_resnet_best.pt` | to be added | to be added |

## 6. Testing

```bash
python evaluate.py --ckpt runs/rgb_r2plus1d/best.pt --split val    # during development
python evaluate.py --ckpt runs/rgb_r2plus1d/best.pt --split test   # once, at the end
```

This writes top-1 / top-5 accuracy, mean per-class accuracy, macro F1, a per-class table, the
confusion matrix and all predictions next to the checkpoint.

Quick check without the full dataset, using the 54 sample clips in `data/sample_clips/`:

```bash
python evaluate.py --ckpt rgb_r2plus1d_best.pt --csv data/sample_clips/sample.csv --root data/sample_clips
```

## 7. Repository layout

```
scripts/prepare_data.py   clean clip list + train/val/test split + class statistics
scripts/build_cache.py    small-video cache (full frame or player crop) for fast training
scripts/extract_pose.py   Keypoint R-CNN detections for every clip
scripts/select_players.py near / far / hitting player from the detections
scripts/show_players.py   figure to check the players, skeletons and crop windows
scripts/run_experiments.py  resumable queue of the remaining experiments on a local GPU
src/dataset.py            clip sampling, augmentation, normalisation
src/models.py             R(2+1)D-18, R3D-18, single-frame ResNet-18
src/metrics.py            accuracy, mean class accuracy, macro F1, confusion matrix
src/pose.py               skeleton features and the pose LSTM
train.py / evaluate.py    RGB training (val-based model selection) and evaluation
train_pose.py             pose stream training and evaluation
fuse.py                   late fusion of the two streams
notebooks/                Colab notebook that runs the whole pipeline
data/splits/              the fixed split used in all experiments
```

## Reference

Q. Li et al., "VideoBadminton: A Video Dataset for Badminton Action Recognition", arXiv:2403.12385, 2024.
