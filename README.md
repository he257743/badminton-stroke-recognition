# Badminton Stroke Recognition with RGB and Pose Two-Stream Networks

CS460 Computer Vision final project, Macau University of Science and Technology.
Team: He Hongyi, Wang Shuchang, Si Zhiqiang.

Given a short video clip of one badminton stroke, the model predicts which of 18 stroke types
it is (short serve, clear, smash, drop shot, ...). On the public **VideoBadminton** dataset we
compare

* a single-frame baseline (ResNet-18 on every frame, scores averaged over time),
* an RGB stream: R(2+1)D-18 on the full frame or on a crop around the two players,
* a pose stream: a bidirectional LSTM on the skeletons of both players (Keypoint R-CNN),
* late fusion of the RGB and pose streams,

and use Grad-CAM to see where the RGB networks look.

## Results

Test set (1,170 clips), mean ± std over three seeds (single-frame baseline: one run); the test set was evaluated once, after all
choices had been made on the validation set.

| Model | Top-1 | Mean class acc. | Macro F1 |
|---|---|---|---|
| ResNet-18, single frame (1 run) | 78.9 | 71.1 | 71.4 |
| R(2+1)D-18, full frame | 86.0 ± 1.4 | 80.0 ± 0.7 | 80.2 ± 1.3 |
| R(2+1)D-18, player crop | 85.8 ± 0.8 | 78.3 ± 0.4 | 79.4 ± 0.8 |
| Pose BiLSTM | 70.7 ± 0.7 | 60.2 ± 0.9 | 60.1 ± 1.3 |
| Late fusion: player crop + pose | 86.0 ± 0.8 | 78.3 ± 0.4 | 79.5 ± 0.9 |
| Late fusion: full frame + pose | 86.4 ± 1.7 | 80.4 ± 1.0 | 80.9 ± 1.9 |

* The video model on the full frame gives the largest gain: R(2+1)D-18 is 8.9 points better than the
  single-frame ResNet-18 in mean per-class accuracy (the two also differ in architecture and pre-training).
* Cropping around the players does not improve on the full frame. Adding the pose stream gives +0.4
  points, which is within the seed-to-seed variation.
* Grad-CAM: the player boxes (enlarged to include the racket) cover 8 % of the full frame and
  receive 17 % of the full-frame model's Grad-CAM mass. The model favours the players, but most of
  the mass lies elsewhere.
* Occlusion test (validation set, mean per-class accuracy): masking the players costs 32.5 points; removing
  only the motion outside the players costs 23.2 points, mainly on strokes that send the shuttle deep
  (Clear 96 % → 4 %, Long Serve 99 % → 22 %). The model needs both, which the crop and the skeletons
  partly remove.

![Grad-CAM of the full-frame model](results/gradcam/overview.jpg)

More tables: [validation](results/main_val.md), [test](results/main_test.md),
[per-class recall](results/per_class_test.md), [additional experiments](results/ablation_val.md),
[Grad-CAM statistics](results/gradcam/summary.json), [occlusion test](results/occlusion_val.md).

## 1. Requirements

* Python 3.10 or newer and an NVIDIA GPU (we trained on an RTX 5090 with 32 GB; the player
  detection was run on an NVIDIA L4).
* PyTorch with CUDA, then the other packages:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8, needed for RTX 50-series
pip install -r requirements.txt
```

On Windows, keep the project in a path with ASCII characters only (for example `D:\badminton`);
OpenCV cannot open videos under other paths.

## 2. Data preparation

1. Download `VideoBadminton_Dataset.zip` (1.3 GB) from the authors
   (<https://github.com/qilimk/VideoBadminton>, Google Drive id `1KW5Q8Hd8-J75FdnehMjHw1WvdXDv1UxB`)
   and unzip it into `data/`:

   ```bash
   gdown 1KW5Q8Hd8-J75FdnehMjHw1WvdXDv1UxB -O VideoBadminton_Dataset.zip
   unzip -q VideoBadminton_Dataset.zip -d data/ -x "__MACOSX/*"
   ```

2. The split is in `data/splits/` (70 / 15 / 15 per class, seed 42): 5,458 train, 1,169 val and
   1,170 test clips. 25 of the 7,822 clips have fewer than 8 frames and are not used. To rebuild
   the split: `python scripts/prepare_data.py --data VideoBadminton_Dataset.zip --out data`.

3. Players of every clip (needed by the player crop and the pose stream). Either download
   `players.npz` from the [release page](../../releases) into `data/pose/`, or compute it
   (about 2 h on one GPU):

   ```bash
   python scripts/extract_pose.py --root data --out data/pose_raw        # Keypoint R-CNN, 16 frames per clip
   python scripts/select_players.py --raw data/pose_raw --out data/pose/players.npz
   python scripts/show_players.py --root data --out runs/check_players.png   # optional check
   ```

4. Small-video caches for fast loading (a few minutes each):

   ```bash
   python scripts/build_cache.py --root data --mode full   --out data/cache_full   --size 128 --procs 8
   python scripts/build_cache.py --root data --mode player --out data/cache_player --size 128 --procs 8
   ```

## 3. Pretrained models

The trained weights are on the [release page](../../releases): `weights.zip` contains every model
of the results table (three seeds each) as `runs/main/<model>_s<seed>/best.pt`, together with
the fusion weights `alpha.json` chosen on the validation set. Unzip it in the project folder:

```bash
unzip weights.zip            # creates runs/main/...
```

| Folder in `runs/main/` | Model | Input |
|---|---|---|
| `frame_resnet` | ResNet-18 (ImageNet), single frame | `data/cache_full` |
| `rgb_full_s{42,1,2}` | R(2+1)D-18 (Kinetics-400), full frame | `data/cache_full` |
| `rgb_crop_s{42,1,2}` | R(2+1)D-18 (Kinetics-400), player crop | `data/cache_player` |
| `pose_lstm_s{42,1,2}` | 2-layer BiLSTM on both players' skeletons | `data/pose/players.npz` |
| `fusion_s*`, `fusion_full_s*` | late fusion (`alpha.json`) | scores of the models above |

## 4. Testing

With the data prepared (section 2) and the weights unzipped (section 3), evaluate every model
on the test set and write the results table to `runs/main/summary_test.md`:

```bash
python scripts/run_experiments.py --only test
```

Or one model at a time:

```bash
python evaluate.py --ckpt runs/main/rgb_full_s42/best.pt --split test --root data/cache_full
python evaluate.py --ckpt runs/main/rgb_crop_s42/best.pt --split test --root data/cache_player
python train_pose.py --eval runs/main/pose_lstm_s42/best.pt --split test
python fuse.py --rgb runs/main/rgb_full_s42 --pose runs/main/pose_lstm_s42 --out runs/main/fusion_full_s42 --split test
```

Each command writes top-1 / top-5 accuracy, mean per-class accuracy and macro F1
(`metrics_test.json`), per-class recall, precision and F1, the confusion matrix and the class
scores next to the checkpoint.

The six test clips of the demonstration video are listed in `data/demo_clips.csv`:

```bash
python evaluate.py --ckpt runs/main/rgb_full_s1/best.pt --split test --csv data/demo_clips.csv --root data/cache_full --out runs/demo
```

The additional checks of the report (overlap and duplicates between the splits, bootstrap intervals, calibrated
fusion, complementarity of the streams) use the validation scores and the test predictions of the
full-frame models:

```bash
for s in 42 1 2; do
  python evaluate.py --ckpt runs/main/rgb_full_s$s/best.pt --split val --root data/cache_full
  python evaluate.py --ckpt runs/main/rgb_crop_s$s/best.pt --split val --root data/cache_player
  python train_pose.py --eval runs/main/pose_lstm_s$s/best.pt --split val
done
python evaluate.py --ckpt runs/main/frame_resnet/best.pt --split val --root data/cache_full
python scripts/check_results.py --runs runs/main
```

The occlusion test evaluates the three full-frame models on the validation set with parts of the input
removed (a few minutes on one GPU):

```bash
python scripts/occlusion_eval.py
```

## 5. Training

All experiments of the report run as one resumable queue (skips steps whose results exist):

```bash
python scripts/run_experiments.py --list            # plan and status
python scripts/run_experiments.py --only main       # main table: 3 seeds per model, validation set
python scripts/run_experiments.py --only ablation   # without class weights
python scripts/run_experiments.py --only bigger     # 32 frames x 160 px player crop
python scripts/run_experiments.py --only gradcam    # Grad-CAM analysis (validation set)
```

Single models, for example:

```bash
python train.py --root data/cache_full --model rgb_r2plus1d --out runs/rgb_full
python train_pose.py --out runs/pose_lstm
```

Settings: 16 frames per clip (segment-based sampling), resize to 128 and crop 112 (random crop and
horizontal flip for training), AdamW (lr 2e-4, cosine schedule), 15 epochs, batch size 16,
class-weighted cross-entropy (weights ∝ 1/√n_c). The pose BiLSTM is trained for 60 epochs with
OneCycle (lr 1e-3). The best epoch is chosen on the validation set by mean per-class accuracy.
On an RTX 5090 one RGB model trains in about 22 minutes and the whole main table in about 2.5 hours.

## 6. Repository layout

```
data/classes.txt, metadata.csv  class names; clip list with session, rally, frames
data/splits/                    the fixed train / val / test split
src/dataset.py                  clip sampling, augmentation, normalisation
src/models.py                   R(2+1)D-18, R3D-18, single-frame ResNet-18
src/pose.py                     skeleton features and the pose BiLSTM
src/metrics.py                  accuracy, mean class accuracy, macro F1, confusion matrix
train.py, evaluate.py           RGB stream training and evaluation
train_pose.py                   pose stream training and evaluation
fuse.py                         late fusion (alpha chosen on validation)
scripts/prepare_data.py         clip list and split
scripts/extract_pose.py         Keypoint R-CNN detections
scripts/select_players.py       near and far player of every clip
scripts/show_players.py         figure to check players, skeletons and crop windows
scripts/build_cache.py          small-video cache (full frame or player crop)
scripts/run_experiments.py      all experiments as one resumable queue
scripts/summarize_runs.py       mean ± std table over seeds
scripts/check_results.py        overlap, duplicates, bootstrap, calibration, complementarity
scripts/occlusion_eval.py       occlusion test of the full-frame model
scripts/gradcam.py              Grad-CAM figures, videos and statistics
results/                        result tables and Grad-CAM figures of the report
```

## Reference

Q. Li et al., "VideoBadminton: A Video Dataset for Badminton Action Recognition," arXiv:2403.12385, 2024.
