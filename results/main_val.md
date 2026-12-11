# Main results on the validation set (1,169 clips)

16 frames, 112x112, 15 epochs, batch size 16, AdamW, sqrt-inverse class weights; seeds 42, 1 and 2 (mean ± sample std). Best epoch chosen on validation mean class accuracy. Fusion: p = alpha * p_rgb + (1 - alpha) * p_pose, alpha chosen on validation and reused on test.

| Model | Seeds | Top-1 | Mean class acc. | Macro F1 |
|---|---|---|---|---|
| ResNet-18, single frame (full frame) | 1 | 78.7 | 72.7 | 72.1 |
| R(2+1)D-18, full frame | 3 | 85.8 ± 0.6 | 81.1 ± 1.0 | 79.8 ± 0.3 |
| R(2+1)D-18, player crop | 3 | 85.8 ± 0.6 | 79.7 ± 1.1 | 79.8 ± 0.9 |
| Pose BiLSTM | 3 | 70.6 ± 0.7 | 62.7 ± 0.9 | 61.4 ± 1.1 |
| Late fusion: player crop + pose | 3 | 86.1 ± 0.4 | 79.9 ± 0.8 | 80.2 ± 0.6 |
| Late fusion: full frame + pose | 3 | 86.1 ± 0.6 | 81.3 ± 1.0 | 80.2 ± 0.0 |

Per run:

| Run | Top-1 | Mean class acc. | Macro F1 | Fusion alpha |
|---|---|---|---|---|
| frame_resnet | 78.7 | 72.7 | 72.1 |  |
| rgb_full_s1 | 85.1 | 81.3 | 79.5 |  |
| rgb_full_s2 | 86.2 | 80.0 | 79.8 |  |
| rgb_full_s42 | 86.1 | 82.0 | 80.2 |  |
| rgb_crop_s1 | 86.4 | 79.7 | 80.4 |  |
| rgb_crop_s2 | 85.9 | 80.8 | 80.3 |  |
| rgb_crop_s42 | 85.1 | 78.7 | 78.8 |  |
| pose_lstm_s1 | 70.1 | 62.0 | 60.7 |  |
| pose_lstm_s2 | 71.3 | 63.7 | 62.6 |  |
| pose_lstm_s42 | 70.2 | 62.4 | 60.9 |  |
| fusion_s1 | 86.6 | 79.7 | 80.7 | 0.65 |
| fusion_s2 | 85.9 | 80.8 | 80.3 | 1.0 |
| fusion_s42 | 85.8 | 79.2 | 79.5 | 0.7 |
| fusion_full_s1 | 85.5 | 81.9 | 80.2 | 0.75 |
| fusion_full_s2 | 86.7 | 80.2 | 80.2 | 0.6 |
| fusion_full_s42 | 86.1 | 82.0 | 80.2 | 1.0 |
