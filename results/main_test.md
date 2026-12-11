# Main results on the test set (1,170 clips)

16 frames, 112x112, 15 epochs, batch size 16, AdamW, sqrt-inverse class weights; seeds 42, 1 and 2 (mean ± sample std). Best epoch chosen on validation mean class accuracy. Fusion: p = alpha * p_rgb + (1 - alpha) * p_pose, alpha chosen on validation and reused on test. The test set was evaluated once, after all choices were made.

| Model | Seeds | Top-1 | Mean class acc. | Macro F1 |
|---|---|---|---|---|
| ResNet-18, single frame (full frame) | 1 | 78.9 | 71.1 | 71.4 |
| R(2+1)D-18, full frame | 3 | 86.0 ± 1.4 | 80.0 ± 0.7 | 80.2 ± 1.3 |
| R(2+1)D-18, player crop | 3 | 85.8 ± 0.8 | 78.3 ± 0.4 | 79.4 ± 0.8 |
| Pose BiLSTM | 3 | 70.7 ± 0.7 | 60.2 ± 0.9 | 60.1 ± 1.3 |
| Late fusion: player crop + pose | 3 | 86.0 ± 0.8 | 78.3 ± 0.4 | 79.5 ± 0.9 |
| Late fusion: full frame + pose | 3 | 86.4 ± 1.7 | 80.4 ± 1.0 | 80.9 ± 1.9 |

Per run:

| Run | Top-1 | Mean class acc. | Macro F1 | Fusion alpha |
|---|---|---|---|---|
| frame_resnet | 78.9 | 71.1 | 71.4 |  |
| rgb_full_s1 | 86.5 | 80.8 | 80.6 |  |
| rgb_full_s2 | 87.2 | 79.7 | 81.3 |  |
| rgb_full_s42 | 84.4 | 79.4 | 78.8 |  |
| rgb_crop_s1 | 86.7 | 78.3 | 80.3 |  |
| rgb_crop_s2 | 85.5 | 77.8 | 78.6 |  |
| rgb_crop_s42 | 85.2 | 78.6 | 79.4 |  |
| pose_lstm_s1 | 70.0 | 59.2 | 58.5 |  |
| pose_lstm_s2 | 70.7 | 60.8 | 61.0 |  |
| pose_lstm_s42 | 71.5 | 60.6 | 60.7 |  |
| fusion_s1 | 87.0 | 78.5 | 80.5 | 0.65 |
| fusion_s2 | 85.5 | 77.8 | 78.6 | 1.0 |
| fusion_s42 | 85.6 | 78.7 | 79.5 | 0.7 |
| fusion_full_s1 | 87.0 | 81.4 | 81.6 | 0.75 |
| fusion_full_s2 | 87.8 | 80.4 | 82.4 | 0.6 |
| fusion_full_s42 | 84.4 | 79.4 | 78.8 | 1.0 |
