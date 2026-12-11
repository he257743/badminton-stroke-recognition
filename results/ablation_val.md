# Additional experiments (validation set, 1,169 clips)

Single runs (seed 42); the main results show that different seeds of the same setting differ by about 1-2 points.

| Setting | Top-1 | Mean class acc. | Macro F1 |
|---|---|---|---|
| Player crop, sqrt-inverse class weights (seed 42) | 85.1 | 78.7 | 78.8 |
| Pose BiLSTM, sqrt-inverse class weights (seed 42) | 70.2 | 62.4 | 60.9 |
| Player crop, no class weights (seed 42) | 86.5 | 81.0 | 81.1 |
| Pose BiLSTM, no class weights (seed 42) | 72.3 | 61.3 | 60.9 |
| Late fusion of the two above (alpha 1.0) | 86.5 | 81.0 | 81.1 |
| Player crop, 32 frames x 160 px, batch size 8 (seed 42) | 85.9 | 80.4 | 79.2 |
