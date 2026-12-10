# Baseline results (validation set, 1,169 clips)

Best epoch chosen on val mean class accuracy. Test set not used yet.

| Model | Params | Top-1 | Top-5 | Mean class acc | Macro F1 | Best epoch |
|---|---|---|---|---|---|---|
| Single-frame ResNet-18 (ImageNet), 16 frames averaged | 11.2M | 78.4 | 96.7 | 72.8 | 72.1 | 15 |
| R(2+1)D-18 (Kinetics-400) | 31.3M | 87.7 | 98.5 | 81.7 | 81.7 | 14 |

Setup: 16 frames, 112x112 full-frame crop, AdamW lr 2e-4, cosine, 15 epochs, bs 16, sqrt-inverse class weights, Colab T4.
Time per epoch: R(2+1)D ~300 s, ResNet-18 ~76 s.

## Per-class recall

| Class | n | ResNet-18 | R(2+1)D | Gain |
|---|---|---|---|---|
| Short Serve | 132 | 0.962 | 0.962 | +0.000 |
| Cross Court Flight | 25 | 0.360 | 0.760 | +0.400 |
| Lift | 113 | 0.681 | 0.858 | +0.177 |
| Tap Smash | 16 | 0.625 | 0.562 | -0.063 |
| Block | 47 | 0.596 | 0.745 | +0.149 |
| Drop Shot | 122 | 0.828 | 0.926 | +0.098 |
| Push Shot | 60 | 0.467 | 0.600 | +0.133 |
| Transitional Slice | 18 | 0.611 | 0.556 | -0.055 |
| Cut | 88 | 0.761 | 0.852 | +0.091 |
| Rush Shot | 16 | 0.938 | 1.000 | +0.062 |
| Defensive Clear | 16 | 0.312 | 0.688 | +0.376 |
| Defensive Drive | 17 | 0.941 | 0.941 | +0.000 |
| Clear | 142 | 0.873 | 0.951 | +0.078 |
| Long Serve | 148 | 0.953 | 1.000 | +0.047 |
| Smash | 122 | 0.713 | 0.893 | +0.180 |
| Flat Shot | 49 | 0.796 | 0.776 | -0.020 |
| Rear Court Flat Drive | 18 | 0.833 | 0.833 | +0.000 |
| Short Flat Shot | 20 | 0.850 | 0.800 | -0.050 |
