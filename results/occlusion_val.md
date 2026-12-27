# Test-time occlusion of the full-frame model, validation set (1169 clips, 3 seeds)

Deep strokes: Lift, Defensive Clear, Clear, Long Serve (the shuttle is sent high or far to the back of the court).

| Input | Top-1 | Mean per-class | Drop | 95% interval | Deep strokes (4) | Other strokes (14) |
|---|---|---|---|---|---|---|
| orig | 85.8 ± 0.6 | 81.1 ± 1.0 |  |  | 86.1 | 79.7 |
| mask_players | 49.0 ± 5.3 | 48.6 ± 4.0 | 32.5 | [29.8, 35.3] | 55.4 | 46.6 |
| blur_players | 51.0 ± 3.0 | 50.0 ± 2.5 | 31.1 | [28.2, 33.9] | 55.6 | 48.4 |
| mask_random | 82.8 ± 1.5 | 76.3 ± 0.9 | 4.8 | [3.3, 6.4] | 86.3 | 73.4 |
| keep_players | 33.7 ± 14.4 | 36.2 ± 8.6 | 44.9 | [42.0, 47.9] | 20.5 | 40.7 |
| static_context | 51.0 ± 1.7 | 57.9 ± 2.8 | 23.2 | [21.0, 25.4] | 12.4 | 70.9 |
| shuffle_time | 45.5 ± 11.3 | 44.3 ± 10.3 | 36.8 | [34.1, 39.4] | 75.6 | 35.4 |

Recall per class (%, mean over the seeds)

| Class | Clips | orig | mask_players | blur_players | mask_random | keep_players | static_context | shuffle_time |
|---|---|---|---|---|---|---|---|---|
| Short Serve | 132 | 96 | 7 | 7 | 96 | 55 | 95 | 18 |
| Cross Court Flight | 25 | 75 | 28 | 32 | 68 | 32 | 56 | 25 |
| Lift | 113 | 79 | 48 | 40 | 81 | 32 | 8 | 65 |
| Tap Smash | 16 | 67 | 94 | 81 | 69 | 52 | 65 | 62 |
| Block | 47 | 72 | 2 | 9 | 66 | 32 | 59 | 16 |
| Drop Shot | 122 | 90 | 70 | 69 | 90 | 70 | 75 | 47 |
| Push Shot | 60 | 58 | 29 | 29 | 47 | 21 | 34 | 6 |
| Transitional Slice | 18 | 52 | 24 | 11 | 50 | 48 | 50 | 13 |
| Cut | 88 | 85 | 40 | 38 | 83 | 40 | 51 | 3 |
| Rush Shot | 16 | 100 | 62 | 88 | 94 | 40 | 100 | 94 |
| Defensive Clear | 16 | 71 | 17 | 15 | 69 | 25 | 15 | 71 |
| Defensive Drive | 17 | 94 | 75 | 80 | 71 | 31 | 92 | 25 |
| Clear | 142 | 96 | 93 | 85 | 96 | 15 | 4 | 74 |
| Long Serve | 148 | 99 | 64 | 83 | 100 | 10 | 22 | 93 |
| Smash | 122 | 81 | 30 | 42 | 72 | 20 | 83 | 28 |
| Flat Shot | 49 | 80 | 64 | 56 | 63 | 37 | 83 | 27 |
| Rear Court Flat Drive | 18 | 81 | 46 | 56 | 81 | 44 | 65 | 65 |
| Short Flat Shot | 20 | 85 | 82 | 78 | 78 | 48 | 85 | 65 |
