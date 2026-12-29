# Phase 3 (validation, 500 questions, 300 steps)

| Run | 50 | 100 | 150 | 200 | 250 | 300 | Best | Best vs reference best | Step 300 vs reference step 300 |
|---|---|---|---|---|---|---|---|---|---|
| reference (seed 0) | 83.2 | 82.0 | 79.8 | 81.6 | 84.2 | 81.4 | 84.2 | - | - |
| e8_dropuniform | 80.2 | 85.4 | 85.2 | 82.0 | 83.8 | 84.6 | 85.4 | +1.2 [-1.6, +4.0] | +3.2 [+0.0, +6.4] |
| e8_dropuniform_seed1 | 84.0 | 83.2 | 83.2 | 84.0 | 82.6 | 84.6 | 84.6 | +0.4 [-2.8, +3.6] | +3.2 [+0.0, +6.6] |
| e8_dropuniform_seed2 | 83.6 | 86.6 | 87.0 | 87.2 | 87.0 | 85.6 | 87.2 | +3.0 [+0.4, +5.8] | +4.2 [+0.8, +7.6] |
| e9_kl0 | 85.6 | 82.4 | 80.4 | 83.6 | 86.6 | 85.6 | 86.6 | +2.4 [-1.0, +6.0] | +4.2 [+0.6, +7.6] |

- E8, three seeds, best checkpoint: mean 85.7, standard deviation 1.3, range 84.6 to 87.2
- E8, three seeds, step 300: mean 84.9, standard deviation 0.6, range 84.6 to 85.6
- Intervals are paired bootstrap, 95%, in percentage points.
- The reference has one seed at 300 steps, so its own seed-to-seed spread is not measured here.
- 'Best' is picked on the validation set, so it is optimistic.
