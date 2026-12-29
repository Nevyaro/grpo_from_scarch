# Phase 2 ablations (validation, 500 questions)

| Run | Step 0 | 50 | 100 | 150 | Best | Best vs reference best | Step 150 vs reference step 150 |
|---|---|---|---|---|---|---|---|
| reference (seed 0) | 75.0 | 83.2 | 82.0 | 79.8 | 83.2 | - | - |
| e1_updates2 | 75.0 | 78.0 | 82.2 | 80.0 | 82.2 | -1.0 [-4.4, +2.4] | +0.2 [-3.4, +3.8] |
| e2_updates4 | 75.0 | 80.0 | 79.0 | 79.8 | 80.0 | -3.2 [-6.8, +0.4] | +0.0 [-3.8, +3.8] |
| e3_nostd | 75.0 | 79.8 | 82.0 | 82.6 | 82.6 | -0.6 [-3.6, +2.4] | +2.8 [-0.2, +5.8] |
| e4_group16 | 75.0 | 78.4 | 81.4 | 82.2 | 82.2 | -1.0 [-4.2, +2.0] | +2.4 [-0.8, +5.6] |
| e4_group4 | 75.0 | 79.8 | 78.6 | 80.6 | 80.6 | -2.6 [-5.6, +0.4] | +0.8 [-2.4, +4.0] |
| e5_instruct | 73.6 | 81.8 | 80.2 | 80.2 | 81.8 | -1.4 [-5.0, +2.2] | +0.4 [-2.8, +3.6] |
| e6_pertoken | 75.0 | 81.6 | 83.2 | 82.6 | 83.2 | +0.0 [-2.8, +2.8] | +2.8 [-0.4, +6.0] |
| e7_cliphigh | 75.0 | 83.6 | 77.6 | 82.0 | 83.6 | +0.4 [-2.8, +3.6] | +2.2 [-1.4, +5.8] |
| e8_dropuniform | 75.0 | 80.2 | 85.4 | 85.2 | 85.4 | +2.2 [-0.8, +5.2] | +5.4 [+2.2, +8.8] |
| e9_kl0 | 75.0 | 85.6 | 82.4 | 80.4 | 85.6 | +2.4 [-1.0, +5.8] | +0.6 [-3.0, +4.2] |
| main_lr5e5_seed1 | 75.0 | 81.2 | 82.0 | 80.6 | 82.0 | -1.2 [-4.4, +2.0] | +0.8 [-2.6, +4.2] |

- e5_instruct gain over its own step 0 (best step): +8.2 [+4.6, +11.8]
- e8_dropuniform generated 1280 questions (without refill: 600)
- Intervals are paired bootstrap, 95%. Differences are in percentage points.
- 'Best' is picked on the same validation set, so it is optimistic.
- One seed per setting and 150 steps: a late gain could be missed.
