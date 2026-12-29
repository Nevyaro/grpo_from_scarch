# Phase 3 final (validation, 500 questions)

| Run | 50 | 100 | 150 | 200 | 250 | 300 | Best | Mean of 6 |
|---|---|---|---|---|---|---|---|---|
| reference seed 0 | 83.2 | 82.0 | 79.8 | 81.6 | 84.2 | 81.4 | 84.2 | 82.0 |
| reference seed 1 | 81.2 | 82.0 | 80.6 | 78.2 | 80.6 | 80.8 | 82.0 | 80.6 |
| reference seed 2 | 80.8 | 81.6 | 81.0 | 84.6 | 81.0 | 84.4 | 84.6 | 82.2 |
| E8 seed 0 | 80.2 | 85.4 | 85.2 | 82.0 | 83.8 | 84.6 | 85.4 | 83.5 |
| E8 seed 1 | 84.0 | 83.2 | 83.2 | 84.0 | 82.6 | 84.6 | 84.6 | 83.6 |
| E8 seed 2 | 83.6 | 86.6 | 87.0 | 87.2 | 87.0 | 85.6 | 87.2 | 86.2 |
| TRL seed 0 | 84.0 | 85.2 | 85.0 | 80.0 | 80.4 | 82.2 | 85.2 | 82.8 |

## Three seeds against three seeds
- reference, best checkpoint: mean 83.6, standard deviation 1.4
- E8, best checkpoint: mean 85.7, standard deviation 1.3
- E8 minus reference, best checkpoint: +2.1 [+0.6, +3.7]
- reference, step 300: mean 82.2, standard deviation 1.9
- E8, step 300: mean 84.9, standard deviation 0.6
- E8 minus reference, step 300: +2.7 [+0.7, +4.7]

## TRL against our trainer (reference seed 0)
- best checkpoint, TRL minus ours: +1.0 [-2.0, +4.0]
- step 300, TRL minus ours: +0.8 [-2.2, +3.8]

Intervals are paired bootstrap over questions, 95%, in percentage points. They do not include seed-to-seed variation. 'Best' is picked on this same set, so it is optimistic.
