# SFT on the base model's own correct answers (added after the first test run; GRPO was already frozen)

| test set | comparison (A to B) | A | B | B minus A, 95% CI |
|---|---|---|---|---|
| GSM8K test | base to sftrs | 64.5 | 65.9 | +1.4 [-0.2, +3.0] |
| GSM8K test | sftrs to grpo | 65.9 | 73.2 | +7.4 [+5.1, +9.6] |
| MATH-500 | base to sftrs | 34.4 | 37.2 | +2.8 [+0.0, +5.6] |
| MATH-500 | sftrs to grpo | 37.2 | 40.4 | +3.2 [-0.2, +6.4] |
| IFEval | base to sftrs | 26.1 | 25.1 | -0.9 [-3.0, +1.1] |
| IFEval | sftrs to grpo | 25.1 | 24.4 | -0.7 [-2.6, +1.1] |
