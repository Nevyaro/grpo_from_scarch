# Final evaluation (greedy, paired bootstrap, 10,000 resamples)

| test set | comparison (A to B) | A | B | B minus A, 95% CI |
|---|---|---|---|---|
| GSM8K test | base to grpo | 64.5 | 73.2 | +8.7 [+6.4, +11.1] |
| GSM8K test | base to sft | 64.5 | 61.0 | -3.6 [-6.3, -0.8] |
| GSM8K test | sft to grpo | 61.0 | 73.2 | +12.3 [+9.7, +14.9] |
| MATH-500 | base to grpo | 34.4 | 40.4 | +6.0 [+2.6, +9.4] |
| MATH-500 | base to sft | 34.4 | 30.8 | -3.6 [-7.2, +0.0] |
| MATH-500 | sft to grpo | 30.8 | 40.4 | +9.6 [+5.6, +13.6] |
| IFEval | base to grpo | 26.1 | 24.4 | -1.7 [-3.7, +0.4] |
| IFEval | base to sft | 26.1 | 26.6 | +0.6 [-2.2, +3.3] |
| IFEval | sft to grpo | 26.6 | 24.4 | -2.2 [-5.2, +0.7] |
