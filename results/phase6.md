# Phase 6 results

Greedy decoding, strict accuracy in %, 95% bootstrap intervals. Settings and checkpoints were chosen on validation.

| model | GSM8K test | MATH-500 | IFEval |
|---|---|---|---|
| Base | 64.5 [61.9, 67.0] | 34.4 [30.4, 38.6] | 26.1 [22.4, 29.8] |
| SFT (human solutions) | 61.0 [58.4, 63.6] | 30.8 [26.8, 34.8] | 26.6 [23.1, 30.3] |
| SFT (own correct answers) | 65.9 [63.3, 68.4] | 37.2 [33.0, 41.4] | 25.1 [21.6, 28.8] |
| GRPO | 73.2 [70.8, 75.7] | 40.4 [36.2, 44.6] | 24.4 [20.9, 28.1] |

## Paired differences (10,000 resamples of the test questions)

| test set | A to B | B minus A, 95% CI | verdict |
|---|---|---|---|
| GSM8K test | Base to GRPO | +8.7 [+6.4, +11.1] | B better |
| GSM8K test | SFT (own) to GRPO | +7.4 [+5.1, +9.6] | B better |
| GSM8K test | Base to SFT (own) | +1.4 [-0.2, +3.0] | not clear |
| MATH-500 | Base to GRPO | +6.0 [+2.6, +9.4] | B better |
| MATH-500 | SFT (own) to GRPO | +3.2 [-0.2, +6.4] | not clear |
| MATH-500 | Base to SFT (own) | +2.8 [+0.0, +5.6] | not clear |
| IFEval | Base to GRPO | -1.7 [-3.7, +0.4] | not clear |
| IFEval | SFT (own) to GRPO | -0.7 [-2.6, +1.1] | not clear |
| IFEval | Base to SFT (own) | -0.9 [-3.0, +1.1] | not clear |

## Notes

- SFT (own correct answers) is the roadmap baseline. It is matched to GRPO by **answers generated**: the same 1200 questions, 8 samples each (9600).
- SFT (human solutions) is an additional baseline, run before the planned one.
- The SFT (own) run was added after the first GRPO test results had been seen. GRPO was already frozen and was not changed.
- Each model in this table is one training run. Seed-to-seed spread was studied later, in phase3_final.md.
- A closed session lost the first SFT (own) models. The learning rate already chosen on validation (5e-5) was retrained. Validation best in the lost runs, from the printed log: 77.8 (5e-5), 76.8 (2e-5).
- Contamination (13-word overlap with train): 11 training questions dropped. 3 of 1319 GSM8K test questions overlap and were kept; they can move a score by at most 0.2 points. MATH-500 and IFEval: none.
- lm-evaluation-harness, first 400 GSM8K test questions: base 60.8, GRPO 66.0. Our evaluator on the same questions: 67.5 and 76.5. lm-eval uses its own prompt and answer parsing, not the few-shot prompt used here.
