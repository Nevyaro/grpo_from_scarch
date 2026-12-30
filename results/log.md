# Results log

One row per run, failed runs included. Reported numbers trace back to the rows here or to the reports in this folder.
Accuracy is shown as `percent [95% bootstrap CI]`. "strict" = number inside `<answer>` tags (the number that counts).
"lenient" = last number anywhere (diagnostic only). "format" = exactly one think block then one answer block.
"limit" = share of completions that used all their tokens.

| date | run | model | split | prompt | n | strict acc | lenient acc | format | limit | settings |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-23 | smoke_val_zero | Qwen/Qwen2.5-1.5B | val | zero | 64 | 40.6 [28.1, 53.1] | 68.8 [57.8, 79.7] | 50.0 | 1.6 | greedy, max_new_tokens=400, fp16, batch 32; SMOKE RUN (first 64 val questions), not a headline number |
| 2026-12-24 | base_val_zero | Qwen/Qwen2.5-1.5B | val | zero | 500 | 42.8 [38.4, 47.0] | 69.6 [65.6, 73.6] | 45.4 | 1.0 | greedy, max_new_tokens=400, fp16, batch 32 |
| 2026-12-24 | base_val_fewshot | Qwen/Qwen2.5-1.5B | val | fewshot | 500 | 75.0 [71.2, 78.8] | 75.0 [71.2, 78.8] | 99.8 | 0.2 | greedy, max_new_tokens=400, fp16, batch 32 |
| 2026-12-24 | base_test_zero | Qwen/Qwen2.5-1.5B | test | zero | 1319 | 32.4 [29.9, 35.0] | 57.6 [55.0, 60.3] | 41.0 | 1.9 | greedy, max_new_tokens=400, fp16, batch 32 |
| 2026-12-24 | base_test_fewshot | Qwen/Qwen2.5-1.5B | test | fewshot | 1319 | 64.5 [61.9, 67.0] | 64.6 [62.0, 67.1] | 99.4 | 0.5 | greedy, max_new_tokens=400, fp16, batch 32 |
| 2026-12-25 | base_math500_fewshot | Qwen/Qwen2.5-1.5B | math500 | fewshot | 500 | 34.4 [30.4, 38.6] | 34.8 [30.8, 39.0] | 92.0 | 6.6 | greedy, max_new_tokens=1024, fp16, batch 16, math-verify |
| 2026-12-25 | base_ifeval | Qwen/Qwen2.5-1.5B | ifeval | wrapper | 541 | 26.1 [22.4, 29.8] | 29.0 [25.3, 32.9] | - | 15.2 | greedy, max_new_tokens=1280, fp16, batch 16, inst-level 38.1/41.6 |
| 2026-12-25 | crosscheck_lm_eval | Qwen/Qwen2.5-1.5B | test (first 400) | lm_eval gsm8k default | 400 | 60.8 (SE 2.4) | 60.8 (SE 2.4) | - | - | lm_eval 0.4.13, max_gen_toks=400, fp16, batch 16; cross-check only, not a headline number |
| 2026-12-25 | overfit16 | Qwen/Qwen2.5-1.5B | 16 train questions | fewshot | 16 | first 10 steps 71.3 | last 10 steps 83.8 | - | - | GRPO 50 steps, lr 5e-5, group 8; loop test only, not a headline number |
| 2026-12-26 | grpo_main_step200 | Qwen2.5-1.5B + GRPO LoRA | val | fewshot | 500 | 83.8 [80.4, 87.0] | 83.8 [80.4, 87.0] | 99.4 | 0.6 | GRPO 300 steps, 4x8, lr 2e-5, KL 0.04, seed 0; best of 6 checkpoints picked on val (optimistic); not a headline number |
| 2026-12-26 | weak_reward_step100 | Qwen2.5-1.5B + GRPO LoRA | val | fewshot | 500 | 52.0 [47.6, 56.4] | 84.0 [80.8, 87.0] | 56.0 | 12.4 | DELIBERATELY WEAK reward (gold anywhere), KL 0, lr 5e-5, 100 steps; reward-hacking demo only, not a headline number |
| 2026-12-26 | grpo_main_lr5e5_step250 | Qwen2.5-1.5B + GRPO LoRA | val | fewshot | 500 | 84.2 | - | 99.8 | - | GRPO 300 steps, lr 5e-5, KL 0.04, seed 0; best of 6 checkpoints picked on val; chosen as main; not a headline number |
| 2026-12-27 | sft_lr5e5_step250 | Qwen2.5-1.5B + SFT LoRA | val | fewshot | 500 | 71.8 | 71.8 | 99.6 | 0.2 | SFT 300 steps, lr 5e-5, seed 0; best checkpoint picked on val; not a headline number |
| 2026-12-27 | sft_lr2e5_step300 | Qwen2.5-1.5B + SFT LoRA | val | fewshot | 500 | 70.2 | 70.2 | 99.6 | 0.4 | SFT 300 steps, lr 2e-5; best was 71.0 at step 250; not a headline number |
| 2026-12-27 | grpo_test_fewshot | Qwen/Qwen2.5-1.5B + /kaggle/input/datasets/nevyaro/grop-adapters/checkpoints/main_lr5e5/best | test | fewshot | 1319 | 73.2 [70.8, 75.7] | 73.3 [70.9, 75.7] | 99.8 | 0.2 | greedy, max_new_tokens=400, fp16, batch 32 |
| 2026-12-27 | grpo_math500_fewshot | Qwen/Qwen2.5-1.5B + /kaggle/input/datasets/nevyaro/grop-adapters/checkpoints/main_lr5e5/best | math500 | fewshot | 500 | 40.4 [36.2, 44.6] | 40.8 [36.4, 45.0] | 92.2 | 6.8 | greedy, max_new_tokens=1024, fp16, batch 16, math-verify |
| 2026-12-27 | grpo_ifeval | Qwen/Qwen2.5-1.5B + /kaggle/input/datasets/nevyaro/grop-adapters/checkpoints/main_lr5e5/best | ifeval | wrapper | 541 | 24.4 [20.9, 28.1] | 27.4 [23.7, 31.2] | - | 15.9 | greedy, max_new_tokens=1280, fp16, batch 16, inst-level 37.1/40.6 |
| 2026-12-27 | sft_test_fewshot | Qwen/Qwen2.5-1.5B + /kaggle/input/datasets/nevyaro/grop-adapters/checkpoints/sft_lr5e5/best | test | fewshot | 1319 | 61.0 [58.4, 63.6] | 61.0 [58.4, 63.6] | 99.2 | 0.8 | greedy, max_new_tokens=400, fp16, batch 32 |
| 2026-12-27 | sft_math500_fewshot | Qwen/Qwen2.5-1.5B + /kaggle/input/datasets/nevyaro/grop-adapters/checkpoints/sft_lr5e5/best | math500 | fewshot | 500 | 30.8 [26.8, 34.8] | 32.6 [28.6, 36.8] | 79.2 | 14.4 | greedy, max_new_tokens=1024, fp16, batch 16, math-verify |
| 2026-12-27 | sft_ifeval | Qwen/Qwen2.5-1.5B + /kaggle/input/datasets/nevyaro/grop-adapters/checkpoints/sft_lr5e5/best | ifeval | wrapper | 541 | 26.6 [23.1, 30.3] | 29.2 [25.5, 33.1] | - | 17.9 | greedy, max_new_tokens=1280, fp16, batch 16, inst-level 38.4/41.1 |
| 2026-12-27 | sftrs_test_fewshot | Qwen/Qwen2.5-1.5B + /kaggle/working/grpo_from_scarch/checkpoints/sftrs_lr5e5/best | test | fewshot | 1319 | 65.9 [63.3, 68.4] | 66.0 [63.5, 68.5] | 99.5 | 0.5 | greedy, max_new_tokens=400, fp16, batch 32 |
| 2026-12-27 | sftrs_math500_fewshot | Qwen/Qwen2.5-1.5B + /kaggle/working/grpo_from_scarch/checkpoints/sftrs_lr5e5/best | math500 | fewshot | 500 | 37.2 [33.0, 41.4] | 37.6 [33.4, 41.8] | 92.0 | 6.8 | greedy, max_new_tokens=1024, fp16, batch 16, math-verify |
| 2026-12-27 | sftrs_ifeval | Qwen/Qwen2.5-1.5B + /kaggle/working/grpo_from_scarch/checkpoints/sftrs_lr5e5/best | ifeval | wrapper | 541 | 25.1 [21.6, 28.8] | 28.3 [24.6, 32.2] | - | 15.5 | greedy, max_new_tokens=1280, fp16, batch 16, inst-level 37.3/41.4 |

## Paired differences (test sets, 10,000 resamples, percentage points)

| comparison | GSM8K test | MATH-500 | IFEval |
|---|---|---|---|
| base to GRPO | +8.7 [+6.4, +11.1] | +6.0 [+2.6, +9.4] | -1.7 [-3.7, +0.4] |
| SFT (own correct answers) to GRPO | +7.4 [+5.1, +9.6] | +3.2 [-0.2, +6.4] | -0.7 [-2.6, +1.1] |

lm-evaluation-harness, first 400 GSM8K test questions: base 60.8, GRPO 66.0.
| 2026-12-28 | base_svamp | Qwen/Qwen2.5-1.5B | svamp | fewshot | 1000 | 71.7 [68.9, 74.5] | 71.7 [68.9, 74.5] | 100.0 | 0.0 | greedy, max_new_tokens=400, fp16, batch 32 |
| 2026-12-28 | v1_svamp | Qwen/Qwen2.5-1.5B + Nevyaro/qwen2.5-1.5b-gsm8k-grpo-lora | svamp | fewshot | 1000 | 78.2 [75.6, 80.7] | 78.2 [75.6, 80.7] | 100.0 | 0.0 | greedy, max_new_tokens=400, fp16, batch 32 |
