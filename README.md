# GRPO post-training on Qwen2.5-1.5B, with an evaluation harness

GRPO (reinforcement learning from a program-checked reward), written from scratch, used to teach Qwen2.5-1.5B to solve
grade-school math word problems (GSM8K). Everything ran on free Kaggle T4 GPUs.

Most of the code was written with Claude. The runs were executed on Kaggle by the repository owner.

**Result:** GSM8K test accuracy went from **64.5% to 73.2%** (+8.7 points, 95% paired-bootstrap CI +6.4 to +11.1).
Supervised fine-tuning (SFT) on the model's own correct answers reached 65.9%. This released model (V1) is one
training run. Later experiments (V2, below) improved validation accuracy but **did not beat V1 on test**.

**Model:** [LoRA adapter and model card on Hugging Face](https://huggingface.co/Nevyaro/qwen2.5-1.5b-gsm8k-grpo-lora)

![Test results](results/phase6.png)

## Results

Greedy decoding, strict accuracy in %. Settings and checkpoints were chosen on validation.

| model | GSM8K test (1319) | MATH-500 (500) | IFEval (541) |
|---|---|---|---|
| Base | 64.5 | 34.4 | 26.1 |
| SFT on human solutions | 61.0 | 30.8 | 26.6 |
| SFT on own correct answers | 65.9 | 37.2 | 25.1 |
| **GRPO** | **73.2** | **40.4** | 24.4 |

| GRPO compared with | GSM8K test | MATH-500 | IFEval |
|---|---|---|---|
| Base | +8.7 [+6.4, +11.1] | +6.0 [+2.6, +9.4] | -1.7 [-3.7, +0.4] |
| SFT on own correct answers | +7.4 [+5.1, +9.6] | +3.2 [-0.2, +6.4] | -0.7 [-2.6, +1.1] |

An interval that includes 0 means the difference is not clear. So: GRPO beat both on GSM8K, beat the base model on
MATH-500, was not clearly better than SFT on MATH-500, and showed no clear change on IFEval (a check that ordinary
instruction following did not get worse).

Cross-check with lm-evaluation-harness (first 400 GSM8K test questions, its own prompt and parsing): base 60.8,
GRPO 66.0. Our evaluator on the same questions: 67.5 and 76.5. The gain is smaller under lm-eval's prompt.

Full intervals: [`results/phase6.md`](results/phase6.md). Every run: [`results/log.md`](results/log.md).
Examples, including failures: [`results/examples.md`](results/examples.md).

## What was built
- **Reward:** 1.0 for the correct number inside `<answer>`, plus 0.1 for exact format. An unfinished answer gets 0.
- **GRPO:** 4 questions x 8 sampled answers per step, advantage relative to the group, KL penalty 0.04 against the base
  model, LoRA rank 32, 300 steps, learning rate 5e-5. Reference model = the same model with the adapter switched off.
- **Evaluation:** strict parser, paired bootstrap (10,000 resamples), frozen settings before the test run, train/test
  overlap check.

![Training curves](results/runs/main_lr5e5/curves.png)

## V2: follow-up experiments
Full tables: [`results/v2.md`](results/v2.md), rebuilt from saved files by `python -m eval.v2_report`.

![V1 and V2](results/v2.png)

Training curves of the saved runs: [Trackio dashboard](https://huggingface.co/spaces/Nevyaro/grpo-curves).

- **Screening** ([`results/ablations.md`](results/ablations.md)): 150 steps, one seed per change. By best checkpoint,
  no change was clearly better than the V1 setting.
- **Several updates per batch:** with 2 and 4 updates, clipping acted on 0.2% and 3.4% of tokens on average. Best
  validation accuracy was 82.2 and 80.0, against 83.2 with one update; neither difference is clear.
- **Drop-uniform** (replace questions whose sampled answers are all right or all wrong), three seeds against three at
  300 steps: best-checkpoint validation 85.7 against 83.6 (+2.1 [+0.6, +3.7]). It generated 2649 questions per run
  against 1200, and took 6.4 training-step hours against 3.9.
- **TRL 1.21.0** with the same settings (one seed): no clear difference from this loop on validation
  (best checkpoint +1.0 [-2.0, +4.0]). [`results/phase3_final.md`](results/phase3_final.md)
- **Test:** the validation gain did not carry over.

| test set | base | V1 | V2, mean of 3 seeds | V2 minus V1, 95% CI |
|---|---|---|---|---|
| SVAMP (1000) | 71.7 | 78.2 | 77.8 | -0.4 [-2.1, +1.2] |
| GSM8K test (1319), second look | 64.5 | 73.2 | 71.5 | -1.7 [-3.4, -0.1] |
| MATH-500 (500) | 34.4 | 40.4 | 40.6 | +0.2 [-2.6, +2.9] |
| IFEval (541) | 26.1 | 24.4 | 25.0 | +0.6 [-1.2, +2.5] |

V1 stays the released model. No setting was changed after the V2 test scores were seen. Intervals are over questions
and do not include seed-to-seed variation.

## Reward hacking
No gaming of the strict reward was seen in the automatic screens and the samples read. That does not prove there is none.

A **deliberately weak** reward (pays if the correct number appears anywhere) produced two behaviours within 100 steps:
dropping the answer format, and being paid while ending on a wrong number. Strict validation accuracy fell from 75.0
to 52.0. Re-scoring the same answers with the strict reward pays neither (this was not retrained). Other settings also
differed in that run. Details: [`results/reward_hacking.md`](results/reward_hacking.md).

## Limitations
- The released model and the SFT baselines are one training run each. Three seeds were run only for the V1 setting
  and drop-uniform, on validation and (drop-uniform only) on test.
- V1 uses one update per batch, so the probability ratio was always 1 and PPO-style clipping **never acted** in it.
- Validation has 500 questions and picks the best checkpoint, so best-checkpoint numbers are optimistic.
- Small model, one task family. The MATH-500 score stays low.
- SFT is matched by answers generated (9600 on the same 1200 questions), not by GPU hours.
- The SFT-on-own-answers run was added after the first GRPO test results had been seen. GRPO was not changed.
- A closed session lost the first such SFT models. The learning rate already chosen on validation was retrained.
  Validation best of the lost runs, from the printed log: 77.8 (5e-5) and 76.8 (2e-5).
- 3 of 1319 GSM8K test questions share a 13-word sequence with the training split and were kept (at most 0.2 points).
  What Qwen saw in pretraining cannot be checked.

## Three lessons
1. **Measure the baseline with the prompt you will train with.** The few-shot prompt alone moved validation accuracy
   from 42.8 to 75.0. Without that baseline, a prompt effect could have looked like a training effect.
2. **The reward is the specification.** A loose check was exploited quickly; a strict parser that the evaluator also
   uses closed those two gaps.
3. **Save work outside the session.** Upload checkpoints as training runs, not after it ends.

**Faster rollouts:** in a benchmark, vLLM took 10.8 s per batch against 21.8 s for Hugging Face `generate`
([`results/vllm_bench.md`](results/vllm_bench.md)). It is not yet part of the training loop.

## Reproduce
```bash
pip install -r requirements.txt
python -m pytest -q                      # no GPU needed
python -m eval.phase6_report             # rebuilds the V1 table and plot from saved predictions
python -m eval.v2_report                 # rebuilds the V2 table and plot
python -m eval.publish_curves            # training curves in Trackio (needs: pip install trackio==0.47.1)
python -m grpo.train --run-name my_run --steps 300 --lr 5e-5 --val-every 50   # T4, several hours
python -m eval.gsm8k_eval --split test --prompt fewshot --run-name my_test --adapter checkpoints/my_run/best
```
On Kaggle, see [`notebooks/kaggle_reproduce.ipynb`](notebooks/kaggle_reproduce.ipynb). Recorded versions for the final
runs: torch 2.11.0, transformers 5.20.2. Keys go in Kaggle Secrets, never in a cell or a file.

## Layout
```
grpo/       prompt, parser, data, reward, GRPO loop, SFT
eval/       evaluators, bootstrap, audit, reports
results/    log.md, preds/ (per-question predictions), runs/ (training logs)
data/       frozen train/validation split
trl_compare.py  the same setting trained with TRL's GRPOTrainer
DECISIONS.md   every choice and why
```