# GRPO from scratch: teaching Qwen2.5-1.5B grade-school math

Reinforcement learning with a program-checked reward (GRPO), written from scratch, with its own evaluation harness.
Trained on GSM8K, entirely on free Kaggle T4 GPUs.

**[Model on Hugging Face](https://huggingface.co/Nevyaro/qwen2.5-1.5b-gsm8k-grpo-lora)** ·
**[Training curves](https://huggingface.co/spaces/Nevyaro/grpo-curves)** ·
**[Every run](results/log.md)** ·
**[Every decision](DECISIONS.md)**

## Headline result

**GSM8K test accuracy: 64.5% → 73.2%** (+8.7 points, 95% paired-bootstrap CI +6.4 to +11.1).

| Model | GSM8K test (1319) | MATH-500 (500) | IFEval (541) |
|---|---|---|---|
| Base | 64.5 | 34.4 | 26.1 |
| SFT on human solutions | 61.0 | 30.8 | 26.6 |
| SFT on own correct answers | 65.9 | 37.2 | 25.1 |
| **GRPO (V1, released)** | **73.2** | **40.4** | 24.4 |

| GRPO compared with | GSM8K test | MATH-500 | IFEval |
|---|---|---|---|
| Base | +8.7 [+6.4, +11.1] | +6.0 [+2.6, +9.4] | -1.7 [-3.7, +0.4] |
| SFT on own correct answers | +7.4 [+5.1, +9.6] | +3.2 [-0.2, +6.4] | -0.7 [-2.6, +1.1] |

Greedy decoding, strict accuracy in %. Settings and checkpoints were chosen on validation. An interval that includes 0
means the difference is not clear.

On a second unseen set, **SVAMP**, the released model scores **78.2 against 71.7** for the base model
(+6.5 [+4.1, +8.9]).

![Test results](results/phase6.png)

## Highlights
- **GRPO beat both SFT baselines** on GSM8K.
- **Checked against TRL:** no clear difference between this training loop and TRL's `GRPOTrainer` on validation.
- **A negative result, reported:** a change that won on validation did not win on test.
- **Reward hacking reproduced:** a deliberately weak reward was exploited within 100 steps.
- **2× faster rollouts** in a vLLM benchmark.

## How it works

```mermaid
flowchart LR
    Q[4 questions] --> S[8 sampled answers each]
    S --> R[Program checks the answer]
    R --> A[Advantage within each group]
    A --> U[Update LoRA with KL penalty]
    U --> S
```

| Part | Setting |
|---|---|
| Reward | 1.0 for the correct number inside `<answer>`, plus 0.1 for exact format; unfinished answers get 0 |
| GRPO | 4 questions × 8 answers per step, group-relative advantage, KL weight 0.04 |
| Model | LoRA rank 32, 300 steps, learning rate 5e-5; reference = the same model with the adapter off |
| Evaluation | Strict parser, paired bootstrap (10,000 resamples), frozen settings before test, overlap check |

![Training curves](results/runs/main_lr5e5/curves.png)

## Follow-up experiments (V2)

The question: which change makes GRPO clearly better than V1?

| Experiment | What was measured |
|---|---|
| Screening, 150 steps, one seed per change | No change was clearly better by best checkpoint |
| 2 and 4 updates per batch | Clipping acted on 0.2% and 3.4% of tokens; best validation 82.2 and 80.0 against 83.2 (not clear) |
| Drop-uniform, 3 seeds against 3, 300 steps | Best-checkpoint validation 85.7 against 83.6 (+2.1 [+0.6, +3.7]) |
| TRL 1.21.0, same settings, one seed | Best checkpoint +1.0 [-2.0, +4.0] against this loop: not clear |

Drop-uniform replaces questions whose sampled answers are all right or all wrong. It cost more: 2649 questions per run
against 1200, and 6.4 training-step hours against 3.9.

**On test, the validation gain did not carry over:**

| Test set | Base | V1 | V2, mean of 3 seeds | V2 minus V1, 95% CI |
|---|---|---|---|---|
| SVAMP (1000) | 71.7 | 78.2 | 77.8 | -0.4 [-2.1, +1.2] |
| GSM8K test (1319), second look | 64.5 | 73.2 | 71.5 | -1.7 [-3.4, -0.1] |
| MATH-500 (500) | 34.4 | 40.4 | 40.6 | +0.2 [-2.6, +2.9] |
| IFEval (541) | 26.1 | 24.4 | 25.0 | +0.6 [-1.2, +2.5] |

So V1 stays the released model. No setting was changed after the V2 test scores were seen.

![V1 and V2](results/v2.png)

Details: [`results/v2.md`](results/v2.md) · [`results/ablations.md`](results/ablations.md) ·
[`results/phase3_final.md`](results/phase3_final.md)

## Reward hacking
No gaming of the strict reward was seen in the automatic screens and the samples read. That does not prove there is none.

A **deliberately weak** reward (pays if the correct number appears anywhere) produced two behaviours within 100 steps:
dropping the answer format, and being paid while ending on a wrong number. Strict validation accuracy fell from 75.0
to 52.0. Re-scoring the same answers with the strict reward pays neither (this was not retrained). Other settings also
differed in that run. Details: [`results/reward_hacking.md`](results/reward_hacking.md).

## Faster rollouts

| Rollout benchmark, one T4 | Hugging Face `generate` | vLLM |
|---|---|---|
| Seconds per batch | 21.8 | **10.8** |
| Greedy answers correct, of 20 | 13 | 13 |

Compilation and LoRA overhead made the biggest difference in vLLM. It is not yet part of the training loop.
Details: [`results/vllm_bench.md`](results/vllm_bench.md).

## Three lessons
1. **Measure the baseline with the prompt you will train with.** The few-shot prompt alone moved validation accuracy
   from 42.8 to 75.0. Without that baseline, a prompt effect could have looked like a training effect.
2. **The reward is the specification.** A loose check was exploited quickly; a strict parser that the evaluator also
   uses closed those two gaps.
3. **Save work outside the session.** Upload checkpoints as training runs, not after it ends.

## Scope and limits
**Scope**
- One small model and one task family. The MATH-500 score stays low.
- The released model and each SFT baseline are a single training run. Three-seed comparisons cover the V1 setting and
  drop-uniform on validation, and drop-uniform on test.
- With one update per batch, PPO-style clipping is inactive in V1. V2 tested 2 and 4 updates.

**Reading the numbers**
- Best-checkpoint validation scores are optimistic, because the checkpoint is picked on the same 500 questions.
- SFT is matched to GRPO by answers generated (9600 on the same 1200 questions), not by GPU hours.
- The SFT-on-own-answers baseline was added after the first GRPO test results were seen. GRPO was not changed.
- The first runs of that baseline were lost with a closed session. It was retrained at the learning rate already chosen
  on validation (lost runs' best validation: 77.8 at 5e-5, 76.8 at 2e-5).
- 3 of 1319 GSM8K test questions share a 13-word sequence with the training split and were kept (at most 0.2 points).
  What Qwen saw in pretraining cannot be checked.
- A separate check with lm-evaluation-harness (first 400 test questions, its own prompt and parsing) gave 60.8 → 66.0,
  against 67.5 → 76.5 with this project's evaluator. The gain is smaller under its prompt.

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
grpo/            prompt, parser, data, reward, GRPO loop, SFT
eval/            evaluators, bootstrap, audit, reports
results/         log.md, preds/ (per-question predictions), runs/ (training logs)
data/            frozen train/validation split
trl_compare.py   the same setting trained with TRL's GRPOTrainer
DECISIONS.md     every choice and why
```

## How this was built
I ran the experiments on Kaggle, kept the runs going through session limits and disconnects, and published the results.
I used Claude, an AI assistant, to write most of the code and to help plan and analyse the experiments.
