# GRPO post-training on Qwen2.5-1.5B with a rigorous evaluation harness

Status: **Phase 0-1 in progress** (decisions and GSM8K baseline). No results yet.

Goal: teach Qwen2.5-1.5B to solve GSM8K word problems with reinforcement learning from a program-checked reward
(GRPO, implemented from scratch), and measure the result honestly: confidence intervals, a held-out test set,
an out-of-distribution test, a regression control, and an audit of how the model tried to cheat the reward.

Compute: a free Kaggle T4 only.

## How this was built
Most of the code in this repository was written with Claude (Anthropic). I directed the work, chose and recorded the
decisions in `DECISIONS.md`, ran every experiment on Kaggle, and every number in `results/log.md` is one I measured.

## Layout
```
grpo/      shared code: prompt template, answer parsing, data and split
eval/      evaluator and bootstrap statistics
configs/   run settings (filled in from Phase 3)
notebooks/ Kaggle notebooks
results/   log.md (one row per run) and preds/ (per-question predictions)
data/      splits.json (frozen train/validation split)
tests/     pytest
```

## Run the tests (no GPU needed)
```
python -m pytest -q
python -m grpo.prompt
```
