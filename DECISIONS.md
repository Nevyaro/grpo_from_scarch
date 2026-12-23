# Decisions

Each choice, why we made it, and what would make us revisit it. Starting values are marked **guess**.
If a decision changes, add a dated line here instead of editing history.

## D1. Repo layout
`grpo/` holds code shared by evaluation and training (prompt, answer parsing, data). `eval/` is the evaluator and statistics.
`configs/`, `notebooks/`, `results/` (with `log.md` and `preds/`), `data/splits.json`, `tests/`.
**Why:** the prompt and the answer parser are used by the baseline, the reward function and the final evaluation.
Keeping one copy means "correct" means the same thing everywhere.

## D2. Model
Qwen2.5-1.5B **base**. Fallback: Qwen2.5-1.5B-Instruct if the base model cannot learn the answer format within the first 50 training steps.
**Why:** it fits a free T4 in float16 with LoRA, and you already know the architecture from Project 1.
**Open item:** read the license on the model's Hugging Face page before uploading anything (Phase 8).

## D3. Data
- Train: GSM8K train minus 500 validation questions.
- Validation: 500 questions held out from GSM8K train, fixed seed 1234, saved in `data/splits.json`. Used for all tuning and for parser fixes.
- Test: GSM8K test. Used for the base-model baseline once the parser is frozen, and for final numbers. Never used to choose settings.
- MATH-500 and IFEval: control tests, base model measured in Phase 1, final models in Phase 6.
**Why:** if we tune on the test set, the test accuracy is no longer an honest estimate of unseen questions.
**Open item:** confirm the real counts when the data loads (expected: 7,473 train and 1,319 test).

## D4. Prompt, answer format, and scoring
- One template (`grpo/prompt.py`): instruction, then `User: <question>` and `Assistant:`. The model writes
  `<think> ... </think> <answer> ... </answer>`. No tag is pre-filled for it.
- Few-shot variant: the same instruction plus three hand-written worked examples (not from GSM8K).
- **Strict** score (the one that counts): the first complete `<answer>` block must contain exactly one number.
  Commas, `$`, `%`, trailing words and fractions like 3/4 are handled; "5 + 3" counts as no answer.
- **Lenient** score (diagnostic): the last number in the text. It separates format failures from maths failures.
- Completions are cut right after the first `</answer>` and before any invented `User:` turn.
**Why:** the trained model and the baseline must be scored by the same rules and the same prompt, or a "gain" could be only a prompt or parser change.
**Revisit if:** the base model's format rate is very low (then consider pre-filling `<think>`), but that changes the template, so every baseline is re-run.

## D5. Sampling
- Evaluation: greedy decoding (no randomness), up to 400 new tokens, float16. Generation settings are built explicitly so no model default (such as a repetition penalty) leaks in.
- Training rollouts (later): temperature 1.0, up to about 400 new tokens.
**Why:** greedy makes a measurement repeatable; temperature 1.0 gives the 8 answers per question the variety that GRPO needs.
**Revisit if:** the baseline shows many completions hitting the 400-token limit.

## D6. Starting values for training (all **guesses**, to be tuned on validation)
LoRA rank 32, learning rate 1e-5, 8 answers per question, 4 questions per step, KL weight 0.04, one update per rollout batch.
**Why:** values inside the ranges in the roadmap; they are starting points, not recommendations proven for this setup.

## Open items before Phase 1 is done
- [ ] Parser checked by hand on 20 validation samples; every fix noted here.
- [ ] Real dataset counts confirmed.
