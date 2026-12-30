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
**Why:** it fits a free T4 in float16 with LoRA, and the architecture is the one used in Project 1.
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

## Phase 1 checks
- [x] Dataset counts confirmed 2026-12-23: 7,473 train, 1,319 test; 500 of the train questions held out as validation.
- [x] Parser hand-checked on 20 validation samples (2026-12-23): all 20 matched, no parser change. Cases that shaped the rules:
  - An answer block holding a whole paragraph (several numbers) scores as no answer under strict (idx 207).
  - "72 ounces of tea" reads as 72: one number plus words is accepted (idx 38).
  - Right number inside the tags but the think block closed early: strict is correct, format is False. They are separate flags (idx 240).
- [x] Smoke run (64 validation questions, zero-shot): strict 40.6, lenient 68.8, format 50%, 1.6% hit the token limit.
  Too few questions to quote; it only shows that much of the strict/lenient gap is format.
- Decision kept: no pre-filled `<think>` (format rate 50% is not "very low"), max_new_tokens stays 400 (mean 149 tokens).
- Baselines to run: validation zero-shot and few-shot (Phase 4 compares against validation), then test zero-shot and few-shot, once each.

## D7. Training prompt: few-shot (decided 2026-12-25)
Training, validation and final evaluation use the few-shot prompt (`build_fewshot_prompt`). This replaces the zero-shot default in D4.
**Why:** on validation the three examples alone moved strict accuracy from 42.8 to 75.0 and format to 99.8%. With zero-shot training a gain
could be mostly format, which a prompt already gives for free. Chosen on validation numbers, not test.
**Cost:** less headroom, so the measured gain may be small; longer prompts.
**Baselines to beat:** validation 75.0, test 64.5. Zero-shot rows stay in the log.

## D8. MATH-500 scoring (2026-12-25)
Same template and few-shot examples as GSM8K, greedy, **1024** new tokens (longer solutions), graded with `math-verify`.
The examples are GSM8K-style, so this measures transfer. The same settings are used for every model compared.

## D9. IFEval scoring (2026-12-25)
Instruction wrapped as `User: ... / Assistant:` with no maths system text or examples (they would distort an instruction test).
Greedy, 1280 new tokens (the lm_eval default for this task), official IFEval checkers from `lm_eval`. Same settings for every model compared.
These numbers are only comparable with our own runs, not with published instruct-model scores.

## D10. Train/test overlap (measured 2026-12-25 on Kaggle)
13-word sequence check: GSM8K validation 7/500, GSM8K test 3/1319, MATH-500 0/500, IFEval 0/541 overlap with the training split.
**Action:** drop the 11 affected training questions (`train_idx_to_drop` in `results/contamination.json`) in the training loop.
Test sets and `data/splits.json` are unchanged, so the baselines stay valid.
**Limits:** near-duplicates with fewer than 13 identical words in a row are not caught; Qwen's pretraining data cannot be checked.

## D11. Cross-check with lm-evaluation-harness (2026-12-25)
First 400 GSM8K test questions, base model: lm_eval (its own prompt) 60.8, our evaluator (few-shot) 67.5 on the same questions.
**Reading:** same general range; the prompts and answer extraction differ, but how much of the 6.7-point gap each explains was not tested.
**Note:** Qwen's generation_config sets max_new_tokens=2048, which silently overrides lm_eval's `max_gen_toks`. Clear it before running.
Our own evaluator sets its generation settings explicitly.

## D12. Reward (2026-12-25)
1.0 for a correct number inside `<answer>`, plus 0.1 for exact format. Truncated without `</answer>` gets 0. No length penalty at first.
Only the first `<answer>` block counts, the same as the evaluator.
**Watch:** GRPO divides by the group's spread, so in a group where every answer is wrong, the 0.1 format difference alone produces
full-size advantages. Log how often this happens; compare with removing the division (Dr. GRPO) in Phase 7.

## D13. Training loop (2026-12-25)
LoRA rank 32 on attention and MLP projections; base in float16, adapter in float32; reference model = same model with the adapter off.
Old log-probs are recomputed with a forward pass before the first update (not taken from `generate`), so the first ratio is 1.
KL estimate per token: exp(d) - d - 1. Clip 0.2. Padding token `<|im_start|>`, kept distinct from end-of-answer.
Overfit test: 16 questions the base model gets right 1 to 7 times out of 8, 50 steps, learning rate 5e-5 (higher than the main run on purpose).

## D14. Main run (2026-12-26)
300 steps, 4 questions x 8 answers, learning rate 2e-5 (upper end of the D6 range: only a few hundred steps), KL 0.04, 1 update per batch,
training questions not filtered. Validation: all 500 questions, greedy, every 50 steps and at step 0; the best adapter by validation accuracy is kept.
**Note:** choosing the best step on validation makes its validation score slightly optimistic. The test set is still untouched by training choices.

## D15. Reward-hacking audit and weak-reward demo (2026-12-26)
Audit first: automatic screens (`eval/audit.py`) on the saved completions, then read the flagged ones and a random sample.
Demo, **deliberately weak and labelled as such**: reward 1.0 if the gold number appears anywhere in the completion, KL 0, lr 5e-5,
100 steps, seed 0. It tests whether the model exploits that. Several settings differ from the main run, so it is not a controlled
comparison with it. Whatever happens is reported, including "no exploit appeared".

## D16. SFT baseline (2026-12-26)
Same base model, LoRA rank, training questions and order, 4 questions per step, 300 steps, validation every 50 steps, best kept.
Two learning rates (2e-5, 5e-5), as GRPO had; the better one on validation is used. Target: the GSM8K solution in our format.
**Not equal:** SFT reads human solutions; GRPO only reads final answers but generates 32 answers per step, so it uses far more GPU time.

## D17. Frozen before the test run (2026-12-27)
GRPO model: `main_lr5e5`, step 250 (validation 84.2). SFT model: `sft_lr5e5`, step 250 (71.8). Both chosen on validation only.
Same prompts, token limits and greedy decoding as the base runs. No setting changes after test numbers are seen.
**SFT observation:** both SFT runs stayed below the base model on validation (best 71.8 and 71.0 vs 75.0). Format was normal.
Some lost questions show short solutions that skip a step. The cause was not tested.

## D18. SFT on the base model's own correct answers (2026-12-27)
The first SFT run used GSM8K's human solutions. The plan called for the model's own correct answers, so `grpo/sft_rs.py` adds that baseline:
matched to GRPO by answers generated (9600, same 1200 questions), same LoRA, 300 updates, two learning rates, chosen on validation.
**Order matters:** it was added AFTER the GRPO test numbers were seen. GRPO was not changed. Both SFT results are reported.

## D19. Shipping (2026-12-28)
- License of the base model checked on its Hugging Face page: Apache-2.0 (closes the D2 open item). The adapter is released under it.
- Published: the LoRA adapter only, no merged model.
- Weights and Biases report (in the roadmap): account login was unavailable; V2 publishes the curves with Trackio instead. Training curves are in `results/runs/main_lr5e5/curves.png`.
- Phase 7 (optional) was skipped, so there is no ablation table.

## D20. V2 (2026-12-28)
V1 updated once per batch, so the probability ratio was 1 and clipping never acted: the update was the group-standardised
advantage gradient (REINFORCE with a group baseline) plus the KL penalty. V2 tests several updates per batch, and every
ablation left over from V1. Choices are made on validation only; a change counts if its paired 95% interval against the
V1 setting is above 0. Runs are backed up with `--hub` and can be resumed with `--resume`.

## D21. V2 Phase 0 gate (2026-12-28)
`resume_b` was stopped after step 10, the session was closed, and it was resumed from the Hugging Face backup to step 20.
KL was 0.0127 at step 10 and 0.0138 at step 11 (a lost adapter would give about 0), so training continued from the saved model.
Exact equality after resume is tested on CPU only. Two unbroken same-seed GPU runs (`resume_a`, `resume_b`) matched for
steps 1 to 5 and differed from step 6, so GPU runs here are not exactly repeatable (likely float16 arithmetic; not tested).

## D22. V2 unseen test set (2026-12-28)
SVAMP, all 1000 questions, from its original repository (MIT), stored in `data/svamp.json`. Same few-shot prompt, greedy,
400 tokens, strict scoring. Base and V1 are scored once now; V2 once at the end. Never used to choose a setting.

## D23. V2 Phase 2 rules (2026-12-28, fixed before any Phase 2 result)
Every experiment is run; none is skipped. Screening: 150 steps, lr 5e-5, validation at steps 50, 100 and 150.
Reference: `main_lr5e5` (same settings, seed 0), plus one run with seed 1 to show the noise between runs.
A change is compared with the reference by the best of its three validation checkpoints, paired question by question;
the step 150 values are reported too. E8 also reports how many questions it generated, since it samples more.
All runs back up to the private repo `grpo-v2-backup`.

## D24. Phase 3 candidates (2026-12-29, after seeing Phase 2)
By best checkpoint, no change's 95% interval is above 0, so there is no proven winner.
E8 goes to 300 steps with seeds 0, 1, 2 (its step 150 interval is above 0; chosen after seeing results).
E9 (seed 0) is extended to 300 steps (highest single checkpoint). The TRL comparison follows.

## D25. Phase 3B (2026-12-29, before these results)
TRL GRPOTrainer 1.21.0 repeats the reference setting (seed 0). Known difference: TRL divides by the
sample standard deviation of a group (n-1); ours uses the population one (n).
The reference also gets seeds 1 and 2 at 300 steps, to compare three seeds with E8's three.

## D26. Phase 4 plan (2026-12-30, before any V2 test score)
Phase 3: E8 beats the reference on validation (three seeds each). E8 goes to the final test.
For each E8 seed, take its best validation checkpoint. Score it on SVAMP, GSM8K test (second look),
MATH-500 and IFEval. Report the mean of the three seeds, with paired intervals against base and V1.

## D27. Phase 4 result (2026-12-30)
The three E8 seeds did not beat V1 on test: GSM8K 71.5 vs 73.2 (-1.7 [-3.4, -0.1]), no clear
difference on SVAMP, MATH-500 and IFEval. The validation gain did not carry over.
V1 stays the released model. No setting is changed after seeing the test scores.

## D28. Faster rollouts (2026-12-30)
vLLM with compilation on halved rollout time in a benchmark (21.8 s to 10.8 s per batch, results/vllm_bench.md).
The training loop keeps Hugging Face generate; no training result depends on vLLM.
