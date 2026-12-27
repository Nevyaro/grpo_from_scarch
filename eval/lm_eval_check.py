"""Cross-check of our evaluator with lm-evaluation-harness, for the final GRPO model.

  python -m eval.lm_eval_check --adapter <folder>

First 400 GSM8K test questions, lm_eval's own prompt and parsing, like the Phase 1 base check.
"""
import argparse

import pandas as pd

from grpo.data import REPO


def build(adapter, model="Qwen/Qwen2.5-1.5B", **kw):
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(pretrained=model, peft=adapter, **kw)
    lm.model.generation_config.max_new_tokens = None  # Qwen's default 2048 would override max_gen_toks
    return lm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    args = ap.parse_args()

    import lm_eval

    lm = build(args.adapter, dtype="float16", device="cuda", batch_size=16)
    res = lm_eval.simple_evaluate(model=lm, tasks=["gsm8k"], limit=400, gen_kwargs="max_gen_toks=400")
    lines = ["# lm-evaluation-harness cross-check, GRPO model, first 400 GSM8K test questions", ""]
    lines += [f"- lm_eval {k}: {100 * v:.1f}" for k, v in res["results"]["gsm8k"].items()
              if k.startswith("exact_match") and "stderr" not in k]
    for name in ("base_test_fewshot", "grpo_test_fewshot"):
        own = pd.read_csv(REPO / "results" / "preds" / f"{name}.csv").head(400)
        lines.append(f"- own evaluator, same questions, {name}: {100 * own.correct_strict.mean():.1f}")
    lines.append("- lm_eval base model, same questions (Phase 1): 60.8")
    text = "\n".join(lines) + "\n"
    (REPO / "results" / "lm_eval_check.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
