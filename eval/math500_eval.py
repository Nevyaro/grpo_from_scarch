"""MATH-500 baseline: the out-of-distribution test (harder maths than GSM8K, never used for training).

  python -m eval.math500_eval --run-name base_math500_fewshot --log

Same prompt template as GSM8K. Greedy decoding. max_new_tokens is 1024 because these solutions are
much longer; use the same value for every model that is compared.
"""
import argparse
import json
import time
from datetime import date

import pandas as pd

from eval.gsm8k_eval import REPO, fmt_acc, generate_all, load_model, pct, summarise
from grpo.answers import has_format, truncate_completion
from grpo.math_grade import candidate_lenient, candidate_strict, is_equal
from grpo.prompt import build_fewshot_prompt, build_prompt

DATASET = "HuggingFaceH4/MATH-500"


def load_math500():
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="test")
    print(f"[data] {DATASET}: {len(ds)} questions")
    return [
        {"idx": i, "question": ex["problem"], "gold": ex["answer"], "subject": ex["subject"], "level": ex["level"]}
        for i, ex in enumerate(ds)
    ]


def score_one(row, raw_text, n_new, max_new_tokens):
    text = truncate_completion(raw_text)
    strict, lenient = candidate_strict(text), candidate_lenient(text)
    return {
        "idx": row["idx"], "subject": row["subject"], "level": row["level"], "gold": row["gold"],
        "pred_strict": strict, "pred_lenient": lenient,
        "correct_strict": is_equal(row["gold"], strict),
        "correct_lenient": is_equal(row["gold"], lenient),
        "has_format": has_format(text),
        "hit_token_limit": n_new >= max_new_tokens,
        "n_new_tokens": n_new, "question": row["question"], "completion": text,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--prompt", choices=["zero", "fewshot"], default="fewshot")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--adapter", default=None, help="folder with trained LoRA weights")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--show", type=int, default=5)
    ap.add_argument("--log", action="store_true")
    args = ap.parse_args()

    rows = load_math500()
    if args.limit:
        rows = rows[: args.limit]
    build = build_fewshot_prompt if args.prompt == "fewshot" else build_prompt

    import torch
    import transformers

    model, tok = load_model(args.model, args.adapter)
    t0 = time.time()
    results = generate_all([build(r["question"]) for r in rows], model, tok, args.batch_size, args.max_new_tokens)
    elapsed = time.time() - t0

    print("[eval] grading...", flush=True)
    df = pd.DataFrame([score_one(r, t, n, args.max_new_tokens) for r, (t, n) in zip(rows, results)])
    summary = summarise(df)
    summary.update(
        run_name=args.run_name, model=args.model, adapter=args.adapter, split="math500", prompt=args.prompt,
        max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, seconds=round(elapsed, 1),
        torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
    )
    out = REPO / "results" / "preds"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.run_name}.csv", index=False)
    (out / f"{args.run_name}.summary.json").write_text(json.dumps(summary, indent=2))

    for _, r in df.head(args.show).iterrows():
        print(f"\n[idx {r['idx']}] gold={r['gold']}  strict={r['pred_strict']}  ok={r['correct_strict']}")
        print(r["completion"][-500:])

    row = (
        f"| {date.today()} | {args.run_name} | {args.model}{' + ' + args.adapter if args.adapter else ''} | math500 | {args.prompt} | {summary['n']} "
        f"| {fmt_acc(summary, 'strict')} | {fmt_acc(summary, 'lenient')} "
        f"| {pct(summary['format_rate'])} | {pct(summary['token_limit_rate'])} "
        f"| greedy, max_new_tokens={args.max_new_tokens}, fp16, batch {args.batch_size}, math-verify |"
    )
    print("\nLOG ROW:\n" + row)
    if args.log:
        with open(REPO / "results" / "log.md", "a") as f:
            f.write(row + "\n")


if __name__ == "__main__":
    main()
