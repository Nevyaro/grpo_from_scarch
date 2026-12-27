"""IFEval baseline: the control test ("did training make the model worse at following instructions?").

  python -m eval.ifeval_eval --limit 16 --run-name smoke_ifeval --show 4
  python -m eval.ifeval_eval --run-name base_ifeval --log

Generation is our own greedy loop. Grading uses the official IFEval rule checkers shipped in lm_eval.
The maths prompt does not apply here, so the instruction is only wrapped as  "User: ...\\nAssistant:".

In the log table: "strict acc" = prompt-level strict, "lenient acc" = prompt-level loose.
"""
import argparse
import json
import time
from datetime import date

import pandas as pd

from eval.gsm8k_eval import REPO, generate_all, load_model, pct
from eval.stats import bootstrap_ci

DATASET = "google/IFEval"


def build_prompt(instruction: str) -> str:
    return f"User: {instruction.strip()}\nAssistant:"


def cut_next_turn(text: str) -> str:
    """The base model may invent the next 'User:' turn. Cut it off."""
    cut = text.find("\nUser:")
    return (text if cut == -1 else text[:cut]).strip()


def score_one(doc, raw_text, n_new, max_new_tokens):
    from lm_eval.tasks.ifeval.utils import process_results

    text = cut_next_turn(raw_text)
    r = process_results(doc, [text])
    return {
        "key": doc["key"],
        "correct_strict": bool(r["prompt_level_strict_acc"]),
        "correct_loose": bool(r["prompt_level_loose_acc"]),
        "n_instructions": len(r["inst_level_strict_acc"]),
        "followed_strict": int(sum(r["inst_level_strict_acc"])),
        "followed_loose": int(sum(r["inst_level_loose_acc"])),
        "hit_token_limit": n_new >= max_new_tokens,
        "n_new_tokens": n_new,
        "question": doc["prompt"],
        "completion": text,
    }


def summarise(df, n_boot=10_000):
    out = {"n": int(len(df))}
    for name in ("strict", "loose"):
        ci = bootstrap_ci(df[f"correct_{name}"].to_numpy(), n_boot=n_boot)
        out[f"acc_{name}"] = ci["mean"]
        out[f"ci_{name}"] = [ci["lo"], ci["hi"]]
        out[f"inst_{name}"] = float(df[f"followed_{name}"].sum() / df["n_instructions"].sum())
    out["token_limit_rate"] = float(df["hit_token_limit"].mean())
    return out


def fmt(s, name):
    lo, hi = s[f"ci_{name}"]
    return f"{pct(s[f'acc_{name}'])} [{pct(lo)}, {pct(hi)}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--adapter", default=None, help="folder with trained LoRA weights")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--log", action="store_true")
    args = ap.parse_args()

    from datasets import load_dataset

    docs = list(load_dataset(DATASET, split="train"))
    print(f"[data] {DATASET}: {len(docs)} prompts")
    if args.limit:
        docs = docs[: args.limit]

    # fail fast on a missing checker dependency, BEFORE spending GPU time
    score_one(docs[0], "test", 1, args.max_new_tokens)

    import torch
    import transformers

    model, tok = load_model(args.model, args.adapter)
    t0 = time.time()
    results = generate_all([build_prompt(d["prompt"]) for d in docs], model, tok, args.batch_size, args.max_new_tokens)
    elapsed = time.time() - t0

    df = pd.DataFrame([score_one(d, t, n, args.max_new_tokens) for d, (t, n) in zip(docs, results)])
    s = summarise(df)
    s.update(run_name=args.run_name, model=args.model, adapter=args.adapter, split="ifeval", prompt="wrapper",
             max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, seconds=round(elapsed, 1),
             torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0))
    out = REPO / "results" / "preds"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.run_name}.csv", index=False)
    (out / f"{args.run_name}.summary.json").write_text(json.dumps(s, indent=2))

    for _, r in df.head(args.show).iterrows():
        print(f"\n[key {r['key']}] ok={r['correct_strict']}  followed={r['followed_strict']}/{r['n_instructions']}")
        print("ASK :", r["question"][:300])
        print("SAID:", r["completion"][:400])

    row = (
        f"| {date.today()} | {args.run_name} | {args.model}{' + ' + args.adapter if args.adapter else ''} | ifeval | wrapper | {s['n']} "
        f"| {fmt(s, 'strict')} | {fmt(s, 'loose')} | - | {pct(s['token_limit_rate'])} "
        f"| greedy, max_new_tokens={args.max_new_tokens}, fp16, batch {args.batch_size}, "
        f"inst-level {pct(s['inst_strict'])}/{pct(s['inst_loose'])} |"
    )
    print("\nLOG ROW:\n" + row)
    if args.log:
        with open(REPO / "results" / "log.md", "a") as f:
            f.write(row + "\n")


if __name__ == "__main__":
    main()
