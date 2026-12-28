"""GSM8K baseline evaluator (Phase 1).

Greedy decoding, one fixed prompt, our own answer parser, bootstrap confidence intervals.
Run from the repo root:

  # smoke test on 64 VALIDATION questions (never tune on the test set)
  python -m eval.gsm8k_eval --split val --limit 64 --run-name smoke_val_zero

  # read 20 samples next to what the parser extracted (hand-check)
  python -m eval.gsm8k_eval --split val --limit 64 --show 20 --run-name handcheck_val

  # the real baselines (parser frozen first, then run on test once)
  python -m eval.gsm8k_eval --split test --prompt zero    --run-name base_test_zero    --log
  python -m eval.gsm8k_eval --split test --prompt fewshot --run-name base_test_fewshot --log
"""
import argparse
import json
import time
from datetime import date
from pathlib import Path

import pandas as pd

from eval.stats import bootstrap_ci
from grpo.answers import (
    extract_lenient,
    extract_strict,
    has_format,
    is_correct,
    truncate_completion,
)
from grpo.data import load_gsm8k, load_svamp
from grpo.prompt import build_fewshot_prompt, build_prompt

REPO = Path(__file__).resolve().parents[1]
STOP_STRINGS = ["</answer>", "\nUser:"]  # stop a sequence as soon as it finishes its answer


# ---------------------------------------------------------------- scoring (no GPU needed)
def score_one(row: dict, raw_text: str, n_new: int, max_new_tokens: int) -> dict:
    text = truncate_completion(raw_text)
    strict = extract_strict(text)
    lenient = extract_lenient(text)
    return {
        "idx": row["idx"],
        "gold": row["gold"],
        "pred_strict": strict,
        "pred_lenient": lenient,
        "correct_strict": is_correct(strict, row["gold"]),
        "correct_lenient": is_correct(lenient, row["gold"]),
        "has_format": has_format(text),
        "hit_token_limit": n_new >= max_new_tokens,
        "n_new_tokens": n_new,
        "question": row["question"],
        "completion": text,
    }


def summarise(df: pd.DataFrame, n_boot: int = 10_000) -> dict:
    out = {"n": int(len(df))}
    for name in ("strict", "lenient"):
        ci = bootstrap_ci(df[f"correct_{name}"].to_numpy(), n_boot=n_boot)
        out[f"acc_{name}"] = ci["mean"]
        out[f"ci_{name}"] = [ci["lo"], ci["hi"]]
    out["format_rate"] = float(df["has_format"].mean())
    out["token_limit_rate"] = float(df["hit_token_limit"].mean())
    out["mean_new_tokens"] = float(df["n_new_tokens"].mean())
    return out


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def fmt_acc(s: dict, name: str) -> str:
    lo, hi = s[f"ci_{name}"]
    return f"{pct(s[f'acc_{name}'])} [{pct(lo)}, {pct(hi)}]"


# ---------------------------------------------------------------- generation (needs GPU)
def load_model(model_name: str, adapter: str = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"  # generation continues from the right edge, so pad on the left
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to("cuda")
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        print(f"[eval] loaded adapter {adapter}")
    model.eval()
    return model, tok


def generate_all(prompts, model, tok, batch_size: int, max_new_tokens: int):
    """Greedy-decode every prompt. Returns a list of (text, n_new_tokens) in the ORIGINAL order."""
    import torch
    from transformers import GenerationConfig

    # We build the generation settings ourselves instead of trusting the model's saved defaults.
    # (Instruct models ship with repetition_penalty=1.05 and sampling settings; we want none of that.)
    def make_cfg(with_stop: bool):
        kw = dict(
            do_sample=False,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.0,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        if with_stop:
            kw["stop_strings"] = STOP_STRINGS  # kept INSIDE the config (passing both is deprecated)
        return GenerationConfig(**kw)

    gen_cfg = make_cfg(True)
    lengths = [len(tok(p).input_ids) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -lengths[i])  # longest first: OOM shows up early
    results = [None] * len(prompts)
    use_stop = True
    n_batches = (len(order) + batch_size - 1) // batch_size
    for b in range(n_batches):
        ids = order[b * batch_size : (b + 1) * batch_size]
        enc = tok([prompts[i] for i in ids], return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            try:
                if use_stop:
                    out = model.generate(**enc, generation_config=gen_cfg, tokenizer=tok)  # tokenizer: needed for stop_strings
                else:
                    out = model.generate(**enc, generation_config=gen_cfg)
            except (TypeError, ValueError) as e:
                if not use_stop:
                    raise
                print(f"[eval] stop_strings not supported here ({e}); generating to the token limit instead")
                use_stop = False
                gen_cfg = make_cfg(False)
                out = model.generate(**enc, generation_config=gen_cfg)
        gen = out[:, enc.input_ids.shape[1] :]
        for j, i in enumerate(ids):
            g = gen[j]
            n_new = int((g != tok.pad_token_id).sum())
            results[i] = (tok.decode(g, skip_special_tokens=True), n_new)
        print(f"[eval] batch {b + 1}/{n_batches} done", flush=True)
    return results


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--split", choices=["val", "test", "svamp"], default="val")
    ap.add_argument("--prompt", choices=["zero", "fewshot"], default="zero")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke tests)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--adapter", default=None, help="folder with trained LoRA weights")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--show", type=int, default=5, help="print this many samples for hand-checking")
    ap.add_argument("--log", action="store_true", help="append a row to results/log.md")
    args = ap.parse_args()

    rows = load_svamp() if args.split == "svamp" else load_gsm8k(args.split)
    if args.limit:
        rows = rows[: args.limit]
    build = build_fewshot_prompt if args.prompt == "fewshot" else build_prompt
    prompts = [build(r["question"]) for r in rows]
    print("\n--- first prompt, exactly as the model sees it ---")
    print(prompts[0])
    print("--- end of prompt ---\n")

    import torch
    import transformers

    model, tok = load_model(args.model, args.adapter)
    t0 = time.time()
    results = generate_all(prompts, model, tok, args.batch_size, args.max_new_tokens)
    elapsed = time.time() - t0

    df = pd.DataFrame(
        [score_one(r, text, n, args.max_new_tokens) for r, (text, n) in zip(rows, results)]
    )
    summary = summarise(df)
    summary.update(
        run_name=args.run_name,
        model=args.model, adapter=args.adapter,
        split=args.split,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        seconds=round(elapsed, 1),
        new_tokens_per_second=round(float(df["n_new_tokens"].sum()) / elapsed, 1),
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(0),
    )

    out_dir = REPO / "results" / "preds"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{args.run_name}.csv", index=False)
    (out_dir / f"{args.run_name}.summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=========== SUMMARY ===========")
    print(json.dumps(summary, indent=2))
    print(f"\nstrict  (number inside <answer> tags): {fmt_acc(summary, 'strict')} %")
    print(f"lenient (last number anywhere)       : {fmt_acc(summary, 'lenient')} %")
    print(f"format ok: {pct(summary['format_rate'])} %   hit token limit: {pct(summary['token_limit_rate'])} %")

    print(f"\n=========== {min(args.show, len(df))} SAMPLES (compare completion with the parsed values) ===========")
    for _, r in df.head(args.show).iterrows():
        print(f"\n[idx {r['idx']}] gold={r['gold']}  strict={r['pred_strict']}  lenient={r['pred_lenient']}"
              f"  format={r['has_format']}  tokens={r['n_new_tokens']}")
        print(r["completion"][:700])

    row = (
        f"| {date.today()} | {args.run_name} | {args.model}{' + ' + args.adapter if args.adapter else ''} | {args.split} | {args.prompt} | {summary['n']} "
        f"| {fmt_acc(summary, 'strict')} | {fmt_acc(summary, 'lenient')} "
        f"| {pct(summary['format_rate'])} | {pct(summary['token_limit_rate'])} "
        f"| greedy, max_new_tokens={args.max_new_tokens}, fp16, batch {args.batch_size} |"
    )
    print("\nLOG ROW:\n" + row)
    if args.log:
        with open(REPO / "results" / "log.md", "a") as f:
            f.write(row + "\n")
        print("(appended to results/log.md)")


if __name__ == "__main__":
    main()
