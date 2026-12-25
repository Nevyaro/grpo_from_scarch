"""Sanity check: score the base model's answers on 100 TRAINING questions and read 20 of them.

  python -m eval.reward_check
"""
import json

from eval.gsm8k_eval import REPO, generate_all, load_model
from grpo.data import load_gsm8k
from grpo.prompt import build_fewshot_prompt
from grpo.rewards import score

N, SHOW, MAX_NEW = 100, 20, 400


def main():
    drop = set(json.loads((REPO / "results" / "contamination.json").read_text())["train_idx_to_drop"])
    rows = [r for r in load_gsm8k("train") if r["idx"] not in drop][:N]
    model, tok = load_model("Qwen/Qwen2.5-1.5B")
    out = generate_all([build_fewshot_prompt(r["question"]) for r in rows], model, tok, 25, MAX_NEW)
    scored = [(r, t, score(t, r["gold"], n >= MAX_NEW)) for r, (t, n) in zip(rows, out)]

    for r, t, s in scored[:SHOW]:
        print(f"\n[idx {r['idx']}] gold={r['gold']}  reward={s['reward']:.1f}")
        print(t.split("\nUser:")[0].strip()[-350:])

    counts = {}
    for _, _, s in scored:
        key = f"{s['reward']:.1f}"
        counts[key] = counts.get(key, 0) + 1
    print(f"\nreward counts over {len(scored)}: {dict(sorted(counts.items()))}")
    print(f"correct: {sum(s['correct'] for *_, s in scored)}   formatted: {sum(s['format'] for *_, s in scored)}")


if __name__ == "__main__":
    main()
