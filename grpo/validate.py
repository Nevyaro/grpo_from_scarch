"""Greedy accuracy on the validation questions, scored by the same code as the baseline evaluator."""
import pandas as pd

from eval.gsm8k_eval import generate_all, score_one
from eval.stats import paired_bootstrap_diff
from grpo.data import REPO
from grpo.prompt import build_fewshot_prompt

BASELINE = REPO / "results" / "preds" / "base_val_fewshot.csv"


def validate(model, tok, rows, batch_size=32, max_new_tokens=400, baseline_csv=BASELINE):
    """Returns (summary, per-question DataFrame). Compares with the base model question by question."""
    model.eval()
    out = generate_all([build_fewshot_prompt(r["question"]) for r in rows], model, tok, batch_size, max_new_tokens)
    df = pd.DataFrame([score_one(r, t, n, max_new_tokens) for r, (t, n) in zip(rows, out)])
    summary = {"n": len(df), "acc": float(df["correct_strict"].mean()), "format": float(df["has_format"].mean())}
    if baseline_csv and baseline_csv.exists():
        base = pd.read_csv(baseline_csv)[["idx", "correct_strict"]]
        both = df[["idx", "correct_strict"]].merge(base, on="idx", suffixes=("", "_base"))
        if len(both) == len(df):
            d = paired_bootstrap_diff(both["correct_strict"], both["correct_strict_base"])
            summary.update(base_acc=float(both["correct_strict_base"].mean()), diff=d["mean"], diff_lo=d["lo"], diff_hi=d["hi"])
    return summary, df
