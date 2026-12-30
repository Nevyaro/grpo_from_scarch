"""One-page Phase 6 table and plot, built only from the saved predictions (no GPU).

  python -m eval.phase6_report
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval.compare import compare
from grpo.data import REPO

PREDS = REPO / "results" / "preds"
TESTS = [("GSM8K test", "test_fewshot"), ("MATH-500", "math500_fewshot"), ("IFEval", "ifeval")]
MODELS = [("Base", "base", "#257de0"), ("SFT (human solutions)", "sft", "#f47230"),
          ("SFT (own correct answers)", "sftrs", "#00b894"), ("GRPO", "grpo", "#f2a600")]


def score(model, suffix):
    s = json.loads((PREDS / f"{model}_{suffix}.summary.json").read_text())
    return 100 * s["acc_strict"], *(100 * x for x in s["ci_strict"])


def diff(a, b, suffix):
    r = compare(PREDS / f"{a}_{suffix}.csv", PREDS / f"{b}_{suffix}.csv")
    verdict = "B better" if r["lo"] > 0 else "B worse" if r["hi"] < 0 else "not clear"
    return f"{100 * r['mean']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] | {verdict}"


def main():
    lines = ["# Phase 6 results", "",
             "Greedy decoding, strict accuracy in %, 95% bootstrap intervals. Settings and checkpoints were chosen on validation.",
             "", "| model | " + " | ".join(t for t, _ in TESTS) + " |", "|---|---|---|---|"]
    for name, key, _ in MODELS:
        cells = ["{:.1f} [{:.1f}, {:.1f}]".format(*score(key, s)) for _, s in TESTS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired differences (10,000 resamples of the test questions)", "",
              "| test set | A to B | B minus A, 95% CI | verdict |", "|---|---|---|---|"]
    for title, suffix in TESTS:
        for a, b, label in [("base", "grpo", "Base to GRPO"), ("sftrs", "grpo", "SFT (own) to GRPO"),
                            ("base", "sftrs", "Base to SFT (own)")]:
            lines.append(f"| {title} | {label} | {diff(a, b, suffix)} |")
    lines += ["", "## Notes", "",
              "- SFT (own correct answers) is the roadmap baseline. It is matched to GRPO by **answers generated**: the same 1200 questions, 8 samples each (9600).",
              "- SFT (human solutions) is an additional baseline, run before the planned one.",
              "- The SFT (own) run was added after the first GRPO test results had been seen. GRPO was already frozen and was not changed.",
              "- Each model in this table is one training run. Seed-to-seed spread was studied later, in phase3_final.md.",
              "- A closed session lost the first SFT (own) models. The learning rate already chosen on validation (5e-5) was retrained. "
              "Validation best in the lost runs, from the printed log: 77.8 (5e-5), 76.8 (2e-5).",
              "- Contamination (13-word overlap with train): 11 training questions dropped. 3 of 1319 GSM8K test questions overlap "
              "and were kept; they can move a score by at most 0.2 points. MATH-500 and IFEval: none.",
              "- lm-evaluation-harness, first 400 GSM8K test questions: base 60.8, GRPO 66.0. Our evaluator on the same questions: "
              "67.5 and 76.5. lm-eval uses its own prompt and answer parsing, not the few-shot prompt used here.", ""]
    (REPO / "results" / "phase6.md").write_text("\n".join(lines))

    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    width = 0.2
    for i, (name, key, color) in enumerate(MODELS):
        for j, (_, suffix) in enumerate(TESTS):
            v, lo, hi = score(key, suffix)
            x = j + (i - 1.5) * width
            ax.bar(x, v, width - 0.02, color=color, label=name if j == 0 else None)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color="#666666", capsize=3, linewidth=1)
            ax.text(x, hi + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color="#191919")
    ax.set_xticks(range(len(TESTS)), [t for t, _ in TESTS])
    ax.set_ylim(0, 85)
    ax.set_ylabel("strict accuracy (%), 95% interval")
    ax.set_title("Qwen2.5-1.5B test results", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(REPO / "results" / "phase6.png")


if __name__ == "__main__":
    main()
