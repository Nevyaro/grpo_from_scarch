"""Side-by-side GSM8K test answers, base vs GRPO, picked by a fixed rule (no hand-picking).

  python -m eval.examples

In each group the questions with the lowest test index are taken. Needs only the saved predictions.
"""
import pandas as pd

from grpo.data import REPO

GROUPS = [("GRPO right, base wrong", False, True, 4), ("GRPO wrong, base right", True, False, 2),
          ("Both wrong", False, False, 2), ("Both right", True, True, 2)]


def block(text):
    return "```text\n" + str(text).strip().replace("```", "'''") + "\n```"


def main():
    preds = REPO / "results" / "preds"
    m = pd.read_csv(preds / "base_test_fewshot.csv").merge(
        pd.read_csv(preds / "grpo_test_fewshot.csv"), on="idx", suffixes=("_base", "_grpo"))
    lines = ["# Side by side: base model and GRPO model on GSM8K test", "",
             "Both use the same few-shot prompt and greedy decoding. Ten questions: in each group, the lowest test indices.",
             "The groups are **not** in their real proportions. Over all 1319 test questions:", "",
             "| group | questions |", "|---|---|"]
    masks = [(m.correct_strict_base == b) & (m.correct_strict_grpo == g) for _, b, g, _ in GROUPS]
    lines += [f"| {name} | {int(mask.sum())} |" for (name, *_), mask in zip(GROUPS, masks)]
    for (name, _, _, n), mask in zip(GROUPS, masks):
        for r in m[mask].sort_values("idx").head(n).itertuples():
            lines += ["", f"## {name} (test question {r.idx})", "", r.question_base, "",
                      f"Correct answer: **{r.gold_base:g}**", "", "Base:", "", block(r.completion_base), "",
                      "GRPO:", "", block(r.completion_grpo)]
    (REPO / "results" / "examples.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
