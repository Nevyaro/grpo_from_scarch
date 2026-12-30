"""V2 table and plot, built only from files in results/ (no GPU).

  python -m eval.v2_report
"""
import json
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from eval.stats import paired_bootstrap_diff
from grpo.data import REPO

PREDS, RUNS = REPO / "results" / "preds", REPO / "results" / "runs"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#a5a49f"
SEEDS = (0, 1, 2)
REF = ["main_lr5e5", "main_lr5e5_seed1", "main_lr5e5_seed2"]
E8 = ["e8_dropuniform", "e8_dropuniform_seed1", "e8_dropuniform_seed2"]
STEPS = (50, 100, 150, 200, 250, 300)
#        title                  suffix             V1 predictions
TESTS = [("SVAMP", "svamp", "v1_svamp"), ("GSM8K test", "test_fewshot", "grpo_test_fewshot"),
         ("MATH-500", "math500_fewshot", "grpo_math500_fewshot"), ("IFEval", "ifeval", "grpo_ifeval")]


def answers(name):
    df = pd.read_csv(PREDS / f"{name}.csv")
    key = "key" if "key" in df.columns else "idx"
    return df.set_index(key)["correct_strict"].astype(float).sort_index()


def diff(a, b):
    assert list(a.index) == list(b.index), "question sets differ"
    d = paired_bootstrap_diff(a, b)
    return f"{100 * d['mean']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]"


def val(run):
    lines = (RUNS / run / "val.jsonl").read_text().splitlines()
    return {v["step"]: 100 * v["acc"] for v in map(json.loads, lines)}


def log(run):
    return [json.loads(line) for line in (RUNS / run / "log.jsonl").read_text().splitlines()]


def main():
    lines = ["# V2 results", "",
             "Built by `python -m eval.v2_report` from the files in this folder. Greedy decoding, strict accuracy in %.", "",
             "## Test sets", "",
             "| Test set | Base | V1 | V2 (mean of 3 seeds) | V2 seeds | V2 minus V1, 95% CI |", "|---|---|---|---|---|---|"]
    bars = []
    for title, suffix, v1_name in TESTS:
        base, v1 = answers(f"base_{suffix}"), answers(v1_name)
        seeds = [answers(f"v2_seed{i}_{suffix}") for i in SEEDS]
        v2 = sum(seeds) / 3
        bars.append((title, 100 * base.mean(), 100 * v1.mean(), 100 * v2.mean()))
        lines.append(f"| {title} | {bars[-1][1]:.1f} | {bars[-1][2]:.1f} | {bars[-1][3]:.1f} | "
                     + ", ".join(f"{100 * s.mean():.1f}" for s in seeds) + f" | {diff(v2, v1)} |")

    lines += ["", "V2 is the drop-uniform setting (E8). The GSM8K test set had been used for V1, so V2 is a second look. "
              "V1 is one seed. Intervals are over questions and leave out seed-to-seed variation.",
              "", "## Validation: reference against drop-uniform, three seeds each", "",
              "| | Reference | Drop-uniform |", "|---|---|---|"]
    for label, pick in (("Best checkpoint", lambda r: max(val(r)[s] for s in STEPS)), ("Step 300", lambda r: val(r)[300])):
        cells = [[pick(r) for r in group] for group in (REF, E8)]
        lines.append(f"| {label}, mean (standard deviation) | "
                     + " | ".join(f"{mean(c):.1f} ({stdev(c):.1f})" for c in cells) + " |")
    for label, group in (("Questions generated per run", (REF, E8)),):
        cells = [mean(sum(x.get("questions_generated", 4) for x in log(r)) for r in g) for g in group]
        lines.append(f"| {label} | " + " | ".join(f"{c:.0f}" for c in cells) + " |")
    hours = [mean(sum(x["seconds"] for x in log(r)) / 3600 for r in g) for g in (REF, E8)]
    lines.append(f"| Training-step hours per run | {hours[0]:.1f} | {hours[1]:.1f} |")

    trl_hours = sum(x.get("step_time", 0) for x in log("trl_ref")) / 3600
    ours, trl = val("main_lr5e5"), val("trl_ref")
    lines += ["", "## Against TRL 1.21.0 (same settings, seed 0)", "",
              "| Step | " + " | ".join(map(str, STEPS)) + " |", "|---" * 7 + "|",
              "| Our loop | " + " | ".join(f"{ours[s]:.1f}" for s in STEPS) + " |",
              "| TRL | " + " | ".join(f"{trl[s]:.1f}" for s in STEPS) + " |", "",
              f"Logged step time: our loop {sum(x['seconds'] for x in log('main_lr5e5')) / 3600:.1f} h, TRL {trl_hours:.1f} h "
              "(different sessions, not a controlled speed test). Known difference: TRL divides by the sample "
              "standard deviation of a group, ours by the population one.",
              "", "## Where each number comes from", "",
              "- Test scores: `preds/v2_seed*_*.csv`, `preds/base_*.csv`, `preds/grpo_*.csv`, `preds/v1_svamp.csv`",
              "- Validation, hours, questions: `runs/<run>/val.jsonl` and `log.jsonl`",
              "- Screening of all changes: [`ablations.md`](ablations.md); seeds and TRL: [`phase3_final.md`](phase3_final.md)",
              "", "![V1 and V2](v2.png)", ""]
    (REPO / "results" / "v2.md").write_text("\n".join(lines))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160, gridspec_kw={"width_ratios": [1.15, 1]})
    for i, (name, color) in enumerate((("Base", GRAY), ("V1", BLUE), ("V2 (3-seed mean)", ORANGE))):
        xs = [j + (i - 1) * 0.27 for j in range(len(bars))]
        drawn = left.bar(xs, [b[i + 1] for b in bars], 0.25, color=color, label=name)
        left.bar_label(drawn, fmt="%.1f", fontsize=8, padding=2)
    left.set_xticks(range(len(bars)), [b[0] for b in bars])
    left.set_ylim(0, 92)
    left.set_ylabel("strict accuracy (%)")
    left.set_title("Test sets: V2 did not beat V1", loc="left")
    left.legend(frameon=False, ncols=3, loc="upper right", fontsize=8)
    for group, color, name in ((REF, BLUE, "Reference (V1 setting)"), (E8, ORANGE, "Drop-uniform (V2)")):
        curves = [[val(r)[s] for s in STEPS] for r in group]
        for c in curves:
            right.plot(STEPS, c, color=color, alpha=0.25, lw=1)
        right.plot(STEPS, [mean(x) for x in zip(*curves)], color=color, lw=2.2, marker="o", ms=4, label=name + ", mean")
    right.plot(STEPS, [trl[s] for s in STEPS], color=AQUA, lw=1.8, ls="--", marker="s", ms=4, label="TRL, reference setting, 1 seed")
    right.set_ylim(74, 90)
    right.set_xlabel("training step")
    right.set_ylabel("validation accuracy (%)")
    right.set_title("Validation: drop-uniform looked better", loc="left")
    right.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(REPO / "results" / "v2.png")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
