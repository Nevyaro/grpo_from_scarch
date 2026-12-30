"""Publish the saved training curves with Trackio. No GPU needed.

  python -m eval.publish_curves                      # local dashboard only
  python -m eval.publish_curves --space USER/NAME    # also copy to a public static Space
"""
import argparse
import json

import trackio

from grpo.data import REPO

PROJECT = "grpo-qwen-gsm8k"
SKIP = {"smoke", "overfit16"}
KEEP = ("loss", "reward", "correct", "format", "kl", "clip_frac", "entropy", "length", "grad_norm")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def metrics_by_step(run):
    steps = {}
    for row in read(run / "log.jsonl"):
        out = {f"train/{k}": row[k] for k in KEEP if k in row}
        if "completions/mean_length" in row:  # TRL's name for answer length
            out["train/length"] = row["completions/mean_length"]
        steps.setdefault(row["step"], {}).update(out)
    for row in read(run / "val.jsonl"):
        steps.setdefault(row["step"], {})["val/accuracy"] = 100 * row["acc"]
    return steps


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--space", help="Hugging Face Space to publish to, as USER/NAME")
    args = args.parse_args()
    runs = sorted(p for p in (REPO / "results" / "runs").iterdir()
                  if p.name not in SKIP and (p / "val.jsonl").exists())
    for run in runs:
        steps = metrics_by_step(run)
        trackio.init(project=PROJECT, name=run.name, auto_log_gpu=False, auto_log_cpu=False, capture_console=False)
        for step in sorted(steps):
            trackio.log(steps[step], step=step)
        trackio.finish()
        print(f"{run.name}: {len(steps)} steps")
    if args.space:
        print(trackio.sync(project=PROJECT, space_id=args.space, sdk="static"))


if __name__ == "__main__":
    main()
