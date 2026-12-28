"""Send the saved training logs to Weights & Biases. No GPU needed.

  pip install wandb
  wandb login            (paste the key in the terminal only)
  python eval/wandb_upload.py
"""
import json
from pathlib import Path

import wandb

RUNS = Path(__file__).resolve().parents[1] / "results" / "runs"
NAMES = {"main": "grpo-strict-lr2e-5", "main_lr5e5": "grpo-strict-lr5e-5 (chosen)",
         "weak_reward": "weak-reward-demo (flawed on purpose)"}


def read(path):
    return [json.loads(line) for line in open(path)] if path.exists() else []


def main():
    for folder, name in NAMES.items():
        config = json.loads((RUNS / folder / "config.json").read_text())
        points = {}
        for row in read(RUNS / folder / "log.jsonl"):
            points.setdefault(row["step"], {}).update(
                {f"train/{k}": v for k, v in row.items() if k != "step"})
        for row in read(RUNS / folder / "val.jsonl"):
            points.setdefault(row["step"], {}).update(
                {"val/accuracy": 100 * row["acc"], "val/format": 100 * row["format"]})
        run = wandb.init(project="grpo-gsm8k", name=name, config=config)
        for step in sorted(points):
            run.log(points[step], step=step)
        run.finish()
        print(f"{name}: {len(points)} steps sent")


if __name__ == "__main__":
    main()
