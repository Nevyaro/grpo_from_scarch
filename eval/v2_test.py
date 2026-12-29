"""V2 Phase 4: the final test of the three E8 seeds (DECISIONS.md D26).

  python -m eval.v2_test run 0     score seed 0 on the four test sets (also 1 and 2)
  python -m eval.v2_test table     compare with base and V1, write results/v2_final.md

Each adapter is its seed's best validation checkpoint and must reproduce that score on validation
before any test set is touched. Finished outputs are kept on Hugging Face and not scored again.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, snapshot_download

from eval.stats import paired_bootstrap_diff
from grpo.backup import _token
from grpo.data import REPO

SEEDS = ["e8_dropuniform", "e8_dropuniform_seed1", "e8_dropuniform_seed2"]
PREDS = REPO / "results" / "preds"
#        title                  output suffix      module               extra arguments
TESTS = [("SVAMP", "svamp", "eval.gsm8k_eval", ["--split", "svamp", "--prompt", "fewshot"]),
         ("GSM8K test (second look)", "test_fewshot", "eval.gsm8k_eval", ["--split", "test", "--prompt", "fewshot"]),
         ("MATH-500", "math500_fewshot", "eval.math500_eval", []),
         ("IFEval", "ifeval", "eval.ifeval_eval", [])]
V1 = {"svamp": "v1_svamp", "test_fewshot": "grpo_test_fewshot", "math500_fewshot": "grpo_math500_fewshot",
      "ifeval": "grpo_ifeval"}


def repo_name():
    return HfApi(token=_token()).whoami()["name"] + "/grpo-v2-backup"


def fetch(pattern):
    return Path(snapshot_download(repo_name(), allow_patterns=[pattern], token=_token()))


def upload(f, tries=5):
    """Two GPUs write to one repo and can collide; wait a little and send again."""
    for attempt in range(1, tries + 1):
        try:
            return HfApi(token=_token()).upload_file(path_or_fileobj=str(PREDS / f), path_in_repo=f"v2_test/{f}",
                                                     repo_id=repo_name())
        except Exception:
            if attempt == tries:
                raise
            time.sleep(10 * attempt)


def evaluate(name, module, extra, adapter):
    """Score once. The two output files are stored on Hugging Face so a lost session costs nothing."""
    files = [f"{name}.csv", f"{name}.summary.json"]
    saved = fetch("v2_test/*") / "v2_test"
    PREDS.mkdir(parents=True, exist_ok=True)
    if all((saved / f).exists() for f in files):
        for f in files:
            (PREDS / f).write_bytes((saved / f).read_bytes())
        print(f"[v2] {name}: already scored", flush=True)
    else:
        subprocess.run([sys.executable, "-m", module, *extra, "--adapter", adapter, "--run-name", name, "--show", "0"],
                       check=True, cwd=REPO)
        for f in files:
            upload(f)
    return json.loads((PREDS / files[1]).read_text())


def run(seed: int):
    import lm_eval.tasks.ifeval.utils  # noqa: F401  fail now, not after an hour of GPU time

    name = SEEDS[seed]
    root = fetch(f"{name}/*") / name
    adapter = root / "ckpt" / "best"
    assert (adapter / "adapter_config.json").exists(), f"no best adapter for {name}"
    val = [json.loads(line) for line in (root / "results" / "val.jsonl").read_text().splitlines()]
    best = max((v for v in val if v["step"] > 0), key=lambda v: v["acc"])

    got = evaluate(f"v2_seed{seed}_valcheck", "eval.gsm8k_eval", ["--split", "val", "--prompt", "fewshot"],
                   str(adapter))["acc_strict"]
    print(f"[v2] seed {seed}: validation {100 * got:.1f}, expected {100 * best['acc']:.1f} (step {best['step']})")
    if abs(got - best["acc"]) > 0.01:
        sys.exit(f"[v2] STOP: seed {seed} does not reproduce. Test sets not touched. Send this output.")
    for _, suffix, module, extra in TESTS:
        evaluate(f"v2_seed{seed}_{suffix}", module, extra, str(adapter))


def answers(name):
    df = pd.read_csv(PREDS / f"{name}.csv")
    key = "key" if "key" in df.columns else "idx"
    return df.set_index(key)["correct_strict"].astype(float).sort_index()


def diff(a, b):
    assert list(a.index) == list(b.index), "question sets differ"
    d = paired_bootstrap_diff(a, b)
    return f"{100 * d['mean']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]"


def table():
    saved = fetch("v2_test/*") / "v2_test"
    for f in saved.iterdir():
        (PREDS / f.name).write_bytes(f.read_bytes())
    lines = ["# V2 final test (greedy; V2 = mean of three E8 seeds)", "",
             "| Test set | Base | V1 | V2 seeds | V2 mean | V2 minus base | V2 minus V1 |",
             "|---|---|---|---|---|---|---|"]
    for title, suffix, _, _ in TESTS:
        base, v1 = answers(f"base_{suffix}"), answers(V1[suffix])
        seeds = [answers(f"v2_seed{i}_{suffix}") for i in range(3)]
        assert all(list(s.index) == list(base.index) for s in seeds), "question sets differ"
        v2 = sum(seeds) / 3
        lines.append(f"| {title} | {100 * base.mean():.1f} | {100 * v1.mean():.1f} | "
                     + ", ".join(f"{100 * s.mean():.1f}" for s in seeds)
                     + f" | {100 * v2.mean():.1f} | {diff(v2, base)} | {diff(v2, v1)} |")
    lines += ["", "Paired bootstrap over questions, 95%, percentage points; seed-to-seed variation is not "
              "included. GSM8K test was already used for V1, so it is a second look. V1 is one seed."]
    text = "\n".join(lines) + "\n"
    (REPO / "results" / "v2_final.md").write_text(text)
    print(text)


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else table()
