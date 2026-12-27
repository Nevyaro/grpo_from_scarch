"""Paired comparison of two prediction files on the same questions.

  python -m eval.compare results/preds/base_test_fewshot.csv results/preds/grpo_test_fewshot.csv
"""
import sys

import pandas as pd

from eval.stats import paired_bootstrap_diff


def compare(path_a: str, path_b: str, column: str = "correct_strict") -> dict:
    a, b = pd.read_csv(path_a), pd.read_csv(path_b)
    key = "key" if "key" in a.columns else "idx"
    both = a[[key, column]].merge(b[[key, column]], on=key, suffixes=("_a", "_b"), validate="one_to_one")
    if not len(a) == len(b) == len(both):
        raise ValueError("the two files do not cover the same questions")
    d = paired_bootstrap_diff(both[column + "_b"], both[column + "_a"])
    return {"n": len(both), "a": float(both[column + "_a"].mean()), "b": float(both[column + "_b"].mean()), **d}


if __name__ == "__main__":
    r = compare(*sys.argv[1:])
    print(f"n={r['n']}  A {100 * r['a']:.1f}  B {100 * r['b']:.1f}  "
          f"B-A {100 * r['mean']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]")
