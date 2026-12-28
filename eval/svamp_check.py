"""Do GSM8K training questions share 13-word sequences with SVAMP? (CPU only)

  python -m eval.svamp_check
"""
import json

from eval.contamination import N, build_index, check
from grpo.data import REPO, load_gsm8k, load_svamp


def main():
    grams, exact = build_index(load_gsm8k("train"))
    report = check([r["question"] for r in load_svamp()], grams, exact)
    (REPO / "results" / "svamp_overlap.json").write_text(json.dumps({"n_words": N, **report}, indent=1))
    print(f"SVAMP overlap with GSM8K train: {report['n_overlapping']} of {report['n_test']}")


if __name__ == "__main__":
    main()
