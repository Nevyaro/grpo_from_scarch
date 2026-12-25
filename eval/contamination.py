"""Overlap check: do training questions share 13-word sequences with any test set?

  python -m eval.contamination          (CPU only, about a few seconds after downloads)

Writes results/contamination.json. Its `train_idx_to_drop` lists training questions to leave out of training.
Test sets are never edited, so scores stay comparable.

Limit: this compares OUR training data with the test sets. It cannot tell what Qwen saw in pretraining.
"""
import json
import re

from grpo.data import REPO, load_gsm8k
from grpo.prompt import FEWSHOT_EXAMPLES

N = 13


def words(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(text: str, n: int = N) -> set:
    w = words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def build_index(train_rows: list) -> tuple:
    """(n-gram -> train ids, whole normalised question -> train ids)"""
    grams, exact = {}, {}
    for r in train_rows:
        exact.setdefault(" ".join(words(r["question"])), set()).add(r["idx"])
        for g in ngrams(r["question"]):
            grams.setdefault(g, set()).add(r["idx"])
    return grams, exact


def check(test_questions: list, grams: dict, exact: dict) -> dict:
    hits, too_short = [], 0
    for i, q in enumerate(test_questions):
        found = set(exact.get(" ".join(words(q)), ()))  # catches identical SHORT questions too
        gs = ngrams(q)
        too_short += not gs
        for g in gs:
            found |= grams.get(g, set())
        if found:
            hits.append({"test_i": i, "train_idx": sorted(found), "test_question": q})
    return {"n_test": len(test_questions), "n_overlapping": len(hits), "n_shorter_than_13_words": int(too_short), "hits": hits}


def main():
    from datasets import load_dataset

    train = load_gsm8k("train")
    sets = {
        "gsm8k_val": [r["question"] for r in load_gsm8k("val")],
        "gsm8k_test": [r["question"] for r in load_gsm8k("test")],
        "math500": [ex["problem"] for ex in load_dataset("HuggingFaceH4/MATH-500", split="test")],
        "ifeval": [ex["prompt"] for ex in load_dataset("google/IFEval", split="train")],
        "fewshot_examples": [q for q, _, _ in FEWSHOT_EXAMPLES],
    }
    grams, exact = build_index(train)
    report = {name: check(qs, grams, exact) for name, qs in sets.items()}
    # fewshot examples also must not appear in any test set
    f_grams, f_exact = build_index([{"idx": i, "question": q} for i, q in enumerate(sets["fewshot_examples"])])
    for name in ("gsm8k_test", "math500", "ifeval"):
        report[f"fewshot_vs_{name}"] = check(sets[name], f_grams, f_exact)

    drop = sorted({i for name in ("gsm8k_val", "gsm8k_test", "math500", "ifeval") for h in report[name]["hits"] for i in h["train_idx"]})
    out = REPO / "results" / "contamination.json"
    out.write_text(json.dumps({"n_words": N, "n_train": len(train), "train_idx_to_drop": drop, "sets": report}, indent=1))

    print(f"\n{'set':24} {'size':>6} {'overlap':>8} {'short':>6}")
    for name, r in report.items():
        print(f"{name:24} {r['n_test']:>6} {r['n_overlapping']:>8} {r['n_shorter_than_13_words']:>6}")
    print(f"\ntraining questions to drop: {len(drop)} of {len(train)}  {drop[:20]}")
    for name, r in report.items():
        for h in r["hits"][:3]:
            print(f"\n[{name}] TEST : {h['test_question'][:250]}")
            print(f"[{name}] TRAIN: idx {h['train_idx'][:5]}")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
