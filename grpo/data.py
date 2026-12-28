"""GSM8K loading and the frozen train / validation split.

  train      = GSM8K train minus the 500 validation questions   (used for training)
  val        = 500 questions held out from GSM8K train          (used for tuning decisions)
  test       = GSM8K test                                       (final numbers only)

The split is decided once, from a fixed seed, and saved to data/splits.json.
Commit that file. Never regenerate it after the first training run.
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SPLITS_PATH = REPO / "data" / "splits.json"
SPLIT_SEED = 1234
N_VAL = 500


def parse_gold(answer_field: str) -> float:
    """GSM8K answers end with '#### 1,234'. The number after #### is the gold answer."""
    final = answer_field.split("####")[-1].strip().replace(",", "")
    return float(final)


def make_split_indices(n_train: int, n_val: int = N_VAL, seed: int = SPLIT_SEED):
    perm = np.random.RandomState(seed).permutation(n_train)
    val = sorted(int(i) for i in perm[:n_val])
    train = sorted(int(i) for i in perm[n_val:])
    return train, val


def get_splits(n_train: int, path: Path = SPLITS_PATH):
    """Load the frozen split if it exists, otherwise create and save it."""
    if path.exists():
        saved = json.loads(path.read_text())
        if len(saved["train"]) + len(saved["val"]) != n_train:
            raise ValueError(
                f"{path} was made for {len(saved['train']) + len(saved['val'])} questions "
                f"but the dataset has {n_train}. Do not silently regenerate; investigate."
            )
        return saved["train"], saved["val"]
    train, val = make_split_indices(n_train)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": SPLIT_SEED, "train": train, "val": val}))
    print(f"[data] wrote {path} (commit this file)")
    return train, val


def load_gsm8k(split: str):
    """split: 'train' | 'val' | 'test'. Returns a list of dicts: idx, question, gold, raw_answer.
    `idx` is the row number inside the original HF split ('train' for train and val)."""
    from datasets import load_dataset  # imported here so tests do not need the library

    if split not in ("train", "val", "test"):
        raise ValueError(split)
    ds = load_dataset("openai/gsm8k", "main")
    print(f"[data] HF sizes: train={len(ds['train'])}  test={len(ds['test'])}")
    if split == "test":
        src, idxs = ds["test"], range(len(ds["test"]))
    else:
        train_idx, val_idx = get_splits(len(ds["train"]))
        src, idxs = ds["train"], (val_idx if split == "val" else train_idx)
    rows = []
    for i in idxs:
        ex = src[int(i)]
        rows.append(
            {
                "idx": int(i),
                "question": ex["question"],
                "gold": parse_gold(ex["answer"]),
                "raw_answer": ex["answer"],
            }
        )
    print(f"[data] split={split}: {len(rows)} questions")
    return rows


def load_svamp(path: Path = REPO / "data" / "svamp.json"):
    """SVAMP, 1000 word problems (github.com/arkilpatel/SVAMP, MIT, see data/SVAMP_LICENSE).
    V2's unseen test set: never used to choose a setting. Body and question are joined by one fixed rule."""
    rows = []
    for ex in json.loads(path.read_text()):
        body = ex["Body"].strip()
        if not body.endswith((".", "?", "!", ",")):
            body += "."
        rows.append({"idx": int(ex["ID"].split("-")[1]), "question": f"{body} {ex['Question'].strip()}",
                     "gold": float(ex["Answer"])})
    print(f"[data] split=svamp: {len(rows)} questions")
    return rows
