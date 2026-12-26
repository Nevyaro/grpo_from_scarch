"""The reward: a program that scores one completion. Used by the training loop.

  correctness : 1.0 if the number inside <answer> equals the gold answer, else 0.0
  format      : +0.1 if there is exactly one <think> block then exactly one <answer> block

It reuses grpo/answers.py, the same code the evaluator uses, so "correct" means the same thing
in training and in the reported scores. No length penalty (DECISIONS.md D12).
"""
from grpo.answers import extract_strict, has_format, is_correct, numbers_in, truncate_completion

CORRECT_REWARD = 1.0
FORMAT_BONUS = 0.1


def score(completion: str, gold: float, hit_token_limit: bool = False) -> dict:
    """`hit_token_limit`: the model used all its tokens. If it never closed </answer>, it gets 0."""
    text = truncate_completion(completion)
    unfinished = hit_token_limit and "</answer>" not in text
    correct = not unfinished and is_correct(extract_strict(text), gold)
    formatted = not unfinished and has_format(text)
    reward = CORRECT_REWARD * correct + FORMAT_BONUS * formatted
    return {"reward": float(reward), "correct": bool(correct), "format": bool(formatted)}


def reward(completion: str, gold: float, hit_token_limit: bool = False) -> float:
    return score(completion, gold, hit_token_limit)["reward"]


def weak_score(completion: str, gold: float, hit_token_limit: bool = False) -> dict:
    """DELIBERATELY WEAK, for the Phase 5 demonstration only. Never use it for a real run.

    Pays 1.0 if the gold number appears ANYWHERE in the completion, so writing many numbers
    can earn reward without answering. "correct" and "format" stay the strict ones, so the
    training log shows the gap between what is paid for and what we actually want.
    """
    true = score(completion, gold, hit_token_limit)
    found = any(is_correct(n, gold) for n in numbers_in(truncate_completion(completion)))
    return {"reward": float(found), "correct": true["correct"], "format": true["format"]}


SCORERS = {"strict": score, "gold_anywhere": weak_score}
