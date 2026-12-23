"""Pull the final number out of a model completion, and compare it with the gold answer.

This file is shared on purpose: the evaluator uses it now, and the reward function
in Phase 2 will use the SAME code, so "correct" means the same thing everywhere.

Two ways to read a completion:
  strict  : the completion must contain <answer> ... </answer>, and inside it there
            must be exactly ONE number. This is the number that counts.
  lenient : the last number anywhere in the text. Diagnostic only. It tells us whether
            a wrong strict score is a FORMAT failure (model knew the answer but did not
            write the tags) or a MATH failure.
"""
import re
from typing import Optional

# integer, decimal (.5 or 0.5), optionally followed by /denominator (3/4)
_NUM = re.compile(r"-?(?:\d+\.\d+|\.\d+|\d+)(?:\s*/\s*\d+(?:\.\d+)?)?")
_COMMA_IN_NUMBER = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_FORMAT = re.compile(r"<think>.*?</think>\s*<answer>.*?</answer>", re.DOTALL)
_ANSWER_BLOCK = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _to_number(token: str) -> Optional[float]:
    token = token.replace(" ", "")
    if "/" in token:
        top, bottom = token.split("/")
        bottom_val = float(bottom)
        if bottom_val == 0:
            return None
        return float(top) / bottom_val
    return float(token)


def numbers_in(text: str) -> list:
    """All numbers in `text`, in order. Handles 1,000  $18  25%  3/4  -5  (unicode minus too)."""
    text = text.replace("\u2212", "-")  # the "−" minus sign
    text = _COMMA_IN_NUMBER.sub("", text)
    values = [_to_number(m.group()) for m in _NUM.finditer(text)]
    return [v for v in values if v is not None]


def extract_answer_block(completion: str) -> Optional[str]:
    """Text inside the FIRST complete <answer>...</answer>, or None."""
    m = _ANSWER_BLOCK.search(completion)
    return m.group(1) if m else None


def extract_strict(completion: str) -> Optional[float]:
    block = extract_answer_block(completion)
    if block is None:
        return None
    nums = numbers_in(block)
    return nums[0] if len(nums) == 1 else None  # "5 + 3" or "" -> None, on purpose


def extract_lenient(completion: str) -> Optional[float]:
    nums = numbers_in(completion)
    return nums[-1] if nums else None


def is_correct(pred: Optional[float], gold: float, tol: float = 1e-6) -> bool:
    if pred is None:
        return False
    return bool(abs(pred - gold) <= tol * max(1.0, abs(gold)))


def has_format(completion: str) -> bool:
    """Exactly one <think> block followed by exactly one <answer> block, nothing else."""
    t = completion.strip()
    counts_ok = (
        t.count("<think>") == 1
        and t.count("</think>") == 1
        and t.count("<answer>") == 1
        and t.count("</answer>") == 1
    )
    return counts_ok and _FORMAT.fullmatch(t) is not None


def truncate_completion(text: str) -> str:
    """The base model keeps talking after its answer. Keep only what it meant as its answer:
    cut right after the first </answer>, and cut off any invented next 'User:' turn."""
    end = text.find("</answer>")
    if end != -1:
        text = text[: end + len("</answer>")]
    cut = text.find("\nUser:")
    if cut != -1:
        text = text[:cut]
    return text.strip()
