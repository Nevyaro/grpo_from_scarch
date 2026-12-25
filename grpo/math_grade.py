"""Grading for MATH-500, where answers are expressions (fractions, roots, intervals, ...), not just numbers.

Comparing LaTeX strings by hand is error-prone, so this uses Hugging Face's `math-verify` library,
which parses both sides and checks mathematical equality.

Same two views as GSM8K:
  strict  : the content of the first <answer>...</answer> block
  lenient : that block if present, else the last \\boxed{...}, else the last line. Diagnostic only.
"""
import re
from typing import Optional

from grpo.answers import extract_answer_block


def last_boxed(text: str) -> Optional[str]:
    """Content of the last \\boxed{...}, handling nested braces."""
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    depth, begin = 1, start + len("\\boxed{")
    for i in range(begin, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[begin:i]
    return None


def clean(ans: Optional[str]) -> Optional[str]:
    """Strip wrappers the model may add around the answer: $...$, \\(...\\), \\boxed{}, final period."""
    if ans is None:
        return None
    boxed = last_boxed(ans)
    if boxed is not None:
        ans = boxed
    ans = ans.strip().rstrip(".").strip()
    ans = re.sub(r"^(\$+|\\\(|\\\[)\s*|\s*(\$+|\\\)|\\\])$", "", ans).strip()
    return ans or None


def candidate_strict(completion: str) -> Optional[str]:
    return clean(extract_answer_block(completion))


def candidate_lenient(completion: str) -> Optional[str]:
    strict = candidate_strict(completion)
    if strict:
        return strict
    boxed = last_boxed(completion)
    if boxed is not None:
        return clean(boxed)
    lines = [l for l in completion.strip().splitlines() if l.strip()]
    if not lines:
        return None
    line = re.sub(r"</?(think|answer)>", " ", lines[-1])
    # "... the answer is X" or "... = X": keep what follows the last such marker
    parts = re.split(r"(?:\bis\b|\bare\b|=|:)", line)
    return clean(parts[-1])


def is_equal(gold: str, pred: Optional[str]) -> bool:
    if pred is None:
        return False
    from math_verify import parse, verify

    try:
        return bool(verify(parse(f"${gold}$"), parse(f"${pred}$")))
    except Exception:  # an unparseable model answer is a wrong answer, not a crash
        return False
