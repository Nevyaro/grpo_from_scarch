import pytest

pytest.importorskip("math_verify")

from grpo.math_grade import candidate_lenient, candidate_strict, is_equal, last_boxed


def ans(x):
    return f"<think> work </think> <answer> {x} </answer>"


@pytest.mark.parametrize("gold, written", [
    (r"\frac{3}{4}", "0.75"),
    (r"\frac{3}{4}", r"$\frac{3}{4}$"),
    (r"\frac{1}{2}", "1/2"),
    (r"2\sqrt{2}", r"\sqrt{8}"),
    ("42", r"\boxed{42}."),
    ("1000", "1,000"),
    (r"90^\circ", "90"),
    (r"(3, \frac{\pi}{2})", r"(3, \frac{\pi}{2})"),
])
def test_equal_answers(gold, written):
    assert is_equal(gold, candidate_strict(ans(written)))


@pytest.mark.parametrize("gold, written", [
    (r"\frac{3}{4}", "0.7"),
    ("42", "43"),
    (r"(3, 4)", r"(4, 3)"),
    ("5", "five apples or so"),
    ("5", ""),
])
def test_wrong_answers(gold, written):
    assert not is_equal(gold, candidate_strict(ans(written)))


def test_nested_boxed():
    assert last_boxed(r"so \boxed{\frac{1}{\sqrt{2}}} done") == r"\frac{1}{\sqrt{2}}"


def test_lenient_falls_back_to_boxed_then_last_line():
    assert candidate_lenient(r"thus \boxed{7}") == "7"
    assert candidate_lenient("work\nSo the answer is 12.") == "12"
    assert candidate_strict(r"thus \boxed{7}") is None
