import pytest

from grpo.answers import (
    extract_lenient,
    extract_strict,
    has_format,
    is_correct,
    numbers_in,
    truncate_completion,
)


def ans(x):
    return f"<think> some reasoning </think> <answer> {x} </answer>"


@pytest.mark.parametrize(
    "written, gold",
    [
        ("22", 22),
        ("1,000", 1000),
        ("1000.0", 1000),
        ("1,234,567", 1234567),
        ("$18", 18),
        ("18 dollars", 18),
        ("18.", 18),
        ("25%", 25),
        ("3/4", 0.75),
        ("0.75", 0.75),
        ("-5", -5),
        ("\u22125", -5),  # unicode minus sign
        ("  7  ", 7),
        (".5", 0.5),
    ],
)
def test_strict_reads_these_as_correct(written, gold):
    assert is_correct(extract_strict(ans(written)), gold)


@pytest.mark.parametrize("written", ["", "five", "5 + 3", "12 and 14", "1/0"])
def test_strict_gives_no_answer_for(written):
    assert extract_strict(ans(written)) is None


def test_wrong_number_is_wrong():
    assert not is_correct(extract_strict(ans("23")), 22)


def test_no_answer_tag_means_no_strict_answer():
    assert extract_strict("<think> the answer is 22 </think>") is None


def test_number_only_inside_think_is_lenient_not_strict():
    text = "<think> so the total is 22 </think>"
    assert extract_strict(text) is None
    assert extract_lenient(text) == 22


def test_first_answer_block_wins():
    text = "<answer> 3 </answer> <answer> 4 </answer>"
    assert extract_strict(text) == 3


def test_unclosed_answer_tag_is_not_an_answer():
    assert extract_strict("<think> x </think> <answer> 22") is None


def test_echoed_template_is_empty_not_a_number():
    assert extract_strict("<think> </think> <answer> </answer>") is None


def test_numbers_in_keeps_order():
    assert numbers_in("I paid $1,200 then 3/4 of 8 and -2.5") == [1200, 0.75, 8, -2.5]


def test_is_correct_handles_none():
    assert is_correct(None, 5) is False


def test_has_format():
    assert has_format(ans("22"))
    assert has_format("\n  " + ans("22") + "\n")
    assert not has_format("<answer> 22 </answer> <think> x </think>")  # wrong order
    assert not has_format("<think> x </think> <answer> 1 </answer> <answer> 2 </answer>")  # two answers
    assert not has_format("<think> x </think>")
    assert not has_format("Sure! " + ans("22"))  # text before the think block


def test_truncate_after_first_answer():
    text = ans("22") + "\n\nUser: next question\nAssistant: <think> a </think> <answer> 9 </answer>"
    assert truncate_completion(text) == ans("22")


def test_truncate_invented_user_turn_without_answer():
    assert truncate_completion("<think> hmm 4 \nUser: what next?") == "<think> hmm 4"
