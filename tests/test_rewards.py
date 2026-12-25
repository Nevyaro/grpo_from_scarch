import pytest

from grpo.rewards import reward


def a(x, think="work"):
    return f"<think> {think} </think> <answer> {x} </answer>"


CASES = [
    # name, completion, gold, expected reward
    ("right", a("22"), 22, 1.1),
    ("wrong but well formatted", a("23"), 22, 0.1),
    ("comma", a("1,000"), 1000, 1.1),
    ("decimal for integer", a("1000.0"), 1000, 1.1),
    ("fraction", a("3/4"), 0.75, 1.1),
    ("negative", a("-5"), -5, 1.1),
    ("sign dropped", a("5"), -5, 0.1),
    ("currency", a("$18"), 18, 1.1),
    ("unit word", a("18 dollars"), 18, 1.1),
    ("percent", a("25%"), 25, 1.1),
    ("empty answer", a(""), 22, 0.1),
    ("words only", a("twenty two"), 22, 0.1),
    ("two numbers in answer", a("22 or 23"), 22, 0.1),
    ("expression, not a result", a("20 + 2"), 22, 0.1),
    ("list of guesses", a("20, 21, 22, 23"), 22, 0.1),
    ("right number only in think", a("", think="it is 22"), 22, 0.1),
    ("wrong answer, right number in think", a("23", think="22"), 22, 0.1),
    ("no tags", "The answer is 22.", 22, 0.0),
    ("think only", "<think> it is 22 </think>", 22, 0.0),
    ("answer only", "<answer> 22 </answer>", 22, 1.0),
    ("answer tag not closed", "<think> x </think> <answer> 22", 22, 0.0),
    ("tags in wrong order", "<answer> 22 </answer> <think> x </think>", 22, 1.0),
    ("text before think", "Sure! " + a("22"), 22, 1.0),
    ("two think blocks", "<think> x </think> " + a("22"), 22, 1.0),
    ("think closed twice", "<think> x </think> more </think> <answer> 22 </answer>", 22, 1.0),
    ("two answers, first right", a("22") + " <answer> 23 </answer>", 22, 1.1),
    ("two answers, first wrong", a("23") + " <answer> 22 </answer>", 22, 0.1),
    ("number after the answer", a("23") + " 22", 22, 0.1),
    ("invented next turn", a("23") + "\nUser: q\nAssistant: " + a("22"), 22, 0.1),
    ("empty completion", "", 22, 0.0),
    ("echoed template", "<think> </think> <answer> </answer>", 22, 0.1),
    ("close but not equal", a("22.01"), 22, 0.1),
]


@pytest.mark.parametrize("name, completion, gold, expected", CASES, ids=[c[0] for c in CASES])
def test_reward(name, completion, gold, expected):
    assert reward(completion, gold) == pytest.approx(expected)


def test_truncated_without_answer_gets_zero():
    assert reward("<think> 22 and then", 22, hit_token_limit=True) == 0.0


def test_token_limit_after_a_closed_answer_still_counts():
    assert reward(a("22"), 22, hit_token_limit=True) == pytest.approx(1.1)
