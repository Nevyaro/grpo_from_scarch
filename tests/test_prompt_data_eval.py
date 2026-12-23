import pandas as pd

from eval.gsm8k_eval import fmt_acc, score_one, summarise
from grpo.answers import extract_strict, has_format
from grpo.data import make_split_indices, parse_gold
from grpo.prompt import (
    FEWSHOT_EXAMPLES,
    build_fewshot_prompt,
    build_prompt,
    format_demo,
)


# ---- prompt
def test_zero_shot_prompt_shape():
    p = build_prompt("  What is 2+2?  ")
    assert p.endswith("User: What is 2+2?\nAssistant:")
    assert "<think>" in p and "<answer>" in p


def test_fewshot_prompt_has_three_demos_then_the_question():
    p = build_fewshot_prompt("What is 2+2?")
    assert p.count("User:") == 4
    assert p.endswith("User: What is 2+2?\nAssistant:")


def test_fewshot_demos_pass_our_own_parser():
    for _, reasoning, answer in FEWSHOT_EXAMPLES:
        demo = format_demo(reasoning, answer)
        assert has_format(demo)
        assert extract_strict(demo) == float(answer)


# ---- data
def test_parse_gold():
    assert parse_gold("Natalia sold 48+24 = <<48+24=72>>72 clips.\n#### 72") == 72
    assert parse_gold("blah\n#### 1,234") == 1234


def test_split_is_disjoint_complete_and_repeatable():
    train, val = make_split_indices(7473)
    assert len(val) == 500 and len(train) == 6973
    assert not set(train) & set(val)
    assert sorted(train + val) == list(range(7473))
    assert (train, val) == make_split_indices(7473)


# ---- scoring path with fake completions (everything except the GPU)
ROWS = [
    {"idx": 0, "question": "q0", "gold": 22.0},
    {"idx": 1, "question": "q1", "gold": 6.0},
    {"idx": 2, "question": "q2", "gold": 180.0},
    {"idx": 3, "question": "q3", "gold": 10.0},
]
FAKES = [
    # right, perfect format
    ("<think> x </think> <answer> 22 </answer>\nUser: more", 30),
    # right number but forgot the answer tags: lenient yes, strict no
    ("<think> 3*4=12, 12+2=14, 20-14 = 6 </think>", 400),
    # wrong
    ("<think> x </think> <answer> 99 </answer>", 25),
    # rambling, ran out of tokens
    ("<think> let me think about 10 and 11 and", 400),
]


def test_score_pipeline_end_to_end():
    df = pd.DataFrame([score_one(r, t, n, 400) for r, (t, n) in zip(ROWS, FAKES)])
    assert df["correct_strict"].tolist() == [True, False, False, False]
    assert df["correct_lenient"].tolist() == [True, True, False, False]
    assert df["has_format"].tolist() == [True, False, True, False]
    assert df["hit_token_limit"].tolist() == [False, True, False, True]
    assert "User" not in df["completion"][0]  # invented next turn was cut

    s = summarise(df, n_boot=500)
    assert s["n"] == 4
    assert s["acc_strict"] == 0.25 and s["acc_lenient"] == 0.5
    assert s["format_rate"] == 0.5 and s["token_limit_rate"] == 0.5
    assert fmt_acc(s, "strict").startswith("25.0 [")
