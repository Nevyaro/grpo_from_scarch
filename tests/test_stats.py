import numpy as np
import pytest

from eval.stats import bootstrap_ci, paired_bootstrap_diff


def test_all_correct_has_zero_width_interval():
    ci = bootstrap_ci([1] * 200)
    assert ci["mean"] == ci["lo"] == ci["hi"] == 1.0


def test_interval_matches_textbook_width():
    # 1000 questions at 50%: standard error = sqrt(0.25/1000) = 0.0158, so about +-3.1 points
    x = [1] * 500 + [0] * 500
    ci = bootstrap_ci(x)
    assert ci["mean"] == 0.5
    assert 0.465 < ci["lo"] < 0.475
    assert 0.525 < ci["hi"] < 0.535


def test_same_seed_same_answer():
    x = np.random.RandomState(0).randint(0, 2, 300)
    assert bootstrap_ci(x, seed=3) == bootstrap_ci(x, seed=3)


def test_paired_diff_of_identical_models_is_exactly_zero():
    x = np.random.RandomState(1).randint(0, 2, 300)
    d = paired_bootstrap_diff(x, x)
    assert d["mean"] == d["lo"] == d["hi"] == 0.0


def test_paired_diff_detects_a_clear_gain():
    base = np.array([0] * 100 + [1] * 100)
    better = np.array([1] * 60 + [0] * 40 + [1] * 100)  # fixes 60 questions, breaks none
    d = paired_bootstrap_diff(better, base)
    assert d["mean"] == pytest.approx(0.30)
    assert d["lo"] > 0


def test_paired_needs_same_length():
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1, 0], [1])
