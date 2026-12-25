import pytest

torch = pytest.importorskip("torch")

from grpo.advantages import group_advantages

# 3 right (1.1) and 5 wrong (0.1). By hand: mean = 0.475, std = sqrt(3/8 * 5/8) = 0.4841
MIXED = [1.1] * 3 + [0.1] * 5


def test_matches_hand_calculation():
    adv, zero = group_advantages(MIXED, 8, eps=0.0)
    assert adv[:3].tolist() == pytest.approx([0.625 / 0.484123] * 3, abs=1e-4)   # +1.291
    assert adv[3:].tolist() == pytest.approx([-0.375 / 0.484123] * 5, abs=1e-4)  # -0.775
    assert zero == 0.0


def test_advantages_of_a_group_sum_to_zero():
    adv, _ = group_advantages(MIXED, 8)
    assert float(adv.sum()) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("value", [0.0, 0.1, 1.1])
def test_all_equal_group_teaches_nothing(value):
    adv, zero = group_advantages([value] * 8, 8)
    assert torch.count_nonzero(adv) == 0
    assert zero == 1.0


def test_groups_do_not_affect_each_other():
    adv, zero = group_advantages(MIXED + [1.1] * 8, 8)
    alone, _ = group_advantages(MIXED, 8)
    assert torch.allclose(adv[:8], alone)
    assert torch.count_nonzero(adv[8:]) == 0
    assert zero == 0.5


def test_small_format_difference_gets_a_large_advantage():
    # all wrong, one of them well formatted: dividing by the spread makes 0.1 look big
    adv, _ = group_advantages([0.1] + [0.0] * 7, 8)
    assert float(adv[0]) > 2.5


def test_without_std_division_it_stays_small():
    adv, _ = group_advantages([0.1] + [0.0] * 7, 8, divide_by_std=False)
    assert float(adv[0]) == pytest.approx(0.0875)


def test_wrong_length_is_an_error():
    with pytest.raises(ValueError):
        group_advantages([1.0] * 7, 8)
