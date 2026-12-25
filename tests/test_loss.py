import math

import pytest

torch = pytest.importorskip("torch")

from grpo.loss import grpo_loss

ONES = torch.ones(2, 3)


def test_value_matches_hand_calculation():
    old = torch.full((2, 3), math.log(0.5))
    loss, stats = grpo_loss(old, old, old, torch.tensor([1.0, -2.0]), ONES)
    assert float(loss) == pytest.approx(-(1.0 - 2.0) / 2)  # ratio 1, kl 0
    assert stats["kl"] == pytest.approx(0, abs=1e-7) and stats["clip_frac"] == 0


def test_gradient_direction():
    new = torch.zeros(2, 3, requires_grad=True)
    loss, _ = grpo_loss(new, torch.zeros(2, 3), torch.zeros(2, 3), torch.tensor([1.0, -1.0]), ONES)
    loss.backward()
    assert (new.grad[0] < 0).all()  # gradient DESCENT raises the good answer's log-probs
    assert (new.grad[1] > 0).all()  # and lowers the bad one's


def test_clipping_stops_the_push():
    new = torch.full((1, 3), math.log(2.0), requires_grad=True)  # ratio 2, already far enough
    loss, stats = grpo_loss(new, torch.zeros(1, 3), new.detach(), torch.tensor([1.0]), torch.ones(1, 3))
    loss.backward()
    assert stats["clip_frac"] == 1.0
    assert new.grad.abs().max() < 1e-6


def test_kl_pulls_toward_reference():
    new = torch.zeros(1, 3, requires_grad=True)
    loss, _ = grpo_loss(new, torch.zeros(1, 3), torch.full((1, 3), -1.0), torch.tensor([0.0]), torch.ones(1, 3), kl_weight=1.0)
    loss.backward()
    assert float(loss) > 0 and (new.grad > 0).all()  # move down toward the reference


def test_masked_tokens_are_ignored():
    adv = torch.tensor([1.0])
    a = torch.tensor([[0.0, 0.0, 9.0]])
    loss, _ = grpo_loss(a, torch.zeros(1, 3), torch.zeros(1, 3), adv, torch.tensor([[1, 1, 0]]))
    assert float(loss) == pytest.approx(-1.0)


@pytest.mark.parametrize("average", ["per_answer", "per_token"])
def test_micro_batches_add_up_to_full_batch(average):
    torch.manual_seed(0)
    new, old, ref = (-torch.rand(4, 5) for _ in range(3))
    adv = torch.randn(4)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
    full, _ = grpo_loss(new, old, ref, adv, mask, average=average)
    norm = 4 if average == "per_answer" else int(mask.sum())
    parts = sum(grpo_loss(new[s], old[s], ref[s], adv[s], mask[s], average=average, normaliser=norm)[0]
                for s in (slice(0, 2), slice(2, 4)))
    assert float(parts) == pytest.approx(float(full), abs=1e-6)
