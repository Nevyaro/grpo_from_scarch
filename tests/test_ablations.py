"""The options used by the V2 experiments, on the tiny CPU model."""
import pytest

torch = pytest.importorskip("torch")

from grpo.backup import Backup
from grpo.loss import grpo_loss
from grpo.trainer import train_step
from tests.test_loop import tiny  # noqa: F401


def test_higher_upper_limit_changes_only_clipping_above():
    new = torch.log(torch.tensor([[1.25, 1.25]]))
    zero = torch.zeros(1, 2)
    args = (new, zero, new, torch.ones(1), torch.ones(1, 2))
    low, low_stats = grpo_loss(*args)
    high, high_stats = grpo_loss(*args, clip_high=0.28)
    assert float(low) == pytest.approx(-1.2) and low_stats["clip_frac"] == 1.0
    assert float(high) == pytest.approx(-1.25) and high_stats["clip_frac"] == 0.0


def test_uniform_groups_are_replaced(tiny, monkeypatch):  # noqa: F811
    model, tok = tiny
    # the first two groups are all wrong; later groups are mixed
    calls = iter(range(10**6))
    monkeypatch.setattr("grpo.trainer.score", lambda *a: (lambda i: {
        "reward": float(i >= 8 and i % 2), "correct": bool(i >= 8 and i % 2), "format": False})(next(calls)))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    refills = []

    def next_batch(n):
        refills.append(n)
        return ["a longer replacement question"] * n, [1.0] * n

    stats, samples = train_step(model, tok, opt, torch.amp.GradScaler("cpu", enabled=False), ["q", "r"], [1.0, 2.0],
                                group_size=4, micro_batch=3, max_new_tokens=6, next_batch=next_batch)
    assert refills == [2] and stats["questions_generated"] == 4
    assert len(samples) == 8 and stats["zero_spread"] == 0.0
    assert stats["ratio"] == pytest.approx(1.0, abs=1e-4)  # padding across batches did not change any log-prob


def test_upload_is_retried(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = []

    def send():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("conflict")
        return "ok"

    assert Backup._retry(None, send) == "ok" and len(calls) == 3
