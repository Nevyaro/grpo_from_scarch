import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from grpo.sft_rs import keep_correct, update
from tests.test_loop import tiny  # noqa: F401


def test_only_correct_finished_answers_are_kept():
    good = "<think> a </think> <answer> 5 </answer>"
    bad = "<think> a </think> <answer> 6 </answer>"
    assert keep_correct([good, bad, "<think> 5"], [False, False, True], 5.0) == [" " + good]


def test_update_uses_several_micro_batches_and_changes_only_the_adapter(tiny):
    model, tok = tiny
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    loss = update(model, tok, opt, torch.amp.GradScaler("cpu", enabled=False), ["q"] * 11, [" ans"] * 11)
    assert loss > 0
    changed = [n for n, p in model.named_parameters() if not torch.equal(p, before[n])]
    assert changed and all("lora" in n for n in changed)
