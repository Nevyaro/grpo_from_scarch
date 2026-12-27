import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from grpo.sft import build_batch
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


def test_loss_equals_the_plain_full_logits_loss(tiny):
    """Scoring only the learned positions must not change the number."""
    model, tok = tiny
    prompts, targets = ["q", "a much longer question"], [" x", " a longer answer"]
    ids, mask, labels = build_batch(tok, prompts, targets)
    model.eval()
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask).logits
        expected = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0)
    got = update(model, tok, opt, torch.amp.GradScaler("cpu", enabled=False), prompts, targets)
    assert got == pytest.approx(float(expected), rel=1e-4)
