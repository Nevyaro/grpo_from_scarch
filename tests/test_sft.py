import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from grpo.answers import extract_strict, has_format
from grpo.sft import build_batch, sft_step, target_text
from tests.test_loop import tiny  # noqa: F401  (the tiny random model)


def test_target_matches_the_project_format():
    raw = "She has 3*4=<<3*4=12>>12 eggs.\nThen 12+1=<<12+1=13>>13.\n#### 13"
    t = target_text(raw, 13.0)
    assert t.startswith(" <think>") and "<<" not in t and "\n" not in t
    assert has_format(t) and extract_strict(t) == 13.0


def test_only_the_solution_is_learned(tiny):
    _, tok = tiny
    ids, mask, labels = build_batch(tok, ["q", "a longer question"], [" x", " yz"])
    assert (labels[0] != -100).sum() == 3  # " x" plus the end token
    assert labels[1][labels[1] != -100][-1] == tok.eos_token_id
    assert mask[0].sum() < mask[1].sum()


def test_sft_step_changes_only_the_adapter(tiny):
    model, tok = tiny
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    sft_step(model, tok, opt, torch.amp.GradScaler("cpu", enabled=False), ["q one"], [" answer"])
    changed = [n for n, p in model.named_parameters() if not torch.equal(p, before[n])]
    assert changed and all("lora" in n for n in changed)
