"""A run stopped half way and resumed from the backup must end with the same weights as one that never stopped."""
import shutil
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")

import grpo.train as train
from grpo.policy import prepare
from tests.test_loop import tiny  # noqa: F401  (the tokenizer fixture)


class FakeHub:
    store: Path

    def __init__(self, repo_name, run_name):
        pass

    def upload(self, ckpt, results):
        for folder, part in ((ckpt, "ckpt"), (results, "results")):
            shutil.copytree(folder, self.store / part, dirs_exist_ok=True)
        return True

    def download(self, ckpt, results):
        for part, folder in (("ckpt", ckpt), ("results", results)):
            shutil.copytree(self.store / part, folder, dirs_exist_ok=True)


@pytest.fixture
def run_train(tiny, tmp_path, monkeypatch):  # noqa: F811
    from transformers import Qwen2Config, Qwen2ForCausalLM

    tok = tiny[1]

    def load_policy(name, lora_rank=32, adapter_dir=None, **kw):
        with torch.random.fork_rng():  # the base model is the same every time, like a downloaded one
            torch.manual_seed(0)
            base = Qwen2ForCausalLM(Qwen2Config(
                vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, tie_word_embeddings=False, bos_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id))
        if adapter_dir:
            model = peft.PeftModel.from_pretrained(base, adapter_dir, is_trainable=True)
        else:
            model = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
        prepare(model)
        return model, tok

    monkeypatch.setattr(train, "load_policy", load_policy)
    monkeypatch.setattr(train, "Backup", FakeHub)
    monkeypatch.setattr(train, "training_rows", lambda: [{"idx": i, "question": f"q{i}", "gold": 1.0} for i in range(9)])
    # reward depends on what was sampled, so different random draws give different updates
    monkeypatch.setitem(train.SCORERS, "strict", lambda text, gold, hit: {
        "reward": float(sum(map(ord, text)) % 3), "correct": False, "format": False})
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    def go(where, steps, *extra):
        monkeypatch.setattr(train, "REPO", tmp_path / where)
        monkeypatch.setattr(sys, "argv", ["train", "--run-name", "r", "--steps", str(steps), "--questions", "2",
                                          "--group-size", "4", "--micro-batch", "4", "--max-new-tokens", "6",
                                          "--lr", "0.01", "--save-every", "2", "--hub", "x", *extra])
        train.main()
        return peft.utils.load_peft_weights(str(tmp_path / where / "checkpoints" / "r"), device="cpu")

    FakeHub.store = tmp_path / "hub"
    return go


def test_resume_from_backup_matches_an_unbroken_run(run_train, tmp_path):
    unbroken = run_train("a", 4)
    FakeHub.store = tmp_path / "hub2"
    half = run_train("b", 2)
    resumed = run_train("c", 4, "--resume")  # "c" has no local files: everything comes from the backup
    assert any(not torch.equal(half[k], unbroken[k]) for k in unbroken)  # steps 3 and 4 did something
    assert all(torch.allclose(resumed[k], unbroken[k], atol=1e-7) for k in unbroken)
    log = (tmp_path / "c" / "results" / "runs" / "r" / "log.jsonl").read_text().splitlines()
    assert len(log) == 4


def test_adapter_weights_survive_reload_on_a_float16_base(tiny, tmp_path):  # noqa: F811
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(vocab_size=len(tiny[1]), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2)
    base = Qwen2ForCausalLM(cfg).half()
    model = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj"]))
    prepare(model)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.copy_(torch.rand_like(p))  # values float16 cannot hold exactly
    model.save_pretrained(tmp_path)
    again = peft.PeftModel.from_pretrained(Qwen2ForCausalLM(cfg).half(), tmp_path, is_trainable=True)
    prepare(again)
    saved = {n: p for n, p in model.named_parameters() if p.requires_grad}
    loaded = {n: p for n, p in again.named_parameters() if p.requires_grad}
    assert saved.keys() == loaded.keys() and saved
    assert all(torch.equal(saved[n], loaded[n]) for n in saved)
