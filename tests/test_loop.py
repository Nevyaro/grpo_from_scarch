"""The whole step on a tiny random model (CPU). Catches wiring bugs before any GPU time is spent."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from grpo.policy import PAD, prepare, rollout, token_logprobs
from grpo.trainer import train_step


@pytest.fixture(scope="module")
def tiny():
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    chars = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(chars)}
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw)
    tok.add_special_tokens({"eos_token": "<|endoftext|>", "additional_special_tokens": [PAD]})
    tok.pad_token = PAD
    tok.padding_side = "left"

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False,
                      bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    model = get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    prepare(model)
    return model, tok


def test_left_padding_does_not_change_logprobs(tiny):
    model, tok = tiny
    model.eval()
    ro = rollout(model, tok, ["short", "a much longer prompt here"], group_size=2, max_new_tokens=6)
    n_gen = ro["gen_mask"].shape[1]
    with torch.no_grad():
        batch = token_logprobs(model, ro["input_ids"], ro["attention_mask"], n_gen)
        keep = ro["attention_mask"][0].bool()  # the same answer alone, without its padding
        ids = ro["input_ids"][0][keep][None]
        k = int(ro["gen_mask"][0].sum())
        alone = token_logprobs(model, ids, torch.ones_like(ids), k)
    assert torch.allclose(batch[0][:k], alone[0], atol=1e-4)


def test_one_step_updates_only_the_adapter(tiny):
    model, tok = tiny
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    stats, samples = train_step(model, tok, opt, scaler, ["q one", "question two"], [1.0, 2.0],
                                group_size=4, micro_batch=3, max_new_tokens=8)
    assert len(samples) == 8
    assert stats["ratio"] == pytest.approx(1.0, abs=1e-4)  # nothing changed between writing and first update
    assert stats["zero_spread"] == 1.0  # a random model gets everything wrong: nothing to learn
    for n, p in model.named_parameters():
        if "lora" not in n:
            assert torch.equal(p, before[n]), n


def test_step_with_a_reward_signal_changes_the_adapter(tiny, monkeypatch):
    model, tok = tiny
    count = iter(range(10**6))
    monkeypatch.setattr("grpo.trainer.score", lambda *a: {"reward": float(next(count) % 2), "correct": False, "format": False})
    before = {n: p.detach().clone() for n, p in model.named_parameters() if "lora" in n}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    stats, _ = train_step(model, tok, opt, scaler, ["abc"], [1.0], group_size=4, micro_batch=2, max_new_tokens=8)
    assert stats["grad_norm"] > 0
    assert any(not torch.equal(p, before[n]) for n, p in model.named_parameters() if n in before)


def test_validation_compares_with_baseline_question_by_question(tiny, tmp_path):
    import pandas as pd

    from grpo.validate import validate

    model, tok = tiny
    rows = [{"idx": i, "question": f"q{i}", "gold": 1.0} for i in range(3)]
    base = tmp_path / "base.csv"
    pd.DataFrame({"idx": [2, 0, 1], "correct_strict": [True, True, False]}).to_csv(base, index=False)
    summary, df = validate(model, tok, rows, batch_size=2, max_new_tokens=4, baseline_csv=base)
    assert df["idx"].tolist() == [0, 1, 2]
    assert summary["acc"] == 0.0 and summary["base_acc"] == pytest.approx(2 / 3)
    assert summary["diff"] == pytest.approx(-2 / 3)
