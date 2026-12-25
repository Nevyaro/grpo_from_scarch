"""The model being trained: loading it with LoRA, writing answers, and reading token log-probabilities."""
import torch

from grpo.answers import truncate_completion

STOP_STRINGS = ["</answer>", "\nUser:"]
PAD = "<|im_start|>"  # a special token Qwen never writes here, so padding can't be confused with end-of-answer


def load_policy(model_name, lora_rank=32, adapter_dir=None, device="cuda", dtype=torch.float16):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    tok.pad_token = PAD
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    else:
        config = LoraConfig(r=lora_rank, lora_alpha=lora_rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, config)
    prepare(model)
    return model, tok


def prepare(model):
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # the small adapter weights stay in float32
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()


@torch.no_grad()
def rollout(model, tok, prompts, group_size=8, max_new_tokens=400, temperature=1.0, greedy=False):
    """Writes `group_size` answers per prompt. Returns a dict, answers ordered question by question."""
    from transformers import GenerationConfig

    model.eval()
    device = next(model.parameters()).device
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    ids = enc.input_ids.repeat_interleave(group_size, dim=0)
    att = enc.attention_mask.repeat_interleave(group_size, dim=0)

    cfg = dict(max_new_tokens=max_new_tokens, repetition_penalty=1.0, use_cache=True,
               pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, stop_strings=STOP_STRINGS)
    if greedy:
        cfg["do_sample"] = False
    else:
        cfg.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
    # the model ships with its own defaults (2048 tokens, penalties); use only what we set here
    model.generation_config = GenerationConfig()
    out = model.generate(input_ids=ids, attention_mask=att, generation_config=GenerationConfig(**cfg), tokenizer=tok)

    gen = out[:, ids.shape[1]:]
    gen_mask = (gen != tok.pad_token_id).long()
    texts = [truncate_completion(tok.decode(g[m.bool()], skip_special_tokens=True)) for g, m in zip(gen, gen_mask)]
    lengths = gen_mask.sum(1)
    return {
        "input_ids": out, "attention_mask": torch.cat([att, gen_mask], dim=1), "gen_mask": gen_mask,
        "texts": texts, "lengths": lengths, "hit_limit": (lengths >= max_new_tokens),
    }


def token_logprobs(model, input_ids, attention_mask, n_gen):
    """log-probability of each of the last `n_gen` tokens, shape [answers, n_gen]."""
    positions = (attention_mask.cumsum(1) - 1).clamp(min=0)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=positions,
                   use_cache=False, logits_to_keep=n_gen + 1).logits[:, :-1]  # position t predicts token t+1
    logp = torch.log_softmax(logits.float(), dim=-1)
    return logp.gather(-1, input_ids[:, -n_gen:, None]).squeeze(-1)
