"""One GRPO training step."""
import torch

from grpo.advantages import group_advantages
from grpo.loss import grpo_loss
from grpo.policy import rollout, token_logprobs
from grpo.rewards import score


def train_step(model, tok, optimizer, scaler, prompts, golds, *, group_size=8, micro_batch=8,
               max_new_tokens=400, clip=0.2, kl_weight=0.04, updates=1, average="per_answer",
               divide_by_std=True, temperature=1.0, scorer=None):
    device = next(model.parameters()).device
    amp = lambda: torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled())

    ro = rollout(model, tok, prompts, group_size, max_new_tokens, temperature)
    golds_per_answer = [g for g in golds for _ in range(group_size)]
    scorer = scorer or score
    scored = [scorer(t, g, bool(h)) for t, g, h in zip(ro["texts"], golds_per_answer, ro["hit_limit"])]
    adv, zero_spread = group_advantages([s["reward"] for s in scored], group_size, divide_by_std=divide_by_std)
    adv = adv.to(device)

    n_gen = ro["gen_mask"].shape[1]
    n = len(scored)
    slices = [slice(i, i + micro_batch) for i in range(0, n, micro_batch)]

    # log-probs from the model that wrote the answers, and from the untouched base model (adapter off)
    old, ref = [], []
    model.eval()
    with torch.no_grad(), amp():
        for s in slices:
            args = (ro["input_ids"][s], ro["attention_mask"][s], n_gen)
            old.append(token_logprobs(model, *args))
            with model.disable_adapter():
                ref.append(token_logprobs(model, *args))

    normaliser = n if average == "per_answer" else int(ro["gen_mask"].sum())
    model.train()
    stats = {}
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        stats = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "ratio": 0.0}
        for k, s in enumerate(slices):
            with amp():
                new = token_logprobs(model, ro["input_ids"][s], ro["attention_mask"][s], n_gen)
                loss, st = grpo_loss(new, old[k], ref[k], adv[s], ro["gen_mask"][s], clip, kl_weight, average, normaliser)
            scaler.scale(loss).backward()
            share = len(adv[s]) / n
            stats["loss"] += float(loss)
            for key in ("kl", "clip_frac", "ratio"):
                stats[key] += st[key] * share
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(optimizer)
        scaler.update()
        stats["grad_norm"] = float(norm)

    stats.update(
        reward=sum(s["reward"] for s in scored) / n,
        correct=sum(s["correct"] for s in scored) / n,
        format=sum(s["format"] for s in scored) / n,
        length=float(ro["lengths"].float().mean()),
        hit_limit=float(ro["hit_limit"].float().mean()),
        zero_spread=zero_spread,
        # average surprise of the tokens it sampled: falls toward 0 if the model stops varying its answers
        entropy=float(-(torch.cat(old) * ro["gen_mask"]).sum() / ro["gen_mask"].sum().clamp(min=1)),
    )
    samples = [(ro["texts"][i], golds_per_answer[i], scored[i]["reward"]) for i in range(n)]
    return stats, samples
