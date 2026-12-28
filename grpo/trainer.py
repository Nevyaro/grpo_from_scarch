"""One GRPO training step."""
import time

import torch

from grpo.advantages import group_advantages
from grpo.loss import grpo_loss
from grpo.policy import rollout, token_logprobs
from grpo.rewards import score


def _group(ro, scored, golds, g, size):
    """Cut one question's answers out of a rollout batch."""
    part = slice(g * size, (g + 1) * size)
    n_prompt = ro["input_ids"].shape[1] - ro["gen_mask"].shape[1]
    out = {k: ro[k][part] for k in ("input_ids", "attention_mask", "gen_mask", "texts", "lengths", "hit_limit")}
    out.update(n_prompt=n_prompt, scored=scored[part], gold=golds[g])
    return out


def merge_groups(groups, pad_id):
    """Groups from different rollout batches have different widths: pad prompts on the left, answers on the right."""
    n_prompt = max(g["n_prompt"] for g in groups)
    n_gen = max(g["gen_mask"].shape[1] for g in groups)
    ids, att, gen = [], [], []
    for g in groups:
        left, right = n_prompt - g["n_prompt"], n_gen - g["gen_mask"].shape[1]
        pad = torch.nn.functional.pad
        ids.append(pad(g["input_ids"], (left, right), value=pad_id))
        att.append(pad(g["attention_mask"], (left, right), value=0))
        gen.append(pad(g["gen_mask"], (0, right), value=0))
    return {"input_ids": torch.cat(ids), "attention_mask": torch.cat(att), "gen_mask": torch.cat(gen),
            "texts": [t for g in groups for t in g["texts"]],
            "lengths": torch.cat([g["lengths"] for g in groups]),
            "hit_limit": torch.cat([g["hit_limit"] for g in groups])}


def train_step(model, tok, optimizer, scaler, prompts, golds, *, group_size=8, micro_batch=8,
               max_new_tokens=400, clip=0.2, kl_weight=0.04, updates=1, average="per_answer",
               divide_by_std=True, temperature=1.0, scorer=None, clip_high=None, next_batch=None, max_refills=3):
    device = next(model.parameters()).device
    amp = lambda: torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled())

    scorer = scorer or score
    started = time.time()

    def sample(prompts, golds):
        ro = rollout(model, tok, prompts, group_size, max_new_tokens, temperature)
        per_answer = [g for g in golds for _ in range(group_size)]
        return ro, [scorer(t, g, bool(h)) for t, g, h in zip(ro["texts"], per_answer, ro["hit_limit"])]

    ro, scored = sample(prompts, golds)
    generated = len(prompts)
    if next_batch:  # DAPO: replace questions whose answers were all right or all wrong
        wanted, kept, refills = len(prompts), [], 0
        while True:
            batch = [_group(ro, scored, golds, g, group_size) for g in range(len(golds))]
            kept += [g for g in batch if len({s["correct"] for s in g["scored"]}) > 1]
            if len(kept) >= wanted or refills == max_refills:
                break
            prompts, golds = next_batch(wanted)
            ro, scored = sample(prompts, golds)
            generated += len(prompts)
            refills += 1
        chosen = kept[:wanted] or batch  # nothing informative at all: train on the last batch
        ro = merge_groups(chosen, tok.pad_token_id)
        scored = [s for g in chosen for s in g["scored"]]
        golds = [g["gold"] for g in chosen]
    golds_per_answer = [g for g in golds for _ in range(group_size)]
    rollout_seconds = time.time() - started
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
                loss, st = grpo_loss(new, old[k], ref[k], adv[s], ro["gen_mask"][s], clip, kl_weight, average, normaliser,
                                     clip_high)
            scaler.scale(loss).backward()
            share = len(adv[s]) / n
            stats["loss"] += float(loss.detach())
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
        questions_generated=generated,
        rollout_seconds=round(rollout_seconds, 2),
        # average surprise of the tokens it sampled: falls toward 0 if the model stops varying its answers
        entropy=float(-(torch.cat(old) * ro["gen_mask"]).sum() / ro["gen_mask"].sum().clamp(min=1)),
    )
    samples = [(ro["texts"][i], golds_per_answer[i], scored[i]["reward"]) for i in range(n)]
    return stats, samples
