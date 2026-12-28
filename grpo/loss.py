"""The GRPO loss, written out by hand.

For every token the model wrote:
    ratio     = prob under the model now / prob under the model that wrote it
    objective = min(ratio * advantage, clip(ratio, 1-c, 1+c) * advantage)
    kl        = exp(d) - d - 1,   d = logp_reference - logp_now      (0 when both agree, never negative)
    loss      = -(objective - kl_weight * kl)

`average="per_answer"` is the original GRPO: mean over an answer's tokens, then mean over answers.
`average="per_token"` averages over all tokens at once (Dr. GRPO / DAPO style), for the Phase 7 ablation.
"""
import torch


def grpo_loss(logp_new, logp_old, logp_ref, advantages, mask, clip=0.2, kl_weight=0.04,
              average="per_answer", normaliser=None, clip_high=None):
    """logp_*: [answers, tokens]. advantages: [answers]. mask: 1 where the model wrote the token.

    `normaliser` is used with gradient accumulation: the total number of answers (per_answer) or
    tokens (per_token) in the whole step, so the micro-batch losses add up to the full-batch loss.
    Returns (loss, stats).
    """
    mask = mask.float()
    upper = clip if clip_high is None else clip_high  # DAPO raises only the upper limit
    ratio = torch.exp(logp_new - logp_old)
    adv = advantages[:, None]
    objective = torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + upper) * adv)
    d = logp_ref - logp_new
    kl = torch.exp(d) - d - 1
    per_token = -(objective - kl_weight * kl) * mask

    if average == "per_answer":
        values = per_token.sum(1) / mask.sum(1).clamp(min=1)
        loss = values.sum() / (normaliser or mask.shape[0])
    elif average == "per_token":
        loss = per_token.sum() / (normaliser or mask.sum().clamp(min=1))
    else:
        raise ValueError(average)

    with torch.no_grad():
        n = mask.sum().clamp(min=1)
        stats = {
            "kl": float((kl * mask).sum() / n),
            "clip_frac": float((((ratio < 1 - clip) | (ratio > 1 + upper)).float() * mask).sum() / n),
            "ratio": float((ratio * mask).sum() / n),
        }
    return loss, stats
