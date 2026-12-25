"""Group-relative advantages: the "G" in GRPO.

For each question the model writes `group_size` answers. Each answer is compared only with its siblings:

    advantage = (reward - group mean) / (group std + eps)

Positive: better than the others, make these words MORE likely. Negative: LESS likely.
If every answer in a group got the same reward there is nothing to compare, so all advantages are 0.

`divide_by_std=False` is the Dr. GRPO variant, kept as a switch for the Phase 7 ablation.
"""
import torch


def group_advantages(rewards, group_size: int, eps: float = 1e-4, divide_by_std: bool = True):
    """`rewards`: flat list or tensor, ordered question by question:
    [q0_a0 ... q0_a7, q1_a0 ... q1_a7, ...]

    Returns (advantages, zero_spread_share), advantages in the same order.
    """
    r = torch.as_tensor(rewards, dtype=torch.float64)
    if r.ndim != 1 or r.numel() == 0 or r.numel() % group_size != 0:
        raise ValueError(f"need a flat list of rewards, a multiple of {group_size}; got shape {tuple(r.shape)}")
    g = r.view(-1, group_size)
    # compare max with min: a mean of equal floats can be off by a rounding error,
    # which the small eps would blow up into a fake signal
    same = g.max(dim=1, keepdim=True).values == g.min(dim=1, keepdim=True).values
    adv = g - g.mean(dim=1, keepdim=True)
    if divide_by_std:
        adv = adv / (g.std(dim=1, keepdim=True, unbiased=False) + eps)
    adv = torch.where(same, torch.zeros_like(adv), adv)
    return adv.reshape(-1).float(), float(same.float().mean())
