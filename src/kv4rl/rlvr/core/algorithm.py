"""Pure-torch GRPO advantage, KL and clipped policy loss, matching VeRL."""

from __future__ import annotations

import torch
from torch import Tensor


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean over the masked region; 0 when the mask is empty."""
    mask = mask.to(values.dtype)
    s = (values * mask).sum()
    n = mask.sum().clamp_min(1)
    return s / n


def compute_grpo_outcome_advantage(
    rewards: Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> Tensor:
    """``(r - mean_g) / (std_g + eps)`` over prompt-major ``[B*G]`` rewards."""
    if rewards.numel() == 0:
        return rewards.clone()
    if rewards.numel() % group_size != 0:
        raise ValueError(
            f"rewards.numel()={rewards.numel()} not divisible by group_size={group_size}"
        )
    grouped = rewards.view(-1, group_size)
    centered = grouped - grouped.mean(dim=1, keepdim=True)
    normed = centered / (grouped.std(dim=1, keepdim=True) + eps)
    return normed.reshape(-1)


def compute_kl_k3(logp_ref: Tensor, logp_new: Tensor) -> Tensor:
    """k3 estimator ``exp(d) - d - 1`` with ``d = logp_ref - logp_new`` (VeRL ``low_var_kl``).
    The inner clamp guards bf16 overflow under ``exp``; the outer clamp matches VeRL."""
    log_ratio = (logp_ref - logp_new).clamp(-20.0, 20.0)
    kld = log_ratio.exp() - log_ratio - 1.0
    return kld.clamp(-10.0, 10.0)


def kl_loss_term(logp_ref: Tensor, logp_new: Tensor, response_mask: Tensor,
                 tis_weight: Tensor | None = None) -> Tensor:
    """Token-mean k3 KL-in-loss term over the rollout's response tokens.

    The tokens come from the rollout sampler, so the plain mean estimates the KL under the sampler's
    distribution. ``tis_weight`` is the correction the policy-gradient term already carries,
    sg[min(pi_prox/pi_behav, C)], and applying it here puts both terms of the loss under the same
    corrected token distribution; the prefix states stay the sampler's."""
    kl = compute_kl_k3(logp_ref, logp_new)
    if tis_weight is not None:
        kl = kl * tis_weight.detach()
    return (kl * response_mask).sum() / response_mask.sum().clamp_min(1)


def compute_policy_loss(
    logp_new: Tensor,
    logp_old: Tensor,
    advantages: Tensor,
    response_mask: Tensor,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    dual_clip_c: float = 3.0,
    tis_weight: Tensor | None = None,
) -> tuple[Tensor, dict]:
    """Clipped PPO loss with asymmetric ``eps_low``/``eps_high`` and dual-clip on negative advantages.
    ``tis_weight`` (no-grad) scales each token's term by the truncated behavior-IS factor."""
    if dual_clip_c <= 1.0:
        raise ValueError(f"dual_clip_c must be > 1.0; got {dual_clip_c}")

    log_ratio = (logp_new - logp_old).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()

    pg_losses1 = -advantages * ratio
    ratio_clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    pg_losses2 = -advantages * ratio_clipped
    pg_losses_upper = torch.maximum(pg_losses1, pg_losses2)

    pg_lower_bound = -advantages * dual_clip_c
    dual_active = (advantages < 0) & (pg_losses_upper > pg_lower_bound)
    pg_losses = torch.where(
        advantages < 0,
        torch.minimum(pg_losses_upper, pg_lower_bound),
        pg_losses_upper,
    )

    if tis_weight is not None:
        pg_losses = pg_losses * tis_weight.detach()

    pg_loss = masked_mean(pg_losses, response_mask)

    with torch.no_grad():
        mask_f = response_mask.to(ratio.dtype)
        n_valid = mask_f.sum().clamp_min(1)
        metrics = {
            "ratio_mean": (ratio * mask_f).sum() / n_valid,
            "ratio_max": ratio.masked_fill(mask_f == 0, float("-inf")).max(),
            "approx_kl": ((-log_ratio) * mask_f).sum() / n_valid,
            "clip_fraction": (
                (pg_losses2 > pg_losses1).to(ratio.dtype) * mask_f
            ).sum() / n_valid,
        }
        metrics["clip_fraction_lower"] = (
            dual_active.to(ratio.dtype) * mask_f
        ).sum() / n_valid

    return pg_loss, metrics
