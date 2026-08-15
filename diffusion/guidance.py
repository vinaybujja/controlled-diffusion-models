"""Guidance mechanisms for controlled diffusion synthesis:
- Classifier-Free Guidance (CFG) (Ho & Salimans, 2022)
- Reward Guidance via differentiable objectives & Tweedie's formula
"""

from typing import Callable, Optional, Tuple
import torch
import torch.nn as nn


def apply_classifier_free_guidance(
    eps_cond: torch.Tensor,
    eps_uncond: torch.Tensor,
    guidance_scale: float = 3.0,
) -> torch.Tensor:
    """Combines conditional and unconditional noise predictions via Classifier-Free Guidance.

    Formula:
        eps_guided = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

    When guidance_scale == 1.0: standard conditional sampling
    When guidance_scale == 0.0: purely unconditional sampling
    When guidance_scale > 1.0: amplified prompt/class adherence
    """
    if guidance_scale == 1.0:
        return eps_cond
    elif guidance_scale == 0.0:
        return eps_uncond
    return eps_uncond + guidance_scale * (eps_cond - eps_uncond)


def estimate_x0(
    x_t: torch.Tensor,
    eps: torch.Tensor,
    sqrt_recip_alphas_cumprod: torch.Tensor,
    sqrt_recipm1_alphas_cumprod: torch.Tensor,
    clip_range: Optional[Tuple[float, float]] = (-1.0, 1.0),
) -> torch.Tensor:
    """Predicts clean image x_0 from noisy image x_t and predicted noise eps.

    x_0 = (1 / sqrt(alpha_bar_t)) * x_t - sqrt(1/alpha_bar_t - 1) * eps
    """
    x_0 = sqrt_recip_alphas_cumprod * x_t - sqrt_recipm1_alphas_cumprod * eps
    if clip_range is not None:
        x_0 = torch.clamp(x_0, min=clip_range[0], max=clip_range[1])
    return x_0


def compute_reward_gradient(
    x_t: torch.Tensor,
    eps: torch.Tensor,
    reward_fn: Callable[[torch.Tensor], torch.Tensor],
    sqrt_recip_alphas_cumprod: torch.Tensor,
    sqrt_recipm1_alphas_cumprod: torch.Tensor,
) -> torch.Tensor:
    """Computes gradient of reward function R with respect to noisy state x_t through predicted x_0.

    Gradient: grad_{x_t} R(x_0_hat(x_t))
    """
    with torch.enable_grad():
        x_t_in = x_t.detach().requires_grad_(True)
        # Compute predicted x_0 from x_t_in
        x_0_pred = sqrt_recip_alphas_cumprod * x_t_in - sqrt_recipm1_alphas_cumprod * eps
        x_0_clamped = torch.clamp(x_0_pred, -1.0, 1.0)
        
        # Calculate scalar reward for batch
        reward = reward_fn(x_0_clamped).sum()
        grad = torch.autograd.grad(reward, x_t_in)[0]
    return grad.detach()
