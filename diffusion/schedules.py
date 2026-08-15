"""Noise schedule implementations for DDPM.

Supports:
- Linear schedule (Ho et al., 2020)
- Cosine schedule (Nichol & Dhariwal, 2021)
- Sigmoid schedule (Kingma et al., 2021 / Jabri et al., 2022)
"""

import math
from typing import Dict, Literal
import torch


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """Linear noise schedule as defined in standard DDPM (Ho et al.)."""
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)


def cosine_beta_schedule(timesteps: int, s: float = 0.008, max_beta: float = 0.999) -> torch.Tensor:
    """Cosine noise schedule as defined by Nichol & Dhariwal (Improved DDPM).

    alpha_bar(t) = f(t) / f(0), where f(t) = cos(((t/T + s) / (1 + s)) * (pi / 2))^2
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype=torch.float32) / timesteps
    alphas_cumprod = torch.cos(((t + s) / (1 + s)) * (math.pi / 2)) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, min=1e-5, max=max_beta)


def sigmoid_beta_schedule(
    timesteps: int,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
    start: float = -6.0,
    end: float = 6.0,
) -> torch.Tensor:
    """Sigmoid noise schedule providing an S-curve progression of noise."""
    t = torch.linspace(start, end, timesteps, dtype=torch.float32)
    sig = torch.sigmoid(t)
    # Scale sigmoid between beta_start and beta_end
    betas = sig * (beta_end - beta_start) + beta_start
    return betas


ScheduleType = Literal["linear", "cosine", "sigmoid"]


def get_noise_schedule(
    schedule_type: ScheduleType = "linear",
    timesteps: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> torch.Tensor:
    """Factory helper to obtain beta schedule tensor by name."""
    schedule_type = schedule_type.lower()  # type: ignore
    if schedule_type == "linear":
        return linear_beta_schedule(timesteps, beta_start, beta_end)
    elif schedule_type == "cosine":
        return cosine_beta_schedule(timesteps)
    elif schedule_type == "sigmoid":
        return sigmoid_beta_schedule(timesteps, beta_start, beta_end)
    else:
        raise ValueError(f"Unknown schedule type '{schedule_type}'. Choose from 'linear', 'cosine', 'sigmoid'.")


class NoiseScheduler:
    """Precomputes and holds all closed-form forward and posterior diffusion constants."""

    def __init__(
        self,
        num_timesteps: int = 1000,
        schedule_type: ScheduleType = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str = "cpu",
    ):
        self.num_timesteps = num_timesteps
        self.schedule_type = schedule_type
        self.device = torch.device(device)

        # 1. Base betas
        betas = get_noise_schedule(schedule_type, num_timesteps, beta_start, beta_end).to(self.device)
        self.betas = betas

        # 2. Alphas and cumulative products
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=self.device), self.alphas_cumprod[:-1]])

        # 3. Calculations for forward diffusion q(x_t | x_0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = torch.log(torch.clamp(1.0 - self.alphas_cumprod, min=1e-20))

        # 4. Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / torch.clamp(1.0 - self.alphas_cumprod, min=1e-20)
        )
        # Log variance clipped because the posterior variance is 0 at beginning
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(self.posterior_variance, min=1e-20)
        )
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / torch.clamp(1.0 - self.alphas_cumprod, min=1e-20)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas)
            / torch.clamp(1.0 - self.alphas_cumprod, min=1e-20)
        )

        # 5. Inverse helpers for estimating x_0 from x_t and predicted noise
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1.0)

    def to(self, device: torch.device) -> "NoiseScheduler":
        """Move all buffers to target device."""
        self.device = torch.device(device)
        for attr in [
            "betas",
            "alphas",
            "alphas_cumprod",
            "alphas_cumprod_prev",
            "sqrt_alphas_cumprod",
            "sqrt_one_minus_alphas_cumprod",
            "log_one_minus_alphas_cumprod",
            "posterior_variance",
            "posterior_log_variance_clipped",
            "posterior_mean_coef1",
            "posterior_mean_coef2",
            "sqrt_recip_alphas",
            "sqrt_recip_alphas_cumprod",
            "sqrt_recipm1_alphas_cumprod",
        ]:
            setattr(self, attr, getattr(self, attr).to(self.device))
        return self

    def extract(self, tensor: torch.Tensor, t: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        """Extract coefficients at specified timesteps `t` and reshape to broadcast with `shape`."""
        batch_size = t.shape[0]
        out = tensor.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(shape) - 1)))
