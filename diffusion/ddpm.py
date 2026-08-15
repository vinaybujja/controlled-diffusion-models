"""Conditional Denoising Diffusion Probabilistic Model (DDPM) implementation.

Supports:
- Forward diffusion q(x_t | x_0)
- Reverse sampling p_theta(x_{t-1} | x_t, c)
- Classifier-Free Guidance (CFG)
- Differentiable Reward Guidance
"""

from typing import Callable, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .schedules import NoiseScheduler
from .guidance import apply_classifier_free_guidance, compute_reward_gradient, estimate_x0


class ConditionalDDPM(nn.Module):
    """High-level Conditional DDPM wrapper orchestrating forward & reverse diffusion."""

    def __init__(self, scheduler: NoiseScheduler):
        super().__init__()
        self.scheduler = scheduler
        self.num_timesteps = scheduler.num_timesteps

    @property
    def device(self) -> torch.device:
        return self.scheduler.device

    def to(self, device: Union[str, torch.device]) -> "ConditionalDDPM":
        device = torch.device(device)
        self.scheduler.to(device)
        return super().to(device)

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Sample from q(x_t | x_0) using closed-form forward diffusion formula.

        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self.scheduler.extract(self.scheduler.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self.scheduler.extract(
            self.scheduler.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        t: torch.Tensor,
        classes: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        cond_drop_prob: float = 0.1,
    ) -> torch.Tensor:
        """Compute training MSE loss between ground truth noise and predicted noise."""
        if noise is None:
            noise = torch.randn_like(x_start)

        # 1. Forward diffuse clean images to timestep t
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)

        # 2. Predict noise using conditional U-Net
        predicted_noise = model(x_noisy, t, classes=classes, cond_drop_prob=cond_drop_prob)

        # 3. Simple L2 / MSE loss
        loss = F.mse_loss(predicted_noise, noise)
        return loss

    @torch.no_grad()
    def p_sample(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t_int: int,
        classes: Optional[torch.Tensor] = None,
        cfg_scale: float = 1.0,
        reward_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        reward_weight: float = 0.0,
        clip_denoised: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Performs a single reverse diffusion step from timestep t to t-1.

        Returns:
            Tuple of (sample_at_t_minus_1, predicted_x_0)
        """
        b = x.shape[0]
        t = torch.full((b,), t_int, device=self.device, dtype=torch.long)

        # 1. Classifier-Free Guidance forward passes
        if cfg_scale != 1.0 and classes is not None:
            # Model prediction with conditioning
            eps_cond = model(x, t, classes=classes, cond_drop_prob=0.0)
            # Model prediction with null/unconditional conditioning
            null_classes = torch.full((b,), getattr(model, "null_class_idx", 10), device=self.device, dtype=torch.long)
            eps_uncond = model(x, t, classes=null_classes, cond_drop_prob=0.0)
            # Combine via CFG formula
            eps = apply_classifier_free_guidance(eps_cond, eps_uncond, guidance_scale=cfg_scale)
        else:
            eps = model(x, t, classes=classes, cond_drop_prob=0.0)

        # 2. Extract schedule constants for timestep t
        sqrt_recip_alphas_cumprod_t = self.scheduler.extract(self.scheduler.sqrt_recip_alphas_cumprod, t, x.shape)
        sqrt_recipm1_alphas_cumprod_t = self.scheduler.extract(self.scheduler.sqrt_recipm1_alphas_cumprod, t, x.shape)
        
        # 3. Predict clean image x_0
        pred_x0 = estimate_x0(
            x,
            eps,
            sqrt_recip_alphas_cumprod_t,
            sqrt_recipm1_alphas_cumprod_t,
            clip_range=(-1.0, 1.0) if clip_denoised else None,
        )

        # 4. Compute posterior mean mu(x_t, x_0)
        coef1 = self.scheduler.extract(self.scheduler.posterior_mean_coef1, t, x.shape)
        coef2 = self.scheduler.extract(self.scheduler.posterior_mean_coef2, t, x.shape)
        model_mean = coef1 * pred_x0 + coef2 * x

        # 5. Extract variance
        posterior_variance_t = self.scheduler.extract(self.scheduler.posterior_variance, t, x.shape)
        posterior_log_variance_t = self.scheduler.extract(
            self.scheduler.posterior_log_variance_clipped, t, x.shape
        )

        # 6. Apply Reward Guidance if specified
        if reward_fn is not None and reward_weight > 0.0:
            reward_grad = compute_reward_gradient(
                x_t=x,
                eps=eps,
                reward_fn=reward_fn,
                sqrt_recip_alphas_cumprod=sqrt_recip_alphas_cumprod_t,
                sqrt_recipm1_alphas_cumprod=sqrt_recipm1_alphas_cumprod_t,
            )
            # Steer mean in direction of reward gradient: mu_tilde = mu + lambda * sigma^2 * grad
            model_mean = model_mean + reward_weight * posterior_variance_t * reward_grad

        # 7. Add Gaussian noise z ~ N(0, I) unless t == 0
        if t_int > 0:
            noise = torch.randn_like(x)
            x_prev = model_mean + torch.exp(0.5 * posterior_log_variance_t) * noise
        else:
            x_prev = model_mean

        return x_prev, pred_x0

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        classes: Optional[torch.Tensor] = None,
        cfg_scale: float = 1.0,
        reward_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        reward_weight: float = 0.0,
        return_all_timesteps: bool = False,
        progress_bar: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        """Samples synthetic images from pure Gaussian noise through reverse diffusion.

        Args:
            model: Trained ConditionalUNet
            shape: (Batch, Channels, Height, Width)
            classes: Condition tensor of class indices (Batch,)
            cfg_scale: Classifier-free guidance weight
            reward_fn: Differentiable reward function
            reward_weight: Strength of reward guidance
            return_all_timesteps: If True, returns full trajectory history
            progress_bar: Display tqdm progress bar

        Returns:
            Final sampled tensor in range [-1, 1], or (final_sample, list_of_intermediate_samples)
        """
        b = shape[0]
        # Start from pure noise x_T ~ N(0, I)
        img = torch.randn(shape, device=self.device)
        trajectory = [img]

        iterator = reversed(range(0, self.num_timesteps))
        if progress_bar:
            iterator = tqdm(iterator, desc=f"DDPM Sampling ({self.scheduler.schedule_type}, CFG={cfg_scale})", total=self.num_timesteps)

        for t_int in iterator:
            img, _ = self.p_sample(
                model=model,
                x=img,
                t_int=t_int,
                classes=classes,
                cfg_scale=cfg_scale,
                reward_fn=reward_fn,
                reward_weight=reward_weight,
            )
            if return_all_timesteps:
                trajectory.append(img)

        if return_all_timesteps:
            return img, trajectory
        return img
