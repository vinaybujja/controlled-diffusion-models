"""Visualization utilities for diffusion schedules, generated samples, and trajectories."""

import math
import os
from typing import Dict, List, Optional, Sequence
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.utils as vutils

try:
    from diffusion.schedules import get_noise_schedule, NoiseScheduler
except (ImportError, ValueError):
    from ..diffusion.schedules import get_noise_schedule, NoiseScheduler


def unnormalize_images(images: torch.Tensor) -> torch.Tensor:
    """Converts images from [-1, 1] to [0, 1] for visualization."""
    return torch.clamp((images + 1.0) / 2.0, 0.0, 1.0)


def save_image_grid(
    images: torch.Tensor,
    filepath: str,
    nrow: int = 8,
    title: Optional[str] = None,
    padding: int = 2,
) -> None:
    """Saves a batch of image tensors to a grid file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    norm_imgs = unnormalize_images(images)
    grid = vutils.make_grid(norm_imgs, nrow=nrow, padding=padding, pad_value=0.5)
    
    plt.figure(figsize=(10, 10))
    if title:
        plt.title(title, fontsize=14, pad=10)
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy(), cmap="gray" if images.shape[1] == 1 else None)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(filepath, dpi=200, bbox_inches="tight")
    plt.close()


def plot_schedule_comparison(timesteps: int = 1000, filepath: str = "outputs/schedule_comparison.png") -> None:
    """Plots and compares Linear, Cosine, and Sigmoid schedules side-by-side."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    t = np.arange(timesteps)

    schedules = ["linear", "cosine", "sigmoid"]
    sched_objs = {name: NoiseScheduler(num_timesteps=timesteps, schedule_type=name) for name in schedules}

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor("#fcfcfc")

    # 1. Betas
    ax1 = axes[0]
    ax1.set_facecolor("#ffffff")
    for name in schedules:
        betas = sched_objs[name].betas.cpu().numpy()
        ax1.plot(t, betas, label=name.capitalize(), lw=2.2)
    ax1.set_title(r"Variance Schedule $\beta_t$", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Diffusion Timestep $t$", fontsize=11)
    ax1.set_ylabel(r"$\beta_t$", fontsize=11)
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e0e0e0")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # 2. Alphas Cumprod (Remaining Signal)
    ax2 = axes[1]
    ax2.set_facecolor("#ffffff")
    for name in schedules:
        alphas_bar = sched_objs[name].alphas_cumprod.cpu().numpy()
        ax2.plot(t, alphas_bar, label=name.capitalize(), lw=2.2)
    ax2.set_title(r"Cumulative Signal $\bar{\alpha}_t$", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Diffusion Timestep $t$", fontsize=11)
    ax2.set_ylabel(r"$\bar{\alpha}_t$", fontsize=11)
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor="#e0e0e0")
    ax2.grid(True, linestyle="--", alpha=0.5)

    # 3. SNR (Signal-to-Noise Ratio in dB)
    ax3 = axes[2]
    ax3.set_facecolor("#ffffff")
    for name in schedules:
        alphas_bar = sched_objs[name].alphas_cumprod.cpu().numpy()
        # SNR = alpha_bar / (1 - alpha_bar)
        snr = alphas_bar / np.clip(1.0 - alphas_bar, 1e-12, None)
        snr_db = 10 * np.log10(np.clip(snr, 1e-12, None))
        ax3.plot(t, snr_db, label=name.capitalize(), lw=2.2)
    ax3.set_title("Signal-to-Noise Ratio (SNR in dB)", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Diffusion Timestep $t$", fontsize=11)
    ax3.set_ylabel("SNR (dB)", fontsize=11)
    ax3.legend(frameon=True, facecolor="#ffffff", edgecolor="#e0e0e0")
    ax3.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(filepath, dpi=200, bbox_inches="tight")
    plt.close()


def plot_denoising_strip(
    trajectory: List[torch.Tensor],
    timesteps_to_show: Sequence[int],
    filepath: str = "outputs/denoising_strip.png",
    num_samples_to_show: int = 5,
) -> None:
    """Plots horizontal strip showing image emergence at selected timesteps."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    num_steps = len(timesteps_to_show)
    fig, axes = plt.subplots(num_samples_to_show, num_steps, figsize=(num_steps * 2.2, num_samples_to_show * 2.2))
    
    if num_samples_to_show == 1:
        axes = np.expand_dims(axes, 0)

    for step_idx, t in enumerate(timesteps_to_show):
        # In trajectory: index 0 is pure noise x_T, last index is x_0
        traj_sample = trajectory[step_idx]
        norm_sample = unnormalize_images(traj_sample)

        for s_idx in range(num_samples_to_show):
            ax = axes[s_idx, step_idx]
            img = norm_sample[s_idx]
            if img.shape[0] == 1:
                ax.imshow(img.squeeze(0).cpu().numpy(), cmap="gray")
            else:
                ax.imshow(img.permute(1, 2, 0).cpu().numpy())
            ax.axis("off")
            if s_idx == 0:
                ax.set_title(f"t = {t}", fontsize=11, fontweight="bold", pad=5)

    plt.tight_layout()
    plt.savefig(filepath, dpi=200, bbox_inches="tight")
    plt.close()


def plot_cfg_comparison(
    samples_by_cfg: Dict[float, torch.Tensor],
    class_names: List[str],
    filepath: str = "outputs/cfg_comparison.png",
) -> None:
    """Visualizes grid of samples across increasing Classifier-Free Guidance scales."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    cfg_scales = sorted(list(samples_by_cfg.keys()))
    num_scales = len(cfg_scales)
    num_classes = len(class_names)

    fig, axes = plt.subplots(num_classes, num_scales, figsize=(num_scales * 2.2, num_classes * 2.2))
    
    if num_classes == 1:
        axes = np.expand_dims(axes, 0)

    for col_idx, scale in enumerate(cfg_scales):
        samples = unnormalize_images(samples_by_cfg[scale])
        for row_idx, cls_name in enumerate(class_names):
            ax = axes[row_idx, col_idx]
            img = samples[row_idx]
            if img.shape[0] == 1:
                ax.imshow(img.squeeze(0).cpu().numpy(), cmap="gray")
            else:
                ax.imshow(img.permute(1, 2, 0).cpu().numpy())
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(f"CFG scale = {scale}", fontsize=11, fontweight="bold", pad=5)
            if col_idx == 0:
                ax.text(-0.25, 0.5, cls_name, transform=ax.transAxes, fontsize=10,
                        fontweight="bold", va="center", ha="right")

    plt.tight_layout()
    plt.savefig(filepath, dpi=200, bbox_inches="tight")
    plt.close()


def plot_reward_comparison(
    samples_by_weight: Dict[float, torch.Tensor],
    reward_name: str,
    filepath: str = "outputs/reward_comparison.png",
) -> None:
    """Visualizes samples generated across varying reward guidance strengths."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    weights = sorted(list(samples_by_weight.keys()))
    num_weights = len(weights)
    num_samples = samples_by_weight[weights[0]].shape[0]

    fig, axes = plt.subplots(num_samples, num_weights, figsize=(num_weights * 2.2, num_samples * 2.2))
    if num_samples == 1:
        axes = np.expand_dims(axes, 0)

    for col_idx, w in enumerate(weights):
        samples = unnormalize_images(samples_by_weight[w])
        for row_idx in range(num_samples):
            ax = axes[row_idx, col_idx]
            img = samples[row_idx]
            if img.shape[0] == 1:
                ax.imshow(img.squeeze(0).cpu().numpy(), cmap="gray")
            else:
                ax.imshow(img.permute(1, 2, 0).cpu().numpy())
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(f"Reward Weight: {w}", fontsize=11, fontweight="bold", pad=5)

    plt.suptitle(f"Controlled Synthesis with {reward_name}", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(filepath, dpi=200, bbox_inches="tight")
    plt.close()
