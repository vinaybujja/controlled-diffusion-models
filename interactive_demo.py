"""Interactive Demo & Experiment Runner for Controlled Diffusion.

Demonstrates:
1. Mathematical properties of Linear vs. Cosine vs. Sigmoid noise schedules
2. Step-by-step diffusion forward and reverse trajectories
3. Classifier-Free Guidance (CFG) impact on conditioning
4. Differentiable Reward Guidance steering (Brightness, Contrast, Symmetry)
"""

import os
import sys
import torch

from diffusion.schedules import NoiseScheduler
from diffusion.ddpm import ConditionalDDPM
from models.unet import ConditionalUNet
from models.rewards import BrightnessReward, ContrastReward, SymmetryReward
from utils.visualization import (
    plot_schedule_comparison,
    save_image_grid,
    plot_denoising_strip,
    plot_cfg_comparison,
    plot_reward_comparison,
)
from utils.datasets import SyntheticShapesDataset, SYNTHETIC_CLASSES


def run_interactive_suite(output_dir: str = "./outputs_demo", timesteps: int = 300, device_str: str = "cpu"):
    device = torch.device(device_str)
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 70)
    print("  CONTROLLED DIFFUSION INTERACTIVE SUITE & EXPERIMENTAL BENCHMARK  ")
    print("=" * 70)
    print(f"Device: {device} | Timesteps: {timesteps} | Output: {output_dir}\n")

    # 1. Schedule Comparison
    print("[1/4] Comparing Noise Schedules (Linear vs. Cosine vs. Sigmoid)...")
    sched_path = os.path.join(output_dir, "demo_schedule_curves.png")
    plot_schedule_comparison(timesteps=timesteps, filepath=sched_path)
    print(f"      Saved schedule analysis to: {sched_path}")

    # 2. Initialize Model with lightweight synthetic shapes for instant CPU verification
    print("\n[2/4] Initializing Lightweight Conditional U-Net...")
    model = ConditionalUNet(
        in_channels=1,
        out_channels=1,
        num_classes=5,
        channels=(32, 64, 96),
        emb_dim=96,
    ).to(device)

    # 3. Quick mini-fit (20 steps) on synthetic shapes so reverse diffusion outputs meaningful patterns
    print("      Optimizing mini-checkpoint on synthetic dataset for demo visual...")
    dataset = SyntheticShapesDataset(num_samples=128, img_size=28, num_classes=5)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    sched = NoiseScheduler(num_timesteps=timesteps, schedule_type="cosine", device=str(device))
    ddpm = ConditionalDDPM(scheduler=sched).to(device)

    model.train()
    for epoch in range(5):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            t = torch.randint(0, timesteps, (x.shape[0],), device=device)
            loss = ddpm.p_losses(model, x, t, classes=y, cond_drop_prob=0.15)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    print("      Mini-checkpoint ready.")

    # 4. Trajectory Strip
    print("\n[3/4] Generating Step-by-Step Denoising Trajectory (T -> 0)...")
    model.eval()
    sample_classes = torch.tensor([0, 1, 2, 3, 4], device=device)
    shape = (5, 1, 28, 28)

    _, trajectory = ddpm.sample(
        model=model,
        shape=shape,
        classes=sample_classes,
        cfg_scale=3.5,
        return_all_timesteps=True,
        progress_bar=False,
    )
    
    num_pts = 7
    indices = [int(i) for i in torch.linspace(0, len(trajectory) - 1, num_pts)]
    timesteps_labels = [int(timesteps * (1 - i / (len(trajectory) - 1))) for i in indices]
    chosen_steps = [trajectory[i] for i in indices]

    traj_path = os.path.join(output_dir, "demo_denoising_trajectory.png")
    plot_denoising_strip(chosen_steps, timesteps_labels, filepath=traj_path, num_samples_to_show=5)
    print(f"      Saved trajectory strip to: {traj_path}")

    # 5. Classifier-Free Guidance and Reward Guidance Demonstrations
    print("\n[4/4] Generating CFG and Reward Guidance Demonstrations...")
    cfg_scales = [0.0, 1.0, 2.5, 5.0]
    samples_by_cfg = {}
    for s in cfg_scales:
        torch.manual_seed(42)
        out = ddpm.sample(model=model, shape=shape, classes=sample_classes, cfg_scale=s, progress_bar=False)
        samples_by_cfg[s] = out
    cfg_path = os.path.join(output_dir, "demo_cfg_comparison.png")
    plot_cfg_comparison(samples_by_cfg, SYNTHETIC_CLASSES, cfg_path)
    print(f"      Saved CFG comparison to: {cfg_path}")

    # Reward Guidance
    brightness_reward = BrightnessReward(target_brightness=0.9)
    reward_weights = [0.0, 50.0, 150.0]
    samples_by_reward = {}
    for w in reward_weights:
        torch.manual_seed(42)
        out = ddpm.sample(
            model=model,
            shape=shape,
            classes=sample_classes,
            cfg_scale=2.0,
            reward_fn=brightness_reward,
            reward_weight=w,
            progress_bar=False,
        )
        samples_by_reward[w] = out
    reward_path = os.path.join(output_dir, "demo_reward_guidance.png")
    plot_reward_comparison(samples_by_reward, "Target Brightness", reward_path)
    print(f"      Saved Reward Guidance comparison to: {reward_path}")

    print("\n" + "=" * 70)
    print(f"  ALL DEMO ARTIFACTS GENERATED SUCCESSFULLY IN: {os.path.abspath(output_dir)}  ")
    print("=" * 70)


if __name__ == "__main__":
    run_interactive_suite(timesteps=100)
