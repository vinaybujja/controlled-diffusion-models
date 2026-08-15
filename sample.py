"""Controlled Image Generation and Inference Script.

Supports:
- Standard class-conditioned generation
- Classifier-Free Guidance (CFG) scale sweep
- Multi-Schedule comparison (Linear vs. Cosine vs. Sigmoid)
- Differentiable Reward Guidance (Brightness, Contrast, Symmetry)
- Step-by-step reverse diffusion trajectory visualizer
"""

import argparse
import os
import torch

from diffusion.schedules import NoiseScheduler
from diffusion.ddpm import ConditionalDDPM
from models.unet import ConditionalUNet
from models.rewards import BrightnessReward, ContrastReward, SymmetryReward, ColorVibrancyReward
from utils.datasets import get_class_names
from utils.visualization import (
    save_image_grid,
    plot_schedule_comparison,
    plot_denoising_strip,
    plot_cfg_comparison,
    plot_reward_comparison,
)


def load_model(args, device, in_channels, num_classes):
    channel_list = [int(c) for c in args.channels.split(",")]
    model = ConditionalUNet(
        in_channels=in_channels,
        out_channels=in_channels,
        num_classes=num_classes,
        channels=channel_list,
        emb_dim=args.emb_dim,
    ).to(device)

    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        print(f"[+] Loaded trained model weights from {args.checkpoint}")
    else:
        print(f"[!] Warning: Checkpoint '{args.checkpoint}' not found. Using initialized weights.")

    model.eval()
    return model


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    print(f"[+] Running inference on device: {device}")

    # Set seed for reproducible visual comparisons
    if args.seed is not None:
        torch.manual_seed(args.seed)

    in_channels = 3 if args.dataset == "cifar10" else 1
    num_classes = 5 if args.dataset == "synthetic" else 10
    class_names = get_class_names(args.dataset)
    os.makedirs(args.out_dir, exist_ok=True)

    model = load_model(args, device, in_channels, num_classes)

    # -------------------------------------------------------------
    # Mode 1: Multi-Schedule Plot
    # -------------------------------------------------------------
    if args.mode in ["schedules_plot", "all"]:
        sched_plot_path = os.path.join(args.out_dir, "schedule_curves_comparison.png")
        plot_schedule_comparison(timesteps=args.timesteps, filepath=sched_plot_path)
        print(f"[+] Generated noise schedule curve comparison at {sched_plot_path}")

    # -------------------------------------------------------------
    # Mode 2: Standard Class-Conditioned Grid
    # -------------------------------------------------------------
    if args.mode in ["grid", "all"]:
        scheduler = NoiseScheduler(num_timesteps=args.timesteps, schedule_type=args.schedule, device=str(device))
        ddpm = ConditionalDDPM(scheduler=scheduler).to(device)

        # Generate n_per_class images for all classes
        n_per_class = args.num_per_class
        classes = torch.arange(num_classes, device=device).repeat_interleave(n_per_class)
        shape = (len(classes), in_channels, args.img_size, args.img_size)

        print(f"[+] Generating class-conditioned sample grid with {args.schedule} schedule (CFG={args.cfg_scale})...")
        samples = ddpm.sample(model=model, shape=shape, classes=classes, cfg_scale=args.cfg_scale)
        
        grid_path = os.path.join(args.out_dir, f"grid_{args.dataset}_{args.schedule}_cfg{args.cfg_scale}.png")
        save_image_grid(samples, grid_path, nrow=num_classes, title=f"{args.dataset.capitalize()} Samples (CFG={args.cfg_scale})")
        print(f"[+] Saved sample grid to {grid_path}")

    # -------------------------------------------------------------
    # Mode 3: Classifier-Free Guidance (CFG) Sweep
    # -------------------------------------------------------------
    if args.mode in ["cfg_sweep", "all"]:
        scheduler = NoiseScheduler(num_timesteps=args.timesteps, schedule_type=args.schedule, device=str(device))
        ddpm = ConditionalDDPM(scheduler=scheduler).to(device)

        cfg_scales = [0.0, 1.0, 2.5, 5.0, 7.5]
        classes_to_test = torch.arange(min(num_classes, 6), device=device)
        test_class_names = [class_names[i] for i in classes_to_test.tolist()]
        shape = (len(classes_to_test), in_channels, args.img_size, args.img_size)

        # Fix starting noise so we observe pure guidance effect on identical trajectories
        fixed_noise = torch.randn(shape, device=device)

        samples_by_cfg = {}
        print(f"[+] Performing Classifier-Free Guidance sweep across scales: {cfg_scales}...")
        for scale in cfg_scales:
            # Override starting noise
            torch.manual_seed(42)
            s = ddpm.sample(model=model, shape=shape, classes=classes_to_test, cfg_scale=scale, progress_bar=False)
            samples_by_cfg[scale] = s

        cfg_plot_path = os.path.join(args.out_dir, f"cfg_scale_sweep_{args.dataset}.png")
        plot_cfg_comparison(samples_by_cfg, test_class_names, cfg_plot_path)
        print(f"[+] Saved CFG sweep visual comparison to {cfg_plot_path}")

    # -------------------------------------------------------------
    # Mode 4: Reward Guidance Steering
    # -------------------------------------------------------------
    if args.mode in ["reward", "all"]:
        scheduler = NoiseScheduler(num_timesteps=args.timesteps, schedule_type=args.schedule, device=str(device))
        ddpm = ConditionalDDPM(scheduler=scheduler).to(device)

        reward_types = {
            "brightness": BrightnessReward(target_brightness=0.85),
            "contrast": ContrastReward(),
            "symmetry": SymmetryReward(),
        }
        reward_fn = reward_types.get(args.reward_type, BrightnessReward(target_brightness=0.85))
        reward_weights = [0.0, 50.0, 150.0, 300.0]

        target_classes = torch.tensor([0, 1, 2, 3], device=device)
        shape = (len(target_classes), in_channels, args.img_size, args.img_size)

        print(f"[+] Running Reward Guidance synthesis with objective '{args.reward_type}' across weights: {reward_weights}...")
        samples_by_weight = {}
        for w in reward_weights:
            torch.manual_seed(123)
            s = ddpm.sample(
                model=model,
                shape=shape,
                classes=target_classes,
                cfg_scale=2.5,
                reward_fn=reward_fn,
                reward_weight=w,
                progress_bar=False,
            )
            samples_by_weight[w] = s

        reward_plot_path = os.path.join(args.out_dir, f"reward_guidance_{args.reward_type}.png")
        plot_reward_comparison(samples_by_weight, reward_name=f"Objective: {args.reward_type.capitalize()}", filepath=reward_plot_path)
        print(f"[+] Saved Reward Guidance visual comparison to {reward_plot_path}")

    # -------------------------------------------------------------
    # Mode 5: Denoising Trajectory Strip
    # -------------------------------------------------------------
    if args.mode in ["trajectory", "all"]:
        scheduler = NoiseScheduler(num_timesteps=args.timesteps, schedule_type=args.schedule, device=str(device))
        ddpm = ConditionalDDPM(scheduler=scheduler).to(device)

        sample_classes = torch.tensor([0, 1, 2, 3, 4], device=device)
        shape = (len(sample_classes), in_channels, args.img_size, args.img_size)

        print(f"[+] Capturing step-by-step reverse diffusion trajectory...")
        _, trajectory = ddpm.sample(
            model=model,
            shape=shape,
            classes=sample_classes,
            cfg_scale=3.0,
            return_all_timesteps=True,
        )

        # Select 8 evenly spaced checkpoints along trajectory
        num_saved = len(trajectory)
        sample_indices = [int(idx) for idx in torch.linspace(0, num_saved - 1, 8)]
        # Map indices to diffusion timestep t values (T -> 0)
        timesteps_shown = [int(args.timesteps * (1 - i / (num_saved - 1))) for i in sample_indices]
        sampled_traj = [trajectory[i] for i in sample_indices]

        traj_plot_path = os.path.join(args.out_dir, f"denoising_trajectory_strip_{args.schedule}.png")
        plot_denoising_strip(sampled_traj, timesteps_shown, filepath=traj_plot_path, num_samples_to_show=len(sample_classes))
        print(f"[+] Saved step-by-step denoising trajectory to {traj_plot_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Controlled Diffusion Image Generation")
    parser.add_argument("--mode", type=str, default="all",
                        choices=["all", "grid", "schedules_plot", "cfg_sweep", "reward", "trajectory"])
    parser.add_argument("--dataset", type=str, default="fashion_mnist",
                        choices=["fashion_mnist", "mnist", "cifar10", "synthetic"])
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/model_latest.pt")
    parser.add_argument("--img_size", type=int, default=28)
    parser.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine", "sigmoid"])
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--channels", type=str, default="32,64,128")
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--cfg_scale", type=float, default=3.0)
    parser.add_argument("--reward_type", type=str, default="brightness",
                        choices=["brightness", "contrast", "symmetry"])
    parser.add_argument("--num_per_class", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out_dir", type=str, default="./outputs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
