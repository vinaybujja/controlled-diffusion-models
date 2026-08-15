"""Training script for Conditional DDPM with Classifier-Free Guidance.

Supports:
- Multi-dataset training (Fashion-MNIST, MNIST, CIFAR-10, Synthetic shapes)
- Multi-schedule selection (Linear, Cosine, Sigmoid)
- Random condition dropout (p_uncond) for CFG training
- Automatic checkpointing and intermediate sample grid generation
"""

import argparse
import os
import time
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from diffusion.schedules import NoiseScheduler
from diffusion.ddpm import ConditionalDDPM
from models.unet import ConditionalUNet
from utils.datasets import get_dataset, get_class_names
from utils.visualization import save_image_grid


def train(args):
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    print(f"[+] Initializing training on device: {device}")

    # 1. Dataset & DataLoader
    dataset, in_channels, img_size, num_classes = get_dataset(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        train=True,
        img_size=args.img_size,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    class_names = get_class_names(args.dataset)
    print(f"[+] Loaded {len(dataset)} training samples across {num_classes} classes.")

    # 2. Noise Scheduler & Diffusion Engine
    scheduler = NoiseScheduler(
        num_timesteps=args.timesteps,
        schedule_type=args.schedule,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        device=str(device),
    )
    ddpm = ConditionalDDPM(scheduler=scheduler).to(device)

    # 3. Conditional U-Net Model
    channel_list = [int(c) for c in args.channels.split(",")]
    model = ConditionalUNet(
        in_channels=in_channels,
        out_channels=in_channels,
        num_classes=num_classes,
        channels=channel_list,
        emb_dim=args.emb_dim,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[+] Model initialized with {total_params:,} trainable parameters.")

    # 4. Optimizer & Loss
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

    os.makedirs(args.save_dir, exist_ok=True)
    sample_dir = os.path.join(args.save_dir, "samples")
    os.makedirs(sample_dir, exist_ok=True)

    # 5. Training Loop
    print(f"[+] Starting training for {args.epochs} epochs with '{args.schedule}' schedule...")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}")

        for step, (x_batch, y_batch) in enumerate(pbar):
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            b = x_batch.shape[0]

            # Sample random timesteps uniformly: t in [0, T-1]
            t = torch.randint(0, args.timesteps, (b,), device=device, dtype=torch.long)

            # Compute diffusion loss with CFG condition dropout
            loss = ddpm.p_losses(
                model=model,
                x_start=x_batch,
                t=t,
                classes=y_batch,
                cond_drop_prob=args.cfg_dropout_prob,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "AvgLoss": f"{total_loss / (step + 1):.4f}"})

        lr_scheduler.step()
        avg_loss = total_loss / len(dataloader)
        print(f"[*] Epoch {epoch} completed. Avg Loss: {avg_loss:.5f}")

        # Save checkpoint periodically
        if epoch % args.save_every == 0 or epoch == args.epochs:
            ckpt_path = os.path.join(args.save_dir, f"ddpm_{args.dataset}_{args.schedule}_ep{epoch}.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(args),
                    "loss": avg_loss,
                },
                ckpt_path,
            )
            # Also save as latest
            torch.save(model.state_dict(), os.path.join(args.save_dir, "model_latest.pt"))
            print(f"[+] Saved checkpoint to {ckpt_path}")

        # Generate evaluation sample grid
        if epoch % args.sample_every == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                # Sample 1 item per class with CFG = 3.0
                sample_classes = torch.arange(min(num_classes, 10), device=device)
                sample_shape = (len(sample_classes), in_channels, img_size, img_size)
                generated = ddpm.sample(
                    model=model,
                    shape=sample_shape,
                    classes=sample_classes,
                    cfg_scale=3.0,
                    progress_bar=False,
                )
                sample_grid_path = os.path.join(sample_dir, f"sample_ep{epoch:03d}.png")
                save_image_grid(
                    generated,
                    sample_grid_path,
                    nrow=min(num_classes, 5),
                    title=f"Epoch {epoch} Generated Samples (CFG=3.0)",
                )
                print(f"[+] Saved sample grid to {sample_grid_path}")

    elapsed = time.time() - start_time
    print(f"[+] Training completed in {elapsed / 60:.2f} minutes.")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Conditional DDPM with CFG")
    parser.add_argument("--dataset", type=str, default="fashion_mnist",
                        choices=["fashion_mnist", "mnist", "cifar10", "synthetic"])
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--img_size", type=int, default=28)
    parser.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine", "sigmoid"])
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=0.02)
    parser.add_argument("--channels", type=str, default="32,64,128")
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--cfg_dropout_prob", type=float, default=0.15)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--sample_every", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
