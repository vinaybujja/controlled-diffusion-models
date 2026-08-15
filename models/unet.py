"""Time-conditioned and Class-conditioned U-Net architecture for Diffusion Models.

Includes:
- Sinusoidal Timestep Embeddings
- Class Label Embeddings with learned Null Token for Classifier-Free Guidance (CFG)
- Residual Convolutional Blocks with GroupNorm and SiLU
- Self-Attention mechanisms in the bottleneck and intermediate layers
"""

import math
from typing import Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal positional embeddings for diffusion timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """Residual block with time + condition embedding projection."""

    def __init__(self, in_channels: int, out_channels: int, emb_dim: int, num_groups: int = 8):
        super().__init__()
        # Adjust num_groups if channel count is smaller
        g_in = min(num_groups, in_channels)
        g_out = min(num_groups, out_channels)

        self.norm1 = nn.GroupNorm(g_in, in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.norm2 = nn.GroupNorm(g_out, out_channels)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # Time/Condition projection layer
        self.emb_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, out_channels),
        )

        # Residual shortcut if channel dimensions differ
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        # Project embedding and add along channel dimension
        emb_out = self.emb_proj(emb)[:, :, None, None]
        h = h + emb_out
        h = self.conv2(self.act2(self.norm2(h)))
        return h + self.shortcut(x)


class SelfAttentionBlock(nn.Module):
    """Spatial multi-head self-attention block."""

    def __init__(self, channels: int, num_heads: int = 4, num_groups: int = 8):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        g = min(num_groups, channels)
        self.norm = nn.GroupNorm(g, channels)
        self.mha = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        norm_x = self.norm(x)
        # Reshape to (Batch, Sequence_length, Channels)
        flat_x = norm_x.view(b, c, h * w).transpose(1, 2)
        attn_out, _ = self.mha(flat_x, flat_x, flat_x)
        # Reshape back to (Batch, Channels, Height, Width)
        attn_out = attn_out.transpose(1, 2).view(b, c, h, w)
        return x + attn_out


class ConditionalUNet(nn.Module):
    """Lightweight & high-performance Conditional U-Net for Diffusion."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        num_classes: int = 10,
        channels: Sequence[int] = (32, 64, 128),
        emb_dim: int = 128,
        attn_resolutions: Sequence[int] = (1,),  # Apply attention at lower resolution
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_classes = num_classes
        self.null_class_idx = num_classes  # Index reserved for null / unconditional token

        # 1. Timestep embedding MLP
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(emb_dim),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        # 2. Class condition embedding (includes 1 extra index for unconditional null token)
        self.class_embed = nn.Embedding(num_classes + 1, emb_dim)

        # 3. Initial input convolution
        self.init_conv = nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1)

        # 4. Encoder (Downsampling) path
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        curr_c = channels[0]

        for i, c in enumerate(channels):
            res_block = ResidualBlock(curr_c, c, emb_dim)
            has_attn = i in attn_resolutions
            attn_block = SelfAttentionBlock(c) if has_attn else nn.Identity()
            self.down_blocks.append(nn.ModuleList([res_block, attn_block]))
            
            # Downsample if not last block
            if i < len(channels) - 1:
                self.down_samples.append(nn.Conv2d(c, c, kernel_size=4, stride=2, padding=1))
            else:
                self.down_samples.append(nn.Identity())
            curr_c = c

        # 5. Bottleneck / Middle path
        self.mid_block1 = ResidualBlock(channels[-1], channels[-1], emb_dim)
        self.mid_attn = SelfAttentionBlock(channels[-1])
        self.mid_block2 = ResidualBlock(channels[-1], channels[-1], emb_dim)

        # 6. Decoder (Upsampling) path
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        
        curr_c = channels[-1]
        for i in range(len(channels)):
            target_c = channels[len(channels) - 1 - i]
            # When upsampling from previous stage (except stage 0)
            if i > 0:
                self.up_samples.append(
                    nn.ConvTranspose2d(curr_c, curr_c, kernel_size=4, stride=2, padding=1)
                )
            else:
                self.up_samples.append(nn.Identity())

            # Skip connection popped from encoder has `target_c` channels
            in_c = curr_c + target_c
            out_c = target_c
            res_block = ResidualBlock(in_c, out_c, emb_dim)
            has_attn = (len(channels) - 1 - i) in attn_resolutions
            attn_block = SelfAttentionBlock(out_c) if has_attn else nn.Identity()
            self.up_blocks.append(nn.ModuleList([res_block, attn_block]))
            curr_c = out_c

        # 7. Final output head
        self.final_norm = nn.GroupNorm(min(8, channels[0]), channels[0])
        self.final_act = nn.SiLU()
        self.final_conv = nn.Conv2d(channels[0], out_channels, kernel_size=3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        classes: Optional[torch.Tensor] = None,
        cond_drop_prob: float = 0.0,
    ) -> torch.Tensor:
        """Forward pass for conditional noise prediction.

        Args:
            x: Input noisy image tensor (Batch, Channels, Height, Width)
            timesteps: 1D tensor of integer timesteps (Batch,)
            classes: 1D tensor of integer class indices (Batch,) or None
            cond_drop_prob: Probability of replacing class token with null token for CFG training

        Returns:
            Predicted noise epsilon_theta (Batch, Channels, Height, Width)
        """
        b = x.shape[0]

        # 1. Compute time embeddings
        t_emb = self.time_embed(timesteps)

        # 2. Compute class embeddings
        if classes is None:
            # All null tokens
            classes = torch.full((b,), self.null_class_idx, dtype=torch.long, device=x.device)
        elif self.training and cond_drop_prob > 0.0:
            # Random condition dropout for Classifier-Free Guidance training
            drop_mask = torch.rand(b, device=x.device) < cond_drop_prob
            classes = torch.where(
                drop_mask,
                torch.tensor(self.null_class_idx, device=x.device),
                classes,
            )

        c_emb = self.class_embed(classes)

        # Combined condition vector
        cond_emb = t_emb + c_emb

        # 3. Initial convolution
        h = self.init_conv(x)
        skips = [h]

        # 4. Encoder path
        for i, (res_block, attn_block) in enumerate(self.down_blocks):
            h = res_block(h, cond_emb)
            h = attn_block(h)
            skips.append(h)
            h = self.down_samples[i](h)

        # 5. Bottleneck path
        h = self.mid_block1(h, cond_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, cond_emb)

        # 6. Decoder path
        for i, (res_block, attn_block) in enumerate(self.up_blocks):
            h = self.up_samples[i](h)
            skip = skips.pop()
            # Match spatial dimensions if any mismatch
            if h.shape[2:] != skip.shape[2:]:
                h = F.interpolate(h, size=skip.shape[2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            h = res_block(h, cond_emb)
            h = attn_block(h)

        # 7. Final output projection
        h = self.final_conv(self.final_act(self.final_norm(h)))
        return h
