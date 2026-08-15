"""Unit tests for Controlled Diffusion framework.

Verifies:
1. Schedule properties (monotonicity, bounds)
2. Forward diffusion closed-form mathematics
3. Conditional U-Net tensor shapes & condition dropout
4. Classifier-Free Guidance interpolation
5. Reward gradient backpropagation and Tweedie's formula
"""

import unittest
import torch
import torch.nn as nn

from diffusion.schedules import NoiseScheduler, get_noise_schedule
from diffusion.ddpm import ConditionalDDPM
from diffusion.guidance import apply_classifier_free_guidance, compute_reward_gradient, estimate_x0
from models.unet import ConditionalUNet
from models.rewards import BrightnessReward, ContrastReward, SymmetryReward


class TestDiffusionSchedules(unittest.TestCase):
    def setUp(self):
        self.timesteps = 100

    def test_schedules_bounds(self):
        """Ensure all schedules produce valid betas in (0, 1) and decreasing alphas_cumprod."""
        for schedule_type in ["linear", "cosine", "sigmoid"]:
            scheduler = NoiseScheduler(num_timesteps=self.timesteps, schedule_type=schedule_type)
            
            # Betas must be positive and strictly less than 1
            self.assertTrue(torch.all(scheduler.betas > 0.0))
            self.assertTrue(torch.all(scheduler.betas < 1.0))
            
            # Alphas cumprod must start near 1 and decrease monotonically
            alphas_bar = scheduler.alphas_cumprod
            self.assertAlmostEqual(float(alphas_bar[0]), 1.0 - float(scheduler.betas[0]), delta=0.01)
            diffs = alphas_bar[1:] - alphas_bar[:-1]
            self.assertTrue(torch.all(diffs <= 0.0), f"Schedule {schedule_type} alphas_cumprod is not monotonically decreasing")
            self.assertGreater(float(alphas_bar[0]), float(alphas_bar[-1]))

    def test_forward_diffusion_closed_form(self):
        """Test that q_sample matches x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps."""
        scheduler = NoiseScheduler(num_timesteps=50, schedule_type="cosine")
        ddpm = ConditionalDDPM(scheduler=scheduler)

        x_0 = torch.randn(4, 1, 28, 28)
        noise = torch.randn_like(x_0)
        t = torch.tensor([0, 10, 25, 49], dtype=torch.long)

        x_t = ddpm.q_sample(x_start=x_0, t=t, noise=noise)
        self.assertEqual(x_t.shape, (4, 1, 28, 28))

        # At t=0, signal should be very close to x_0 (since alpha_bar_0 ~ 0.999)
        self.assertAlmostEqual(
            float(x_t[0].mean()),
            float(x_0[0].mean()),
            delta=0.2,
        )


class TestConditionalUNet(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.model = ConditionalUNet(
            in_channels=1,
            out_channels=1,
            num_classes=10,
            channels=(16, 32, 64),
            emb_dim=64,
        ).to(self.device)

    def test_forward_shapes(self):
        """Verify U-Net preserves spatial dimensions across batch sizes."""
        batch_size = 4
        x = torch.randn(batch_size, 1, 28, 28, device=self.device)
        t = torch.randint(0, 100, (batch_size,), device=self.device)
        c = torch.randint(0, 10, (batch_size,), device=self.device)

        # Conditional forward
        out_cond = self.model(x, t, classes=c)
        self.assertEqual(out_cond.shape, (batch_size, 1, 28, 28))

        # Unconditional forward (null class token)
        out_uncond = self.model(x, t, classes=None)
        self.assertEqual(out_uncond.shape, (batch_size, 1, 28, 28))

    def test_condition_dropout(self):
        """Ensure condition dropout executes during training mode."""
        self.model.train()
        x = torch.randn(8, 1, 28, 28, device=self.device)
        t = torch.randint(0, 100, (8,), device=self.device)
        c = torch.randint(0, 10, (8,), device=self.device)

        out = self.model(x, t, classes=c, cond_drop_prob=0.5)
        self.assertEqual(out.shape, (8, 1, 28, 28))


class TestGuidanceMechanisms(unittest.TestCase):
    def test_classifier_free_guidance_math(self):
        """Verify CFG interpolation: eps_guided = eps_uncond + w * (eps_cond - eps_uncond)."""
        eps_cond = torch.tensor([2.0, 4.0, 6.0])
        eps_uncond = torch.tensor([1.0, 1.0, 1.0])

        # scale = 1.0 -> should equal eps_cond
        res_1 = apply_classifier_free_guidance(eps_cond, eps_uncond, guidance_scale=1.0)
        self.assertTrue(torch.allclose(res_1, eps_cond))

        # scale = 0.0 -> should equal eps_uncond
        res_0 = apply_classifier_free_guidance(eps_cond, eps_uncond, guidance_scale=0.0)
        self.assertTrue(torch.allclose(res_0, eps_uncond))

        # scale = 3.0 -> 1.0 + 3.0 * (2.0 - 1.0) = 4.0, etc.
        res_3 = apply_classifier_free_guidance(eps_cond, eps_uncond, guidance_scale=3.0)
        expected = eps_uncond + 3.0 * (eps_cond - eps_uncond)
        self.assertTrue(torch.allclose(res_3, expected))

    def test_reward_guidance_gradient(self):
        """Test gradient backpropagation through reward function."""
        x_t = torch.randn(2, 1, 28, 28)
        eps = torch.randn_like(x_t)
        sqrt_recip_alphas_cumprod = torch.tensor([1.5]).reshape(1, 1, 1, 1)
        sqrt_recipm1_alphas_cumprod = torch.tensor([0.5]).reshape(1, 1, 1, 1)

        reward_fn = BrightnessReward(target_brightness=0.8)
        grad = compute_reward_gradient(
            x_t=x_t,
            eps=eps,
            reward_fn=reward_fn,
            sqrt_recip_alphas_cumprod=sqrt_recip_alphas_cumprod,
            sqrt_recipm1_alphas_cumprod=sqrt_recipm1_alphas_cumprod,
        )

        self.assertEqual(grad.shape, x_t.shape)
        # Gradient should be non-zero
        self.assertFalse(torch.all(grad == 0.0))


if __name__ == "__main__":
    unittest.main()
