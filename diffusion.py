"""
DDPM Forward and Reverse Diffusion Process
===========================================
Implements the noise schedule, forward noising, and reverse sampling
for denoising diffusion probabilistic models.
"""

import torch
import torch.nn as nn
import numpy as np


class GaussianDiffusion(nn.Module):
    """Standard DDPM with linear noise schedule.

    Args:
        model: Noise-prediction network (e.g., UNet1d)
        timesteps: Number of diffusion steps
        beta_start, beta_end: Linear schedule endpoints
    """

    def __init__(self, model, timesteps=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        self.model = model
        self.timesteps = timesteps

        # Linear noise schedule
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        # Pre-compute useful quantities
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer("posterior_variance", betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod))

    def q_sample(self, x0, t, noise=None):
        """Forward process: add noise to x0 at timestep t."""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None, None]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t][:, None, None]
        return sqrt_alpha * x0 + sqrt_one_minus * noise, noise

    def training_loss(self, x0):
        """Compute simple MSE noise-prediction loss."""
        batch_size = x0.shape[0]
        t = torch.randint(0, self.timesteps, (batch_size,), device=x0.device)
        noise = torch.randn_like(x0)
        x_noisy, _ = self.q_sample(x0, t, noise)
        predicted_noise = self.model(x_noisy, t)
        return nn.functional.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def p_sample(self, x, t_idx):
        """Single reverse step at timestep t_idx."""
        batch_size = x.shape[0]
        t = torch.full((batch_size,), t_idx, device=x.device, dtype=torch.long)

        predicted_noise = self.model(x, t)

        # Compute x_{t-1}
        beta = self.betas[t_idx]
        sqrt_recip_alpha = self.sqrt_recip_alphas[t_idx]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t_idx]

        mean = sqrt_recip_alpha * (x - beta / sqrt_one_minus * predicted_noise)

        if t_idx > 0:
            noise = torch.randn_like(x)
            sigma = torch.sqrt(self.posterior_variance[t_idx])
            return mean + sigma * noise
        return mean

    @torch.no_grad()
    def sample(self, shape, device="cpu"):
        """Full reverse process: generate samples from noise.

        Args:
            shape: (batch, d, W) shape of samples to generate
            device: torch device
        Returns:
            Generated samples of shape (batch, d, W)
        """
        x = torch.randn(shape, device=device)
        for t in reversed(range(self.timesteps)):
            x = self.p_sample(x, t)
        return x

    @torch.no_grad()
    def sample_ddim(self, shape, device="cpu", steps=50):
        """DDIM sampling for faster generation.

        Args:
            shape: (batch, d, W) shape of samples to generate
            device: torch device
            steps: Number of DDIM steps (fewer = faster)
        Returns:
            Generated samples
        """
        # Subsequence of timesteps
        step_size = self.timesteps // steps
        timesteps = list(range(0, self.timesteps, step_size))
        timesteps = list(reversed(timesteps))

        x = torch.randn(shape, device=device)

        for i in range(len(timesteps)):
            t_cur = timesteps[i]
            t = torch.full((shape[0],), t_cur, device=device, dtype=torch.long)

            predicted_noise = self.model(x, t)

            alpha_cur = self.alphas_cumprod[t_cur]
            alpha_prev = self.alphas_cumprod[timesteps[i + 1]] if i + 1 < len(timesteps) else torch.tensor(1.0)

            # Predict x0
            x0_pred = (x - torch.sqrt(1 - alpha_cur) * predicted_noise) / torch.sqrt(alpha_cur)

            # DDIM deterministic step
            x = torch.sqrt(alpha_prev) * x0_pred + torch.sqrt(1 - alpha_prev) * predicted_noise

        return x
