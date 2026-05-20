"""
1D U-Net Denoiser for Diffusion Model
======================================
Takes noisy PCA coefficient windows (batch, d, W) and diffusion timestep,
predicts the noise. Uses a standard U-Net with residual blocks, timestep
conditioning via FiLM, and self-attention at the bottleneck.
"""

import math
import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for diffusion timesteps."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class ResBlock1d(nn.Module):
    """Residual block with GroupNorm, SiLU, and FiLM conditioning.

    Supports separate timestep and condition FiLM pathways so that the
    condition signal isn't overwhelmed by the timestep embedding.
    """

    def __init__(self, in_ch, out_ch, time_dim, cond_dim=0):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act = nn.SiLU()

        # FiLM: project time embedding to scale and shift
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch * 2),
        )

        # Separate FiLM for condition — applied after the second conv
        self.cond_film = None
        if cond_dim > 0:
            self.cond_film = nn.Sequential(
                nn.SiLU(),
                nn.Linear(cond_dim, out_ch * 2),
            )

        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb, c_emb=None):
        h = self.act(self.norm1(self.conv1(x)))

        # FiLM from timestep
        scale_shift = self.time_mlp(t_emb)  # (B, 2*out_ch)
        scale, shift = scale_shift.chunk(2, dim=1)
        h = h * (1 + scale[:, :, None]) + shift[:, :, None]

        h = self.act(self.norm2(self.conv2(h)))

        # FiLM from condition (separate pathway, not added to timestep)
        if self.cond_film is not None and c_emb is not None:
            c_scale_shift = self.cond_film(c_emb)
            c_scale, c_shift = c_scale_shift.chunk(2, dim=1)
            h = h * (1 + c_scale[:, :, None]) + c_shift[:, :, None]

        return h + self.skip(x)


class SelfAttention1d(nn.Module):
    """Multi-head self-attention over the sequence dimension."""

    def __init__(self, channels, n_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.attn = nn.MultiheadAttention(channels, n_heads, batch_first=True)

    def forward(self, x):
        # x: (B, C, L) -> (B, L, C) for attention
        h = self.norm(x)
        h = h.transpose(1, 2)
        h, _ = self.attn(h, h, h)
        return x + h.transpose(1, 2)


class Downsample1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.ConvTranspose1d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class UNet1d(nn.Module):
    """1D U-Net for noise prediction in diffusion models.

    Args:
        in_channels: Number of input channels (= d, PCA dimensions)
        base_channels: Base channel count (doubled at each level)
        channel_mults: Channel multipliers per level
        time_dim: Dimension of timestep embedding
        attn_levels: Which levels get self-attention (0-indexed from bottleneck)
        cond_dim: If > 0, accept a condition vector of this size and project
                  it into the timestep embedding for classifier-free guidance.
    """

    def __init__(
        self,
        in_channels=30,
        base_channels=64,
        channel_mults=(1, 2, 4, 4),
        time_dim=128,
        attn_levels=(3,),
        cond_dim=0,
    ):
        super().__init__()
        self.cond_dim = cond_dim

        # Internal condition embedding dimension (projected from raw cond_dim)
        cond_emb_dim = time_dim if cond_dim > 0 else 0

        # Timestep embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim),
        )

        # Condition embedding — projects raw condition to cond_emb_dim
        # This feeds a SEPARATE FiLM pathway in every ResBlock
        self.cond_mlp = None
        if cond_dim > 0:
            self.cond_mlp = nn.Sequential(
                nn.Linear(cond_dim, time_dim),
                nn.SiLU(),
                nn.Linear(time_dim, cond_emb_dim),
            )

        # Input projection
        self.input_conv = nn.Conv1d(in_channels, base_channels, 3, padding=1)

        # Encoder — each level: ResBlock pair + optional attention, then downsample
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        ch = base_channels
        skip_channels = []

        for i, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            self.down_blocks.append(nn.ModuleList([
                ResBlock1d(ch, out_ch, time_dim, cond_dim=cond_emb_dim),
                ResBlock1d(out_ch, out_ch, time_dim, cond_dim=cond_emb_dim),
                SelfAttention1d(out_ch) if i in attn_levels else nn.Identity(),
            ]))
            skip_channels.append(out_ch)
            ch = out_ch
            if i < len(channel_mults) - 1:
                self.down_samples.append(Downsample1d(ch))
            else:
                self.down_samples.append(nn.Identity())

        # Bottleneck
        self.mid_block1 = ResBlock1d(ch, ch, time_dim, cond_dim=cond_emb_dim)
        self.mid_attn = SelfAttention1d(ch)
        self.mid_block2 = ResBlock1d(ch, ch, time_dim, cond_dim=cond_emb_dim)

        # Decoder
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()

        for i in reversed(range(len(channel_mults))):
            out_ch = base_channels * channel_mults[i]
            s_ch = skip_channels.pop()

            if i < len(channel_mults) - 1:
                self.up_samples.append(Upsample1d(ch))
            else:
                self.up_samples.append(nn.Identity())

            self.up_blocks.append(nn.ModuleList([
                ResBlock1d(ch + s_ch, out_ch, time_dim, cond_dim=cond_emb_dim),
                ResBlock1d(out_ch, out_ch, time_dim, cond_dim=cond_emb_dim),
                SelfAttention1d(out_ch) if i in attn_levels else nn.Identity(),
            ]))
            ch = out_ch

        # Output projection
        self.output_conv = nn.Sequential(
            nn.GroupNorm(min(8, ch), ch),
            nn.SiLU(),
            nn.Conv1d(ch, in_channels, 1),
        )

    def forward(self, x, t, cond=None):
        """
        Args:
            x: (B, d, W) noisy PCA coefficients
            t: (B,) integer diffusion timesteps
            cond: (B, cond_dim) optional condition vector. If None and cond_dim > 0,
                  treated as unconditional (no condition FiLM applied).
        Returns:
            (B, d, W) predicted noise
        """
        t_emb = self.time_mlp(t)  # (B, time_dim)

        # Compute condition embedding (separate from timestep)
        c_emb = None
        if self.cond_mlp is not None and cond is not None:
            c_emb = self.cond_mlp(cond)  # (B, cond_emb_dim)

        h = self.input_conv(x)

        # Encoder
        skips = []
        for (res1, res2, attn), down in zip(self.down_blocks, self.down_samples):
            h = res1(h, t_emb, c_emb)
            h = res2(h, t_emb, c_emb)
            if not isinstance(attn, nn.Identity):
                h = attn(h)
            skips.append(h)
            h = down(h)

        # Bottleneck
        h = self.mid_block1(h, t_emb, c_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb, c_emb)

        # Decoder
        for (res1, res2, attn), up in zip(self.up_blocks, self.up_samples):
            h = up(h)
            skip = skips.pop()
            if h.shape[-1] != skip.shape[-1]:
                h = torch.nn.functional.pad(h, (0, skip.shape[-1] - h.shape[-1]))
            h = torch.cat([h, skip], dim=1)
            h = res1(h, t_emb, c_emb)
            h = res2(h, t_emb, c_emb)
            if not isinstance(attn, nn.Identity):
                h = attn(h)

        return self.output_conv(h)


if __name__ == "__main__":
    model = UNet1d(in_channels=30)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"UNet1d parameters: {n_params:,}")

    x = torch.randn(2, 30, 512)
    t = torch.randint(0, 1000, (2,))
    out = model(x, t)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")
