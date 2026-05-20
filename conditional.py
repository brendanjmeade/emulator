"""
Conditional Diffusion with Physics-Based Conditioning
======================================================
Uses PCA mode activation vectors (computed from epicenter location via
distance decay + PCA projection) instead of raw (lon, lat) coordinates.

The condition vector is 32-dim:
  [30 mode activations (scaled by magnitude), mag_norm, day_norm]

This directly tells the model WHICH PCA modes should jump, eliminating
the need to learn the spatial mapping from data.

Usage:
    from emulator.conditional import generate_scenario, Scenario

    result = generate_scenario("nankai", magnitude=8.5)
    result = generate_scenario(
        Scenario(event_lon=135.0, event_lat=33.0, event_mag=8.5, event_day=200),
    )
"""

import torch
import numpy as np
from dataclasses import dataclass

from emulator.data import PCAWindowDataset, load_pca_results
from emulator.unet1d import UNet1d
from emulator.diffusion import GaussianDiffusion
from emulator.labels import (
    COND_DIM, PCAConditioner, null_condition,
)


# ── Predefined epicenters for common scenarios ────────────────────────

EPICENTERS = {
    "nankai":       (135.0, 33.0),   # Nankai Trough (central)
    "tonankai":     (137.0, 33.5),   # Tonankai segment
    "tokai":        (138.5, 34.5),   # Tokai segment
    "tohoku":       (143.0, 38.0),   # 2011 Tohoku epicenter region
    "noto":         (137.2, 37.5),   # 2024 Noto earthquake region
    "kumamoto":     (130.8, 32.8),   # 2016 Kumamoto
    "hokkaido":     (143.8, 42.2),   # Tokachi-oki region
    "hyuganada":    (131.7, 31.7),   # Hyuga-nada (SW of Kyushu)
    "sagami":       (139.5, 35.0),   # Sagami Trough (1923 Kanto region)
}


@dataclass
class Scenario:
    """Defines an earthquake scenario for conditional generation."""
    event_lon: float = 135.0
    event_lat: float = 33.0
    event_mag: float = 8.0
    event_day: int = 256
    name: str = ""

    @classmethod
    def from_name(cls, name: str, magnitude: float = 8.0, event_day: int = 256):
        if name.lower() not in EPICENTERS:
            available = ", ".join(EPICENTERS.keys())
            raise ValueError(f"Unknown epicenter '{name}'. Available: {available}")
        lon, lat = EPICENTERS[name.lower()]
        return cls(event_lon=lon, event_lat=lat, event_mag=magnitude,
                   event_day=event_day, name=name)

    @classmethod
    def quiet(cls):
        return cls(event_mag=0.0, name="quiet")

    def to_condition_vector(self, window_size: int = 512,
                            conditioner: "PCAConditioner | None" = None) -> np.ndarray:
        """Convert to (32,) physics-based condition vector."""
        if self.event_mag == 0.0:
            return null_condition()
        if conditioner is None:
            conditioner = PCAConditioner()
        return conditioner.condition_for(
            self.event_lon, self.event_lat, self.event_mag,
            self.event_day, window_size,
        )

    def describe(self):
        if self.event_mag == 0.0:
            return "Quiet (interseismic only)"
        region = self.name or f"({self.event_lat:.1f}N, {self.event_lon:.1f}E)"
        return f"M{self.event_mag:.1f} at {region}, day {self.event_day}"


class ConditionalDiffusion:
    """Wraps a conditional GaussianDiffusion for classifier-free guided sampling."""

    def __init__(self, diffusion, guidance_scale=3.0):
        self.diffusion = diffusion
        self.guidance_scale = guidance_scale

    @torch.no_grad()
    def p_sample_cfg(self, x, t_idx, cond):
        batch_size = x.shape[0]
        t = torch.full((batch_size,), t_idx, device=x.device, dtype=torch.long)

        eps_cond = self.diffusion.model(x, t, cond)
        eps_uncond = self.diffusion.model(x, t, None)
        eps = eps_uncond + self.guidance_scale * (eps_cond - eps_uncond)

        d = self.diffusion
        beta = d.betas[t_idx]
        sqrt_recip_alpha = d.sqrt_recip_alphas[t_idx]
        sqrt_one_minus = d.sqrt_one_minus_alphas_cumprod[t_idx]
        mean = sqrt_recip_alpha * (x - beta / sqrt_one_minus * eps)

        if t_idx > 0:
            noise = torch.randn_like(x)
            sigma = torch.sqrt(d.posterior_variance[t_idx])
            return mean + sigma * noise
        return mean

    @torch.no_grad()
    def sample(self, cond, shape, device="cpu"):
        x = torch.randn(shape, device=device)
        cond = cond.to(device)
        for t in reversed(range(self.diffusion.timesteps)):
            x = self.p_sample_cfg(x, t, cond)
        return x

    @torch.no_grad()
    def sample_ddim_cfg(self, cond, shape, device="cpu", steps=50):
        d = self.diffusion
        step_size = d.timesteps // steps
        timesteps = list(reversed(range(0, d.timesteps, step_size)))

        x = torch.randn(shape, device=device)
        cond = cond.to(device)

        for i in range(len(timesteps)):
            t_cur = timesteps[i]
            t = torch.full((shape[0],), t_cur, device=device, dtype=torch.long)

            eps_cond = d.model(x, t, cond)
            eps_uncond = d.model(x, t, None)
            eps = eps_uncond + self.guidance_scale * (eps_cond - eps_uncond)

            alpha_cur = d.alphas_cumprod[t_cur]
            alpha_prev = d.alphas_cumprod[timesteps[i + 1]] if i + 1 < len(timesteps) else torch.tensor(1.0)

            x0_pred = (x - torch.sqrt(1 - alpha_cur) * eps) / torch.sqrt(alpha_cur)
            x = torch.sqrt(alpha_prev) * x0_pred + torch.sqrt(1 - alpha_prev) * eps

        return x


# ── Model loading ─────────────────────────────────────────────────────

def _remap_state_dict(state_dict, model_state_dict):
    """Remap checkpoint keys to match the local model."""
    remapped = {}
    for key, value in state_dict.items():
        if key in model_state_dict:
            remapped[key] = value
        else:
            for prefix in ["down_samples", "up_samples"]:
                if key.startswith(prefix) and ".conv." not in key:
                    parts = key.split(".", 2)
                    new_key = f"{parts[0]}.{parts[1]}.conv.{parts[2]}"
                    if new_key in model_state_dict:
                        remapped[new_key] = value
                        break
            else:
                new_key = key.replace(".conv.", ".")
                if new_key in model_state_dict:
                    remapped[new_key] = value
                else:
                    remapped[key] = value
    return remapped


def load_conditional_model(checkpoint_path="emulator/checkpoints_cond/cond_best.pt", device="cpu"):
    """Load a trained conditional diffusion model."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt["dataset_config"]

    model = UNet1d(
        in_channels=config["d"],
        base_channels=config.get("base_channels", 32),
        channel_mults=tuple(config.get("channel_mults", (1, 2, 2))),
        attn_levels=tuple(config.get("attn_levels", (2,))),
        cond_dim=config.get("cond_dim", COND_DIM),
    ).to(device)

    state_dict = _remap_state_dict(ckpt["ema_model"], model.state_dict())
    model.load_state_dict(state_dict)
    model.eval()

    diffusion = GaussianDiffusion(model).to(device)
    return diffusion, config


# ── High-level API ────────────────────────────────────────────────────

def generate_scenario(
    scenario,
    n_samples=4,
    guidance_scale=3.0,
    ddim_steps=50,
    checkpoint_path="emulator/checkpoints_cond/cond_best.pt",
    device="cpu",
):
    """Generate synthetic GNSS time series for a given earthquake scenario.

    Args:
        scenario: Scenario object or str (name from EPICENTERS)
        n_samples: Number of synthetic realizations
        guidance_scale: CFG strength (1=none, 3=moderate, 7=strong)
        ddim_steps: DDIM denoising steps
        checkpoint_path: Path to trained conditional model
        device: "cpu" or "cuda"

    Returns:
        dict with 'e', 'n', 'h' arrays of shape (n_samples, 600, 512) in mm
    """
    if isinstance(scenario, str):
        scenario = Scenario.from_name(scenario)

    print(f"Scenario: {scenario.describe()}")

    diffusion, config = load_conditional_model(checkpoint_path, device)
    cond_diffusion = ConditionalDiffusion(diffusion, guidance_scale=guidance_scale)

    # Build physics-based condition vector
    conditioner = PCAConditioner()
    cond_vec = scenario.to_condition_vector(config["window"], conditioner)
    cond = torch.tensor(cond_vec, dtype=torch.float32).unsqueeze(0).expand(n_samples, -1)

    shape = (n_samples, config["d"], config["window"])
    print(f"Generating {n_samples} samples with guidance_scale={guidance_scale}...")
    samples = cond_diffusion.sample_ddim_cfg(cond, shape, device=device, steps=ddim_steps)
    samples_np = samples.cpu().numpy()

    # Project to station space
    dataset = PCAWindowDataset(window=config["window"], stride=1)
    pca = load_pca_results()
    U, mu, sigma = pca["U"], pca["mu"], pca["sigma"]
    n_stations = len(pca["lons"])
    U_t = torch.from_numpy(U).float()

    station_data = []
    for i in range(n_samples):
        x = dataset.inverse_normalize(samples_np[i])
        X_std = (U_t @ torch.from_numpy(x).float()).numpy()
        station_data.append(X_std * sigma + mu)

    X_all = np.stack(station_data)

    return {
        "e": X_all[:, :n_stations, :],
        "n": X_all[:, n_stations : 2 * n_stations, :],
        "h": X_all[:, 2 * n_stations : 3 * n_stations, :],
        "lons": pca["lons"],
        "lats": pca["lats"],
        "names": pca["names"],
        "scenario": scenario,
        "pca_samples": samples_np,
    }


# ── CLI ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Predefined epicenters ===")
    for name, (lon, lat) in EPICENTERS.items():
        print(f"  {name:12s}  ({lat:.1f}N, {lon:.1f}E)")

    conditioner = PCAConditioner()
    print("\n=== Physics-based condition vectors ===")
    scenarios = [
        Scenario.from_name("nankai", magnitude=8.5),
        Scenario.from_name("tohoku", magnitude=9.0),
        Scenario.from_name("kumamoto", magnitude=7.0),
        Scenario.quiet(),
    ]
    for s in scenarios:
        vec = s.to_condition_vector(conditioner=conditioner)
        top3 = np.argsort(np.abs(vec[:30]))[::-1][:3]
        print(f"  {s.describe()}")
        print(f"    top modes: {top3+1}, cond_norm: {np.linalg.norm(vec[:30]):.2f}")
