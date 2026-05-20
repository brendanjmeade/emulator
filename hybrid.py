"""
Hybrid Scenario Generator (Augmented PCA)
==========================================
Generates fully synthetic earthquake scenarios:
  1. Diffusion model generates interseismic PCA time series
  2. Coseismic step is injected in PCA space (now works for any
     epicenter because the augmented PCA basis spans diverse
     coseismic spatial patterns)
  3. Project to station space

Usage:
    from emulator.hybrid import generate_hybrid_scenario
    result = generate_hybrid_scenario("nankai", magnitude=8.5)
"""

import numpy as np
import torch

from emulator.data import PCAWindowDataset, load_pca_results
from emulator.unet1d import UNet1d
from emulator.diffusion import GaussianDiffusion
from emulator.conditional import Scenario, EPICENTERS, _remap_state_dict
from emulator.pca_augmented import synthetic_coseismic_field


# Calibration from observed Tohoku M9.08
TOHOKU_MAG = 9.08
POSTSEIS_TAU = 200.0
POSTSEIS_FRAC = 0.17


def build_pca_injection(scenario, pca, dataset, window):
    """Build a (d, W) injection signal in augmented PCA space.

    Computes the coseismic displacement field in station space,
    projects into PCA coefficient space (S*Vt), then creates a
    step + postseismic decay.

    For a perturbation delta (in mm) added to raw data X:
      X' = X + delta
      X'_std = X_std + delta/sigma     (no mu subtraction for perturbation)
      delta_coeffs = U.T @ (delta/sigma)  (in S*Vt space)

    Returns:
        (d, W) array in normalized PCA coefficient space
    """
    U, sigma = pca["U"], pca["sigma"]
    lons, lats = pca["lons"], pca["lats"]
    d = U.shape[1]
    W = window

    # Compute station-space displacement field (mm)
    field = synthetic_coseismic_field(
        scenario.event_lon, scenario.event_lat,
        lons, lats,
        magnitude=scenario.event_mag,
    )

    # Project perturbation into PCA coefficient space
    # delta_coeffs = U.T @ (field / sigma) — no mu, no S scaling
    field_std = field / sigma.squeeze()            # (1800,)
    delta_coeffs = U.T @ field_std                 # (d,) in S*Vt space

    # Build temporal injection: step + postseismic
    injection = np.zeros((d, W), dtype=np.float32)
    event_day = scenario.event_day

    if event_day < W:
        injection[:, event_day:] += delta_coeffs[:, np.newaxis]

        # Postseismic decay
        days_after = np.arange(W - event_day, dtype=np.float32)
        decay = POSTSEIS_FRAC * (1 - np.exp(-days_after / POSTSEIS_TAU))
        injection[:, event_day:] += delta_coeffs[:, np.newaxis] * decay[np.newaxis, :]

    # Convert to dataset's normalized space
    injection_norm = injection / dataset.mode_std.squeeze()[:, np.newaxis]
    return injection_norm


def load_model(checkpoint_path, device="cpu"):
    """Load a trained diffusion model."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt["dataset_config"]

    model = UNet1d(
        in_channels=config["d"],
        base_channels=config.get("base_channels", 32),
        channel_mults=tuple(config.get("channel_mults", (1, 2, 2))),
        attn_levels=tuple(config.get("attn_levels", (2,))),
        cond_dim=config.get("cond_dim", 0),
    ).to(device)

    state_dict = _remap_state_dict(ckpt["ema_model"], model.state_dict())
    model.load_state_dict(state_dict)
    model.eval()

    diffusion = GaussianDiffusion(model).to(device)
    return diffusion, config


def generate_hybrid_scenario(
    scenario,
    n_samples=4,
    postseismic=True,
    checkpoint_path="emulator/checkpoints_cond/cond_best.pt",
    use_real_background=False,
    device="cpu",
    **kwargs,
):
    """Generate synthetic GNSS time series with an injected earthquake.

    Two modes:
      - use_real_background=False (default): Diffusion model generates
        interseismic dynamics, earthquake injected in augmented PCA space.
        Fully synthetic.
      - use_real_background=True: Uses actual pre-Tohoku data as background.
        Guaranteed realistic interseismic but not fully synthetic.

    Args:
        scenario: Scenario object or str (epicenter name)
        n_samples: Number of realizations
        postseismic: Whether to add postseismic decay
        checkpoint_path: Path to trained diffusion model (ignored if use_real_background=True)
        use_real_background: If True, use real data instead of diffusion model
        device: "cpu" or "cuda"
    """
    if isinstance(scenario, str):
        scenario = Scenario.from_name(scenario)

    print(f"Scenario: {scenario.describe()}")

    pca = load_pca_results()
    dataset = PCAWindowDataset(window=512, stride=1)
    window = dataset.window

    if use_real_background:
        # Use real pre-Tohoku data
        print(f"Using {n_samples} real pre-Tohoku windows...")
        tohoku_idx = 2059
        max_start = tohoku_idx - window - 50
        stride = max(max_start // n_samples, window)
        starts = [min(i * stride, max_start - 1) for i in range(n_samples)]
        samples = np.stack([
            dataset.coeffs_norm[:, s:s + window].copy() for s in starts
        ])
    else:
        # Diffusion model generates interseismic dynamics
        print(f"Generating {n_samples} synthetic samples via diffusion model...")
        diffusion, config = load_model(checkpoint_path, device)
        shape = (n_samples, config["d"], window)
        samples = diffusion.sample_ddim(shape, device=device, steps=50).cpu().numpy()

        # Remove any model-generated jumps at event_day
        if scenario.event_mag > 0:
            event_day = scenario.event_day
            smooth_half = 5
            for i in range(n_samples):
                pre = samples[i, :, max(0, event_day - smooth_half):event_day].mean(axis=1)
                post = samples[i, :, event_day:event_day + smooth_half].mean(axis=1)
                samples[i, :, event_day:] -= (post - pre)[:, np.newaxis]

    # Inject earthquake in PCA space
    if scenario.event_mag > 0:
        injection = build_pca_injection(scenario, pca, dataset, window)
        jump_norm = np.linalg.norm(injection)
        print(f"Injecting M{scenario.event_mag:.1f} at day {scenario.event_day} "
              f"(PCA injection norm={jump_norm:.1f})")

        for i in range(n_samples):
            samples[i] += injection

    # Project to station space
    print("Projecting to station space...")
    U_t = torch.from_numpy(pca["U"]).float()
    mu, sigma = pca["mu"], pca["sigma"]
    n_stations = len(pca["lons"])

    station_data = []
    for i in range(n_samples):
        x = dataset.inverse_normalize(samples[i])
        X_std = (U_t @ torch.from_numpy(x).float()).numpy()
        station_data.append(X_std * sigma + mu)

    X_all = np.nan_to_num(np.stack(station_data))

    result = {
        "e": X_all[:, :n_stations, :],
        "n": X_all[:, n_stations:2 * n_stations, :],
        "h": X_all[:, 2 * n_stations:3 * n_stations, :],
        "lons": pca["lons"],
        "lats": pca["lats"],
        "names": pca["names"],
        "scenario": scenario,
        "pca_samples": samples,
    }

    print(f"Generated: {result['e'].shape} per component")
    return result


if __name__ == "__main__":
    from emulator.plot_scenario import plot_time_series, plot_coseismic_map

    # Test with real background first (no model needed)
    for name in ["nankai", "tohoku"]:
        sc = Scenario.from_name(name, magnitude=8.5 if name == "nankai" else 9.0)
        result = generate_hybrid_scenario(sc, use_real_background=True)
        plot_time_series(result, save_path=f"emulator/aug_{name}_ts.png")
        plot_coseismic_map(result, save_path=f"emulator/aug_{name}_map.png")
