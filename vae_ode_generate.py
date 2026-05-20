"""
VAE + Neural ODE Inference API
================================
Generates fully synthetic GNSS time series using the trained VAE
(spatial representation) and Neural ODE (temporal dynamics + jumps).

No PCA. No diffusion model. No prescribed physics injection.
The spatial pattern of earthquakes is LEARNED by the jump function.

Usage:
    from emulator.vae_ode_generate import generate_scenario, generate_long_run
    result = generate_scenario("nankai", magnitude=8.5)
    result = generate_long_run(years=100)
"""

import numpy as np
import torch

from emulator.vae_data import GNSSSnapshotDataset
from emulator.vae_model import SpatialVAE
from emulator.neural_ode import LatentODEModel
from emulator.conditional import Scenario, EPICENTERS
from emulator.longrun import generate_catalog, DEFAULT_ZONES, SyntheticCatalog


def load_models(vae_path="emulator/vae_checkpoints/vae_best.pt",
                ode_path="emulator/ode_checkpoints/ode_best.pt",
                device="cpu"):
    """Load trained VAE and ODE models."""
    # VAE
    vae_ckpt = torch.load(vae_path, map_location=device, weights_only=False)
    vae_config = vae_ckpt["config"]
    vae = SpatialVAE(
        n_stations=vae_config["n_stations"],
        latent_dim=vae_config["latent_dim"],
    ).to(device)
    vae.load_state_dict(vae_ckpt["ema_model"])
    vae.eval()

    # ODE
    ode_ckpt = torch.load(ode_path, map_location=device, weights_only=False)
    ode_config = ode_ckpt["config"]
    ode_model = LatentODEModel(
        latent_dim=ode_config["latent_dim"],
        hidden_dim=ode_config.get("ode_hidden", 128),
        jump_hidden_dim=ode_config.get("jump_hidden", 64),
    ).to(device)
    ode_model.load_state_dict(ode_ckpt["ema_model"])
    ode_model.eval()

    return vae, ode_model, vae_config


def _normalize_eq_cond(scenario):
    """Convert a Scenario to normalized (3,) condition for the jump function."""
    return torch.tensor([
        (scenario.event_lon - 125.0) / 25.0,
        (scenario.event_lat - 24.0) / 22.0,
        (scenario.event_mag - 5.5) / 4.0,
    ], dtype=torch.float32)


def _decode_trajectory(vae, z_trajectory, dataset, device):
    """Decode a latent trajectory to station-space displacements.

    Args:
        z_trajectory: (T, latent_dim) numpy array
        dataset: GNSSSnapshotDataset for inverse transform and coords

    Returns:
        e, n, h: (n_stations, T) arrays in mm
    """
    coords_t = torch.tensor(dataset.coords, device=device).unsqueeze(0)
    batch_size = 256

    all_x = []
    with torch.no_grad():
        for i in range(0, len(z_trajectory), batch_size):
            z_batch = torch.tensor(z_trajectory[i:i + batch_size],
                                   dtype=torch.float32, device=device)
            coords_batch = coords_t.expand(z_batch.shape[0], -1, -1)
            x_hat = vae.decode(z_batch, coords_batch)  # (B, 600, 3)
            all_x.append(x_hat.cpu().numpy())

    x_all = np.concatenate(all_x, axis=0)  # (T, 600, 3)

    # Inverse transform: x_all is standardized, convert to mm
    x_mm = dataset.inverse_transform(x_all)  # (T, 600, 3)

    e = x_mm[:, :, 0].T  # (600, T)
    n = x_mm[:, :, 1].T
    h = x_mm[:, :, 2].T

    return np.nan_to_num(e), np.nan_to_num(n), np.nan_to_num(h)


def generate_scenario(
    scenario,
    n_samples=4,
    total_days=512,
    vae_path="emulator/vae_checkpoints/vae_best.pt",
    ode_path="emulator/ode_checkpoints/ode_best.pt",
    device="cpu",
    **kwargs,
):
    """Generate synthetic GNSS time series for an earthquake scenario.

    Fully learned: VAE encodes spatial patterns, Neural ODE generates
    temporal dynamics, jump function produces location-specific coseismic
    displacements.

    Args:
        scenario: Scenario object or str (epicenter name)
        n_samples: Number of independent realizations
        total_days: Length of each time series in days

    Returns:
        dict with 'e', 'n', 'h' of shape (n_samples, 600, total_days)
    """
    if isinstance(scenario, str):
        scenario = Scenario.from_name(scenario)

    print(f"Scenario: {scenario.describe()}")
    print(f"Method: VAE + Neural ODE (fully learned)")

    vae, ode_model, config = load_models(vae_path, ode_path, device)
    dataset = GNSSSnapshotDataset()
    latent_dim = config["latent_dim"]

    # Normalize time to [0, 1] for ODE integration
    t_norm = total_days / 7233.0  # normalize to training time scale
    dt = t_norm / total_days

    results_e, results_n, results_h = [], [], []

    for s in range(n_samples):
        # Sample initial state from prior
        z0 = torch.randn(1, latent_dim, device=device)

        # Build earthquake event list
        eq_times = []
        eq_conds = []
        if scenario.event_mag > 0:
            eq_t = scenario.event_day * dt  # normalized time
            eq_times.append(eq_t)
            eq_conds.append(_normalize_eq_cond(scenario).unsqueeze(0).to(device))

        # Integrate ODE with jumps
        with torch.no_grad():
            z_traj, times = ode_model.integrate_with_jumps(
                z0, t_norm, eq_times, eq_conds, dt=dt, method="rk4",
            )
        z_np = z_traj.squeeze(1).cpu().numpy()  # (total_days, latent_dim)

        # Decode to station space
        e, n, h = _decode_trajectory(vae, z_np, dataset, device)
        results_e.append(e)
        results_n.append(n)
        results_h.append(h)

    result = {
        "e": np.stack(results_e),   # (n_samples, 600, total_days)
        "n": np.stack(results_n),
        "h": np.stack(results_h),
        "lons": dataset.lons,
        "lats": dataset.lats,
        "names": dataset.names,
        "scenario": scenario,
    }

    print(f"Generated: {result['e'].shape} per component")
    return result


def generate_long_run(
    years=100,
    mmin=6.0,
    mmax=9.5,
    b=1.0,
    zones=None,
    vae_path="emulator/vae_checkpoints/vae_best.pt",
    ode_path="emulator/ode_checkpoints/ode_best.pt",
    device="cpu",
):
    """Generate a multi-decade synthetic GNSS time series.

    Single continuous ODE integration — no windowing or stitching.

    Args:
        years: Duration in years
        mmin, mmax, b: GR distribution parameters
        zones: Seismogenic zones (see longrun.py DEFAULT_ZONES)
    """
    total_days = int(years * 365.25)
    print(f"=== Generating {years}-year synthetic GNSS (VAE + Neural ODE) ===")

    # Generate earthquake catalog
    catalog = generate_catalog(years, mmin, mmax, b, zones)

    # Load models
    vae, ode_model, config = load_models(vae_path, ode_path, device)
    dataset = GNSSSnapshotDataset()
    latent_dim = config["latent_dim"]

    # Normalize time
    t_norm = total_days / 7233.0
    dt = t_norm / total_days

    # Build earthquake events
    eq_times = [(t * dt) for t in catalog.times_days]
    eq_conds = []
    for i in range(len(catalog.magnitudes)):
        c = torch.tensor([
            (catalog.lons[i] - 125.0) / 25.0,
            (catalog.lats[i] - 24.0) / 22.0,
            (catalog.magnitudes[i] - 5.5) / 4.0,
        ], dtype=torch.float32).unsqueeze(0).to(device)
        eq_conds.append(c)

    # Single ODE integration over entire duration
    print(f"Integrating ODE for {total_days:,} days with {len(eq_times)} earthquakes...")
    z0 = torch.randn(1, latent_dim, device=device)

    with torch.no_grad():
        z_traj, times = ode_model.integrate_with_jumps(
            z0, t_norm, eq_times, eq_conds, dt=dt, method="rk4",
        )
    z_np = z_traj.squeeze(1).cpu().numpy()

    # Decode
    print("Decoding to station space...")
    e, n, h = _decode_trajectory(vae, z_np, dataset, device)

    return {
        "e": e,                   # (600, total_days)
        "n": n,
        "h": h,
        "catalog": catalog,
        "days": np.arange(total_days),
        "years": np.arange(total_days) / 365.25,
        "lons": dataset.lons,
        "lats": dataset.lats,
        "names": dataset.names,
    }


if __name__ == "__main__":
    print("VAE + Neural ODE inference API")
    print(f"Available scenarios: {', '.join(EPICENTERS.keys())}")
    print("\nUsage:")
    print("  from emulator.vae_ode_generate import generate_scenario")
    print("  result = generate_scenario('nankai', magnitude=8.5)")
