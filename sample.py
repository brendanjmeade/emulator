"""
Sampling and Projection to Station Space
==========================================
Load a trained model, generate synthetic PCA coefficient windows,
and project back to physical station-space displacements.

Run:
    python -m emulator.sample
"""

import torch
import numpy as np
import matplotlib.pyplot as plt

from emulator.data import PCAWindowDataset, load_pca_results
from emulator.unet1d import UNet1d
from emulator.diffusion import GaussianDiffusion


def load_trained_model(checkpoint_path="emulator/checkpoints/ckpt_best.pt", device="cpu"):
    """Load a trained diffusion model from checkpoint."""
    from emulator.conditional import _remap_state_dict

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


def generate_windows(diffusion, n_samples, d, window, device="cpu", ddim_steps=50):
    """Generate synthetic PCA coefficient windows."""
    shape = (n_samples, d, window)
    return diffusion.sample_ddim(shape, device=device, steps=ddim_steps).cpu().numpy()


def project_to_stations(samples_norm, dataset):
    """Project normalized PCA samples to station-space displacements.

    Args:
        samples_norm: (n_samples, d, W) normalized PCA coefficients
        dataset: PCAWindowDataset (for normalization params)
    Returns:
        dict with 'e', 'n', 'h' arrays of shape (n_samples, n_stations, W) in mm
    """
    pca = load_pca_results()
    U = pca["U"]        # (1800, d)
    mu = pca["mu"]      # (1800, 1)
    sigma = pca["sigma"]  # (1800, 1)
    n_stations = len(pca["lons"])

    # Use torch for matmul to avoid numpy BLAS/OpenMP segfault
    U_t = torch.from_numpy(U).float()

    results = []
    for i in range(samples_norm.shape[0]):
        # Undo per-mode normalization
        x = dataset.inverse_normalize(samples_norm[i])  # (d, W)
        # Project to station space: X_std = U @ x
        X_std = (U_t @ torch.from_numpy(x).float()).numpy()  # (1800, W)
        # Unstandardize
        X = X_std * sigma + mu  # (1800, W) in mm
        results.append(X)

    X_all = np.stack(results)  # (n_samples, 1800, W)

    return {
        "e": X_all[:, :n_stations, :],                       # East
        "n": X_all[:, n_stations : 2 * n_stations, :],       # North
        "h": X_all[:, 2 * n_stations : 3 * n_stations, :],   # Height
        "lons": pca["lons"],
        "lats": pca["lats"],
        "names": pca["names"],
    }


def plot_synthetic_vs_real(synth, dataset, n_stations=4):
    """Plot synthetic station time series alongside real data."""
    pca = load_pca_results()
    U, mu, sigma = pca["U"], pca["mu"], pca["sigma"]
    U_t = torch.from_numpy(U).float()

    # Get a real window
    real_norm = dataset[len(dataset) // 2].numpy()  # (d, W)
    real_scaled = dataset.inverse_normalize(real_norm)
    X_real = (U_t @ torch.from_numpy(real_scaled).float()).numpy() * sigma + mu
    n_sta = len(pca["lons"])

    fig, axes = plt.subplots(n_stations, 3, figsize=(14, 3 * n_stations))
    comp_labels = ["East (mm)", "North (mm)", "Height (mm)"]
    station_indices = np.linspace(0, n_sta - 1, n_stations, dtype=int)

    for row, si in enumerate(station_indices):
        for col, comp_label in enumerate(comp_labels):
            ax = axes[row, col]
            # Real
            real_data = X_real[col * n_sta + si, :]
            ax.plot(real_data, linewidth=0.5, color="k", label="Real", alpha=0.7)
            # Synthetic (first sample)
            synth_data = synth["e" if col == 0 else ("n" if col == 1 else "h")][0, si, :]
            ax.plot(synth_data, linewidth=0.5, color="tab:red", label="Synthetic", alpha=0.7)
            if row == 0:
                ax.set_title(comp_label)
            if col == 0:
                ax.set_ylabel(f"Station {pca['names'][si]}")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if row == 0 and col == 0:
                ax.legend(fontsize=7)

    plt.suptitle("Synthetic vs. Real Station Time Series", y=1.01)
    plt.tight_layout()
    plt.savefig("emulator/synthetic_vs_real.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    device = "cpu"
    print("Loading trained model...")
    diffusion, config = load_trained_model(device=device)

    print("Loading dataset for normalization params...")
    dataset = PCAWindowDataset(window=config["window"])

    print(f"Generating 4 synthetic windows (d={config['d']}, W={config['window']})...")
    samples = generate_windows(diffusion, 4, config["d"], config["window"], device=device)
    print(f"  Generated shape: {samples.shape}")

    print("Projecting to station space...")
    synth = project_to_stations(samples, dataset)
    print(f"  East:   {synth['e'].shape}")
    print(f"  North:  {synth['n'].shape}")
    print(f"  Height: {synth['h'].shape}")

    print("Plotting comparison...")
    plot_synthetic_vs_real(synth, dataset)
    print("Done.")
