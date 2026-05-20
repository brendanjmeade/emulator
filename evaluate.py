"""
Evaluate VAE + Neural ODE Emulator
====================================
Compares real GNSS time series against fully-synthetic series produced by
the trained VAE + Neural ODE pipeline. Produces:

  - Side-by-side time-series panels for representative stations
  - Power spectral density comparison per component
  - Histograms of daily increments (velocities)
  - Latent trajectory: real (encoded) vs synthetic
  - VAE reconstruction quality on real data (sanity check)

Run AFTER train_vae and train_ode have finished:
    python -m emulator.evaluate
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import signal

from emulator.vae_data import GNSSSnapshotDataset
from emulator.vae_model import SpatialVAE
from emulator.neural_ode import LatentODEModel


def load_models(vae_path, ode_path, device):
    vae_ckpt = torch.load(vae_path, map_location=device, weights_only=False)
    cfg_v = vae_ckpt["config"]
    vae = SpatialVAE(n_stations=cfg_v["n_stations"],
                     latent_dim=cfg_v["latent_dim"]).to(device)
    vae.load_state_dict(vae_ckpt["ema_model"])
    vae.eval()

    ode_ckpt = torch.load(ode_path, map_location=device, weights_only=False)
    cfg_o = ode_ckpt["config"]
    ode = LatentODEModel(latent_dim=cfg_o["latent_dim"],
                         hidden_dim=cfg_o.get("ode_hidden", 128),
                         jump_hidden_dim=cfg_o.get("jump_hidden", 64)).to(device)
    ode.load_state_dict(ode_ckpt["ema_model"])
    ode.eval()

    return vae, ode, cfg_v, cfg_o


def encode_real(vae, dataset, device, batch_size=256):
    coords = torch.tensor(dataset.coords, device=device).unsqueeze(0)
    z = []
    with torch.no_grad():
        for i in range(0, len(dataset), batch_size):
            j = min(i + batch_size, len(dataset))
            x = torch.tensor(dataset.X_std[:, :, i:j].transpose(2, 0, 1), device=device)
            mu, _ = vae.encode(x, coords.expand(j - i, -1, -1))
            z.append(mu.cpu().numpy())
    return np.concatenate(z, axis=0)


def decode_latent(vae, z_traj, dataset, device, batch_size=256):
    coords = torch.tensor(dataset.coords, device=device).unsqueeze(0)
    out = []
    with torch.no_grad():
        for i in range(0, len(z_traj), batch_size):
            zb = torch.tensor(z_traj[i:i + batch_size], dtype=torch.float32, device=device)
            xb = vae.decode(zb, coords.expand(zb.shape[0], -1, -1))
            out.append(xb.cpu().numpy())
    x_std = np.concatenate(out, axis=0)              # (T, 600, 3)
    x_mm = dataset.inverse_transform(x_std)           # (T, 600, 3)
    return x_mm.transpose(1, 2, 0)                    # (600, 3, T)


def generate_synthetic(vae, ode, dataset, total_days, eq_events, device,
                       start_day=0, z0_override=None):
    """Generate one synthetic realization of length `total_days`.

    Time axis runs from day `start_day` to `start_day + total_days` in
    fractional units (day / T_total). The ODE was trained on absolute
    fractional time within [0, 1] of the full 7,233-day series.

    eq_events: list of (day_int_relative, lon, lat, mag) tuples; jumps applied
        at fractional times (start_day + day_int_relative) / T_total.
    z0_override: (latent_dim,) tensor — start state. If None, sample N(0, I).

    Returns (600, 3, total_days) in mm and (total_days, latent_dim) latent trace.
    """
    latent_dim = ode.latent_dim
    T_total = 7233.0
    t0 = start_day / T_total
    t1 = (start_day + total_days) / T_total
    eval_times = torch.linspace(t0, t1, total_days, device=device)

    if z0_override is not None:
        z = z0_override.to(device).reshape(1, -1).clone()
    else:
        z = torch.randn(1, latent_dim, device=device)

    eq_pairs = sorted(eq_events, key=lambda e: e[0])
    out = torch.zeros(total_days, latent_dim, device=device)
    cursor = 0
    z_current = z

    boundaries = [0]
    for ev in eq_pairs:
        if 0 < ev[0] < total_days:
            boundaries.append(ev[0])
    boundaries.append(total_days)
    boundaries = sorted(set(boundaries))

    with torch.no_grad():
        from torchdiffeq import odeint
        for i in range(len(boundaries) - 1):
            a = boundaries[i]
            b = boundaries[i + 1]
            t_seg = eval_times[a:b]
            if len(t_seg) < 2:
                t_pad = torch.stack([t_seg[0], t_seg[0] + 1.0 / T_total])
                z_seg = odeint(ode.ode_func, z_current, t_pad, method="rk4")
                out[a:b] = z_seg[0]
            else:
                z_seg = odeint(ode.ode_func, z_current, t_seg, method="rk4")
                out[a:b] = z_seg.squeeze(1)
                z_current = z_seg[-1]

            # Apply jump if this boundary is an earthquake (and not the final)
            if i < len(boundaries) - 2:
                ev_at_boundary = next((e for e in eq_pairs if e[0] == b), None)
                if ev_at_boundary is not None:
                    _, lo, la, m = ev_at_boundary
                    c = torch.tensor([(lo - 125.0) / 25.0,
                                      (la - 24.0) / 22.0,
                                      (m - 5.5) / 4.0],
                                     dtype=torch.float32, device=device).unsqueeze(0)
                    delta = ode.jump_func(z_current, c)
                    z_current = z_current + delta

    z_np = out.cpu().numpy()
    return decode_latent(vae, z_np, dataset, device), z_np


def plot_real_vs_synth(real_window_mm, synth_mm, station_idx, names,
                       day_axis, eq_marker_day, out_path, title=""):
    """Plot E/N/H time series for selected stations: real window vs synthetic.

    real_window_mm: (600, 3, total_days) — real series for the same window
    synth_mm:       (600, 3, total_days)
    day_axis:       (total_days,) array for x-axis
    eq_marker_day:  int day to mark earthquake (or None)
    """
    n_sta = len(station_idx)
    fig, axes = plt.subplots(n_sta, 3, figsize=(18, 2.5 * n_sta), sharex='col')
    if n_sta == 1:
        axes = axes[None, :]

    comp_names = ["East (mm)", "North (mm)", "Height (mm)"]
    for r, si in enumerate(station_idx):
        for c in range(3):
            ax = axes[r, c]
            ax.plot(day_axis, real_window_mm[si, c, :], color="k",
                    linewidth=0.7, label="real")
            ax.plot(day_axis, synth_mm[si, c, :], color="C3",
                    linewidth=0.7, alpha=0.85, label="synth")
            if eq_marker_day is not None:
                ax.axvline(day_axis[eq_marker_day], color="b",
                           linewidth=0.6, linestyle="--", alpha=0.6)
            if r == 0:
                ax.set_title(comp_names[c])
            if c == 0:
                ax.set_ylabel(f"sta {names[si]}")
            ax.legend(fontsize=7, loc="best")
    if title:
        fig.suptitle(title, y=1.0)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"Saved {out_path}")


def plot_psd(real_mm, synth_mm, station_idx, out_path, fs=1.0):
    """Welch PSD comparison per component for selected stations."""
    n_sta = len(station_idx)
    fig, axes = plt.subplots(n_sta, 3, figsize=(15, 3 * n_sta), sharex='col')
    if n_sta == 1:
        axes = axes[None, :]
    comp_names = ["East", "North", "Height"]
    for r, si in enumerate(station_idx):
        for c in range(3):
            ax = axes[r, c]
            for series, label, color in [
                (real_mm[si, c, :], "real", "k"),
                (synth_mm[si, c, :], "synth", "C3"),
            ]:
                f, P = signal.welch(series - np.nanmean(series), fs=fs,
                                    nperseg=min(512, len(series)))
                ax.loglog(f[1:], P[1:], label=label, color=color, linewidth=1)
            if r == 0:
                ax.set_title(f"PSD {comp_names[c]}")
            if c == 0:
                ax.set_ylabel(f"sta {si}")
            ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"Saved {out_path}")


def plot_velocity_distribution(real_mm, synth_mm, out_path):
    """Distribution of daily increments per component."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for c, name in enumerate(["East", "North", "Height"]):
        ax = axes[c]
        d_real = np.diff(real_mm[:, c, :], axis=1).flatten()
        d_synth = np.diff(synth_mm[:, c, :], axis=1).flatten()
        d_real = d_real[~np.isnan(d_real)]
        d_synth = d_synth[~np.isnan(d_synth)]
        bins = np.linspace(np.percentile(d_real, 0.1),
                           np.percentile(d_real, 99.9), 80)
        ax.hist(d_real, bins=bins, density=True, alpha=0.5, label="real", color="k")
        ax.hist(d_synth, bins=bins, density=True, alpha=0.5, label="synth", color="C3")
        ax.set_yscale("log")
        ax.set_title(f"d{name}/day distribution")
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"Saved {out_path}")


def plot_latent_compare(z_real, z_synth, out_path, n_dims=6):
    """First N latent dims: real-encoded vs synthetic-ODE."""
    fig, axes = plt.subplots(n_dims, 1, figsize=(14, 1.6 * n_dims), sharex=True)
    for i in range(n_dims):
        axes[i].plot(z_real[:, i], color="k", linewidth=0.7, label="real (encoded)")
        axes[i].plot(np.arange(len(z_synth)), z_synth[:, i], color="C3",
                     linewidth=0.7, alpha=0.7, label="synth (ODE)")
        axes[i].set_ylabel(f"z_{i+1}")
        if i == 0:
            axes[0].set_title("Latent trajectory: real (encoded) vs synthetic (ODE)")
            axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Day index")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"Saved {out_path}")


def vae_recon_quality(vae, dataset, device, n_days=200):
    """Sanity check: how well does the VAE reconstruct real days?"""
    coords = torch.tensor(dataset.coords, device=device).unsqueeze(0)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(dataset), size=n_days, replace=False)
    x = torch.tensor(dataset.X_std[:, :, idx].transpose(2, 0, 1), device=device)
    with torch.no_grad():
        x_hat, _, _ = vae(x, coords.expand(n_days, -1, -1))
    err = (x_hat - x).cpu().numpy()
    rmse_per_comp = np.sqrt((err ** 2).mean(axis=(0, 1)))
    print(f"VAE recon RMSE (standardized units): "
          f"E={rmse_per_comp[0]:.4f}  N={rmse_per_comp[1]:.4f}  H={rmse_per_comp[2]:.4f}")
    return rmse_per_comp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae", default="emulator/vae_checkpoints/vae_final.pt")
    parser.add_argument("--ode", default="emulator/ode_checkpoints/ode_best.pt")
    parser.add_argument("--out", default="emulator/eval")
    parser.add_argument("--days", type=int, default=2000)
    parser.add_argument("--start", type=int, default=1500,
                        help="Start day for the comparison window (Tohoku is at day 2059)")
    parser.add_argument("--no-tohoku", action="store_true",
                        help="Generate without injecting earthquake jumps")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading models...")
    vae, ode, cfg_v, cfg_o = load_models(args.vae, args.ode, device)
    print(f"  VAE: latent_dim={cfg_v['latent_dim']}")
    print(f"  ODE: hidden={cfg_o.get('ode_hidden', 128)}")

    dataset = GNSSSnapshotDataset()

    print("\n=== VAE Reconstruction Sanity Check ===")
    vae_recon_quality(vae, dataset, device)

    print("\n=== Encoding real trajectory ===")
    z_real = encode_real(vae, dataset, device)
    print(f"  z_real: {z_real.shape}, mean={z_real.mean():.3f}, std={z_real.std():.3f}")

    # Real time series in mm for the chosen window
    start, total_days = args.start, args.days
    real_e = dataset.X_std[:, 0, start:start+total_days] * dataset.sigma[:, 0, 0:1] + dataset.mu[:, 0, 0:1]
    real_n = dataset.X_std[:, 1, start:start+total_days] * dataset.sigma[:, 1, 0:1] + dataset.mu[:, 1, 0:1]
    real_h = dataset.X_std[:, 2, start:start+total_days] * dataset.sigma[:, 2, 0:1] + dataset.mu[:, 2, 0:1]
    real_window = np.stack([real_e, real_n, real_h], axis=1)  # (600, 3, total_days)

    # Tohoku: day 2059 in absolute index; relative to window start = 2059 - start
    tohoku_abs = 2059
    tohoku_rel = tohoku_abs - start
    if 0 < tohoku_rel < total_days and not args.no_tohoku:
        eq_events = [(tohoku_rel, 143.05, 37.52, 9.0)]
    else:
        eq_events = []

    # Pick a few stations spread across Japan
    lons, lats = dataset.lons, dataset.lats
    sample_idx = [
        int(np.argmin((lats - 38.0) ** 2 + (lons - 141.0) ** 2)),  # Tohoku coast
        int(np.argmin((lats - 35.0) ** 2 + (lons - 137.0) ** 2)),  # Central Japan
        int(np.argmin((lats - 33.0) ** 2 + (lons - 132.0) ** 2)),  # Kyushu/SW
        int(np.argmin((lats - 43.0) ** 2 + (lons - 144.0) ** 2)),  # Hokkaido
    ]
    print(f"Sample stations: {[dataset.names[i] for i in sample_idx]}")

    day_axis = np.arange(start, start + total_days)

    # ── Test A: warm-start z0 from real encoding at start_day (in-distribution) ──
    print(f"\n=== A: warm-start z0=z_real[{start}], integrate {total_days} days ===")
    z0_real = torch.tensor(z_real[start], dtype=torch.float32)
    synth_warm, z_warm = generate_synthetic(vae, ode, dataset, total_days,
                                            eq_events, device,
                                            start_day=start, z0_override=z0_real)
    print(f"  z_warm range: {z_warm.min():.2f} to {z_warm.max():.2f}")
    plot_real_vs_synth(real_window, synth_warm, sample_idx, dataset.names,
                       day_axis, tohoku_rel if eq_events else None,
                       out / "warm_vs_real.png",
                       title="A: warm-start from real-encoded z0")

    # ── Test B: cold-start z0 ~ N(0, I) (true generative test) ──
    print(f"\n=== B: cold-start z0~N(0,I), integrate {total_days} days ===")
    synth_cold, z_cold = generate_synthetic(vae, ode, dataset, total_days,
                                            eq_events, device, start_day=start)
    plot_real_vs_synth(real_window, synth_cold, sample_idx, dataset.names,
                       day_axis, tohoku_rel if eq_events else None,
                       out / "cold_vs_real.png",
                       title="B: cold-start z0 ~ N(0, I)")

    # PSD and velocity distributions on the warm-start variant
    real_mm_full = np.stack([dataset.X_std[:, 0, :] * dataset.sigma[:, 0, 0:1] + dataset.mu[:, 0, 0:1],
                              dataset.X_std[:, 1, :] * dataset.sigma[:, 1, 0:1] + dataset.mu[:, 1, 0:1],
                              dataset.X_std[:, 2, :] * dataset.sigma[:, 2, 0:1] + dataset.mu[:, 2, 0:1]],
                             axis=1)
    plot_psd(real_mm_full, synth_warm, sample_idx, out / "psd_comparison.png")
    plot_velocity_distribution(real_mm_full, synth_warm, out / "velocity_dist.png")

    # Latent compare: real-encoded z over full series + warm + cold rollouts
    plot_latent_compare(z_real, z_warm, out / "latent_warm.png")
    plot_latent_compare(z_real, z_cold, out / "latent_cold.png")

    print(f"\nAll evaluation outputs in {out}/")


if __name__ == "__main__":
    main()
