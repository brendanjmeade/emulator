"""
Static comparison of velocity-field statistics: real vs 200-yr synthetic.

Produces:
  - Time-averaged horizontal velocity quiver maps (left: real interseismic
    median; right: synth median over same length window)
  - Per-station velocity-magnitude std comparison
  - Velocity histograms overlaid
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from emulator.vae_data import GNSSSnapshotDataset
from emulator.animate_velocity import central_velocity


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synth", default="emulator/long_run_final/synth_200yr.npz")
    p.add_argument("--out", default="emulator/long_run_final/velocity_field_compare.png")
    p.add_argument("--vel-window-days", type=int, default=365)
    args = p.parse_args()

    print("Loading data...")
    ds = GNSSSnapshotDataset()
    real_e = ds.X_std[:, 0, :] * ds.sigma[:, 0, 0:1] + ds.mu[:, 0, 0:1]
    real_n = ds.X_std[:, 1, :] * ds.sigma[:, 1, 0:1] + ds.mu[:, 1, 0:1]
    arr = np.load(args.synth, allow_pickle=True)
    synth_e = arr["e"]
    synth_n = arr["n"]
    lons, lats = ds.lons, ds.lats

    print("Computing velocities...")
    vel_e_real = central_velocity(real_e, args.vel_window_days)
    vel_n_real = central_velocity(real_n, args.vel_window_days)
    vel_e_synth = central_velocity(synth_e, args.vel_window_days)
    vel_n_synth = central_velocity(synth_n, args.vel_window_days)

    half = args.vel_window_days // 2
    valid_real = slice(half, real_e.shape[1] - half)
    valid_synth = slice(half, synth_e.shape[1] - half)

    # ── Median (interseismic-ish) velocity per station ────────────────
    vmed_e_real = np.nanmedian(vel_e_real[:, valid_real], axis=1)
    vmed_n_real = np.nanmedian(vel_n_real[:, valid_real], axis=1)
    vmed_e_synth = np.nanmedian(vel_e_synth[:, valid_synth], axis=1)
    vmed_n_synth = np.nanmedian(vel_n_synth[:, valid_synth], axis=1)

    # ── Per-station velocity-magnitude std (proxy for event activity) ─
    mag_real = np.hypot(vel_e_real[:, valid_real], vel_n_real[:, valid_real])
    mag_synth = np.hypot(vel_e_synth[:, valid_synth], vel_n_synth[:, valid_synth])
    std_per_sta_real = mag_real.std(axis=1)
    std_per_sta_synth = mag_synth.std(axis=1)

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.5, 1.0])

    ax_r = fig.add_subplot(gs[0, 0])
    ax_s = fig.add_subplot(gs[0, 1])
    ax_diff = fig.add_subplot(gs[0, 2])
    ax_h1 = fig.add_subplot(gs[1, 0])
    ax_h2 = fig.add_subplot(gs[1, 1])
    ax_h3 = fig.add_subplot(gs[1, 2])

    for ax in [ax_r, ax_s, ax_diff]:
        ax.set_xlim(123, 148)
        ax.set_ylim(24, 46.5)
        ax.set_aspect(1 / np.cos(np.radians(36)))
        ax.scatter(lons, lats, s=2, c="lightgray", zorder=1)

    SCALE = 800
    Q_r = ax_r.quiver(lons, lats, vmed_e_real, vmed_n_real,
                      np.hypot(vmed_e_real, vmed_n_real),
                      cmap="viridis", clim=[0, 100],
                      scale=SCALE, scale_units="width", width=0.004)
    ax_r.set_title("Real — median velocity (mm/yr)\n2005–2025")
    fig.colorbar(Q_r, ax=ax_r, fraction=0.04)

    Q_s = ax_s.quiver(lons, lats, vmed_e_synth, vmed_n_synth,
                      np.hypot(vmed_e_synth, vmed_n_synth),
                      cmap="viridis", clim=[0, 100],
                      scale=SCALE, scale_units="width", width=0.004)
    ax_s.set_title("Synth (200-yr median)")
    fig.colorbar(Q_s, ax=ax_s, fraction=0.04)

    diff_e = vmed_e_synth - vmed_e_real
    diff_n = vmed_n_synth - vmed_n_real
    Q_d = ax_diff.quiver(lons, lats, diff_e, diff_n,
                         np.hypot(diff_e, diff_n),
                         cmap="magma", clim=[0, 80],
                         scale=SCALE, scale_units="width", width=0.004)
    ax_diff.set_title("Synth − Real (median)")
    fig.colorbar(Q_d, ax=ax_diff, fraction=0.04)

    # ── Histograms ────────────────────────────────────────────────────
    bins = np.linspace(0, 500, 81)
    ax_h1.hist(mag_real.flatten(), bins=bins, alpha=0.5, color="k",
               label="real", density=True)
    ax_h1.hist(mag_synth.flatten(), bins=bins, alpha=0.5, color="C3",
               label="synth", density=True)
    ax_h1.set_yscale("log")
    ax_h1.set_xlabel("|v| (mm/yr)")
    ax_h1.set_ylabel("density")
    ax_h1.set_title("Velocity-magnitude distribution\n(all stations × all times)")
    ax_h1.legend()

    ax_h2.scatter(std_per_sta_real, std_per_sta_synth, s=10, alpha=0.4)
    lim = max(std_per_sta_real.max(), std_per_sta_synth.max()) * 1.1
    ax_h2.plot([0, lim], [0, lim], "k--", linewidth=0.7)
    ax_h2.set_xlabel("real std(|v|) per station (mm/yr)")
    ax_h2.set_ylabel("synth std(|v|) per station")
    ax_h2.set_title("Per-station velocity variability")
    ax_h2.set_aspect("equal")

    # Histogram of velocity directions (azimuth) over all (station, time)
    az_real = np.degrees(np.arctan2(vel_e_real[:, valid_real],
                                     vel_n_real[:, valid_real])).flatten()
    az_synth = np.degrees(np.arctan2(vel_e_synth[:, valid_synth],
                                      vel_n_synth[:, valid_synth])).flatten()
    abins = np.linspace(-180, 180, 73)
    ax_h3.hist(az_real, bins=abins, alpha=0.5, color="k", label="real", density=True)
    ax_h3.hist(az_synth, bins=abins, alpha=0.5, color="C3", label="synth", density=True)
    ax_h3.set_xlabel("azimuth of v (°, atan2(E, N))")
    ax_h3.set_ylabel("density")
    ax_h3.set_title("Velocity-direction distribution")
    ax_h3.legend()

    fig.suptitle("Velocity-field statistics: real vs 200-yr synthetic", fontsize=14)
    plt.tight_layout()
    plt.savefig(args.out, dpi=140)
    plt.close()

    # Print numerical summaries
    print("\n=== Summary ===")
    print(f"Real:  median |v| over all (sta,t) = {np.nanmedian(mag_real):.1f} mm/yr   "
          f"95th = {np.nanpercentile(mag_real, 95):.0f}   "
          f"99th = {np.nanpercentile(mag_real, 99):.0f}   max = {np.nanmax(mag_real):.0f}")
    print(f"Synth: median |v| over all (sta,t) = {np.nanmedian(mag_synth):.1f} mm/yr   "
          f"95th = {np.nanpercentile(mag_synth, 95):.0f}   "
          f"99th = {np.nanpercentile(mag_synth, 99):.0f}   max = {np.nanmax(mag_synth):.0f}")
    print(f"Real interseismic (<60 mm/yr) median: {np.nanmedian(mag_real[mag_real<60]):.1f} mm/yr")
    print(f"Synth interseismic (<60 mm/yr) median: {np.nanmedian(mag_synth[mag_synth<60]):.1f} mm/yr")
    print(f"\nMedian-velocity vector RMS error (synth−real) per station: "
          f"{np.sqrt(np.mean(diff_e**2 + diff_n**2)):.1f} mm/yr")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
