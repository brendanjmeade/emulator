"""
Fit a per-station linear-trend baseline velocity from the real GNSS series.

The VAE's per-station time-mean standardisation removes the secular plate-
motion ramp before training, so synthetic series have no systematic
velocity field. This module fits

    x_real[s, c, t] ≈ b[s, c] + v[s, c] · t        (linear regression in days)

per (station, component) and saves (v, b) so the long-run generator can
add `t · v` to the decoded synth output.

Run:
    python -m emulator.baseline_velocity --out emulator/baseline_velocity.npz
"""

import argparse
from pathlib import Path

import numpy as np

from emulator.vae_data import GNSSSnapshotDataset


def fit_linear_baseline(x):
    """Per-row least-squares linear fit. x: (n, T) → returns (slope, intercept)."""
    T = x.shape[1]
    t = np.arange(T, dtype=np.float64)
    t_mean = t.mean()
    x_mean = np.nanmean(x, axis=1)
    cov = np.nanmean((x - x_mean[:, None]) * (t - t_mean), axis=1)
    var_t = ((t - t_mean) ** 2).mean()
    slope = cov / var_t
    intercept = x_mean - slope * t_mean
    return slope.astype(np.float32), intercept.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="emulator/baseline_velocity.npz")
    p.add_argument("--fit-window", default="pre-tohoku",
                   choices=["full", "pre-tohoku"],
                   help="Which slice of the real series to fit on. 'pre-tohoku' "
                        "(default) uses days [0, 2059), giving interseismic "
                        "plate motion (~30 mm/yr E for Tohoku-coast); 'full' "
                        "uses the whole 19.8 yr, which absorbs Tohoku's "
                        "postseismic relaxation into the slope and produces "
                        "an unrealistic ~+450 mm/yr E sustained baseline for "
                        "stations near the rupture.")
    args = p.parse_args()

    ds = GNSSSnapshotDataset()
    real_e = ds.X_std[:, 0, :] * ds.sigma[:, 0, 0:1] + ds.mu[:, 0, 0:1]
    real_n = ds.X_std[:, 1, :] * ds.sigma[:, 1, 0:1] + ds.mu[:, 1, 0:1]
    real_h = ds.X_std[:, 2, :] * ds.sigma[:, 2, 0:1] + ds.mu[:, 2, 0:1]
    print(f"real shape: ({real_e.shape[0]}, 3, {real_e.shape[1]})")

    if args.fit_window == "pre-tohoku":
        TOHOKU_DAY = 2059  # see CLAUDE.md: Tohoku index in contiguous block
        real_e = real_e[:, :TOHOKU_DAY]
        real_n = real_n[:, :TOHOKU_DAY]
        real_h = real_h[:, :TOHOKU_DAY]
        print(f"  fitting on pre-Tohoku window [0, {TOHOKU_DAY}) days "
              f"({TOHOKU_DAY/365.25:.1f} yr) -> avoids postseismic-inflated "
              f"slopes near the rupture")

    slope_e, _ = fit_linear_baseline(real_e)
    slope_n, _ = fit_linear_baseline(real_n)
    slope_h, _ = fit_linear_baseline(real_h)

    # Convert from mm/day to mm/year for human-readable reporting
    v_yr = np.stack([slope_e, slope_n, slope_h], axis=1) * 365.25  # (600, 3)

    print(f"Per-station baseline velocity (mm/yr) summary:")
    for c, name in enumerate(["East", "North", "Height"]):
        print(f"  {name}:  median={np.median(v_yr[:, c]):+6.1f}   "
              f"std={v_yr[:, c].std():5.1f}   "
              f"range=[{v_yr[:, c].min():+6.1f}, {v_yr[:, c].max():+6.1f}]")

    # Slopes in mm/day for direct multiplication by day index
    np.savez(
        args.out,
        slope_per_day=np.stack([slope_e, slope_n, slope_h], axis=1),  # (600, 3)
        slope_per_year=v_yr,
        lons=ds.lons, lats=ds.lats, names=ds.names,
    )
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
