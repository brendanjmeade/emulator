"""
Side-by-side: 19.8 years of real GNSS vs 19.8 years of synthetic GNSS.

Picks a chunk from the long-run output and plots it next to the real series
for the same stations, normalised to start at zero so shapes can be compared
without tectonic-mean offset.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from emulator.vae_data import GNSSSnapshotDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synth", default="emulator/long_run_final/synth_200yr.npz")
    p.add_argument("--out", default="emulator/long_run_final/compare_real_vs_synth.png")
    p.add_argument("--chunk", type=int, default=2,
                   help="Which 7233-day chunk of the synthetic to use (0-9)")
    args = p.parse_args()

    print("Loading data...")
    ds = GNSSSnapshotDataset()
    real_e = ds.X_std[:, 0, :] * ds.sigma[:, 0, 0:1] + ds.mu[:, 0, 0:1]
    real_n = ds.X_std[:, 1, :] * ds.sigma[:, 1, 0:1] + ds.mu[:, 1, 0:1]
    real_h = ds.X_std[:, 2, :] * ds.sigma[:, 2, 0:1] + ds.mu[:, 2, 0:1]

    arr = np.load(args.synth, allow_pickle=True)
    chunk_size = 7233
    a, b = args.chunk * chunk_size, (args.chunk + 1) * chunk_size
    synth_e = arr["e"][:, a:b]
    synth_n = arr["n"][:, a:b]
    synth_h = arr["h"][:, a:b]

    # Choose stations spread across Japan
    lons, lats = ds.lons, ds.lats
    sample_idx = [
        int(np.argmin((lats - 38.5) ** 2 + (lons - 141.3) ** 2)),
        int(np.argmin((lats - 35.0) ** 2 + (lons - 137.0) ** 2)),
        int(np.argmin((lats - 33.0) ** 2 + (lons - 132.0) ** 2)),
        int(np.argmin((lats - 43.0) ** 2 + (lons - 144.0) ** 2)),
    ]

    days = np.arange(chunk_size) / 365.25  # years

    fig, axes = plt.subplots(len(sample_idx), 3, figsize=(18, 2.5 * len(sample_idx)),
                             sharex='col')
    comps = [(real_e, synth_e, "East (mm)"),
             (real_n, synth_n, "North (mm)"),
             (real_h, synth_h, "Height (mm)")]

    for r, si in enumerate(sample_idx):
        for c, (real_x, synth_x, name) in enumerate(comps):
            ax = axes[r, c]
            real_zeroed = real_x[si, :] - real_x[si, 0]
            synth_zeroed = synth_x[si, :] - synth_x[si, 0]
            ax.plot(days, real_zeroed, color="k", linewidth=0.6, label="real (2005-2025)")
            ax.plot(days, synth_zeroed, color="C3", linewidth=0.6, label=f"synth chunk {args.chunk}")
            if r == 0:
                ax.set_title(name)
            if c == 0:
                ax.set_ylabel(f"sta {ds.names[si]}\n({lats[si]:.1f}N, {lons[si]:.1f}E)")
            if r == len(sample_idx) - 1:
                ax.set_xlabel("years from chunk start")
            ax.legend(fontsize=7, loc="best")
    fig.suptitle("Real (2005-2025) vs synthetic chunk — both zeroed at start", y=1.0)
    plt.tight_layout()
    plt.savefig(args.out, dpi=140)
    plt.close()
    print(f"Saved {args.out}")

    # Print amplitude summary
    print("\nDisplacement-range summary (mm):")
    print("  station    real_E_range  synth_E_range  real_N_range  synth_N_range")
    for si in sample_idx:
        re = real_e[si, :].max() - real_e[si, :].min()
        se = synth_e[si, :].max() - synth_e[si, :].min()
        rn = real_n[si, :].max() - real_n[si, :].min()
        sn = synth_n[si, :].max() - synth_n[si, :].min()
        print(f"  {ds.names[si]}     {re:9.0f}     {se:9.0f}     {rn:9.0f}     {sn:9.0f}")


if __name__ == "__main__":
    main()
