"""
Smooth the encoded VAE latent trajectory before ODE training.

The VAE encoder has high day-to-day noise; the ODE-drift cannot learn
slow dynamics from noisy targets. A simple rolling-mean denoise gives
the ODE a clean trajectory to fit.

Earthquake days are NOT smoothed across, so coseismic steps remain
sharp for the jump_func to learn.

Run:
    python -m emulator.smooth_z --window 14
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

from emulator.labels import WindowLabeler


def rolling_mean_segmented(z, segment_days, window):
    """Apply a centered rolling mean within each segment (no leakage across).

    segment_days: 1d array of boundary day indices, ascending.
    """
    z_smooth = z.copy()
    bounds = sorted(set([0] + list(segment_days) + [len(z)]))
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        seg = z[a:b]
        if len(seg) < 3:
            continue
        # uniform_filter1d with mode='nearest' replicates edge values
        z_smooth[a:b] = uniform_filter1d(seg, size=window, axis=0, mode='nearest')
    return z_smooth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-z", default="emulator/vae_checkpoints/z_encoded.npy")
    parser.add_argument("--out-z", default="emulator/vae_checkpoints/z_encoded_smooth.npy")
    parser.add_argument("--window", type=int, default=14,
                        help="Rolling-mean window in days")
    parser.add_argument("--global-smooth", action="store_true",
                        help="Smooth across earthquake boundaries too "
                             "(deals with single-day encoder spikes on event days)")
    parser.add_argument("--cmt-path",
                        default="/home/meade/Desktop/japan-org/gnss_rep/cmt.npz")
    args = parser.parse_args()

    z = np.load(args.in_z)
    print(f"Loaded z: {z.shape}, std={z.std():.3f}")

    if args.global_smooth:
        from scipy.ndimage import uniform_filter1d
        z_smooth = uniform_filter1d(z, size=args.window, axis=0, mode='nearest')
        print(f"Global smoothing across all days, window={args.window}")
    else:
        labeler = WindowLabeler(cmt_path=args.cmt_path)
        eq_days = labeler.catalog.day_indices
        print(f"Earthquake boundaries: {len(eq_days)}")
        z_smooth = rolling_mean_segmented(z, eq_days, args.window)

    print(f"Smoothed z: std={z_smooth.std():.3f}, "
          f"mean abs daily diff dropped from "
          f"{np.abs(np.diff(z, axis=0)).mean():.4f} to "
          f"{np.abs(np.diff(z_smooth, axis=0)).mean():.4f}")

    np.save(args.out_z, z_smooth)
    print(f"Saved {args.out_z}")


if __name__ == "__main__":
    main()
