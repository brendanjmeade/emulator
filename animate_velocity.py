"""
Map-view animation of horizontal GNSS velocity through time.

Produces an MP4 where each frame is a Japan-map quiver plot of the 600-station
horizontal velocity field at that instant. Velocities are computed by central
finite-difference over a configurable window (default 1 year), so each frame
shows mm/year averaged over ±half the window.

Two-panel side-by-side comparison: REAL (19.8 yr) vs SYNTH (200 yr) sharing the
same color/scale conventions.

Run:
    python -m emulator.animate_velocity --synth emulator/long_run_final/synth_200yr.npz \
                                         --out  emulator/long_run_final/velocity_movie.mp4
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

from emulator.vae_data import GNSSSnapshotDataset


def central_velocity(x, window):
    """Central-difference horizontal velocity, mm per year.

    x: (n_stations, T) displacement in mm
    window: positive int, days
    Returns: (n_stations, T) where edges are zero-padded.
    """
    out = np.zeros_like(x, dtype=np.float32)
    half = window // 2
    if x.shape[1] < 2 * half + 1:
        return out
    diff = x[:, 2 * half:] - x[:, :-2 * half]
    out[:, half:-half] = (diff / (2 * half)) * 365.25
    return out


def make_quiver_animation(lons, lats, vel_e_real, vel_n_real, vel_e_synth, vel_n_synth,
                          time_real_yr, time_synth_yr, frame_idx_real, frame_idx_synth,
                          eq_real, eq_synth, out_path, fps=20,
                          arrow_scale=2000, max_arrow_mmyr=500):
    """Two-panel quiver animation.

    eq_real / eq_synth: list of (year, lon, lat, mag) — markers if event year is
    within ±0.5 yr of the current frame's time.
    """
    n_frames = min(len(frame_idx_real), len(frame_idx_synth))
    print(f"Rendering {n_frames} frames at {fps} fps...")

    # Set up figure
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.5))
    for ax, title in zip(axes, ["REAL  (2005–2025)", "SYNTH (200-yr emulator)"]):
        ax.set_xlim(123, 148)
        ax.set_ylim(24, 46.5)
        ax.set_aspect(1 / np.cos(np.radians(36)))
        ax.set_xlabel("Lon (°E)")
        ax.set_ylabel("Lat (°N)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        # Sketch Japan land mass via station locations
        ax.scatter(lons, lats, s=3, c="lightgray", alpha=0.5, zorder=1)

    # Clip velocities so big coseismic jumps don't dominate the view
    def clip_vel(ve, vn):
        mag = np.hypot(ve, vn)
        scale = np.minimum(1.0, max_arrow_mmyr / np.maximum(mag, 1e-6))
        return ve * scale, vn * scale, mag

    ve_r0, vn_r0, mag_r0 = clip_vel(vel_e_real[:, frame_idx_real[0]],
                                     vel_n_real[:, frame_idx_real[0]])
    ve_s0, vn_s0, mag_s0 = clip_vel(vel_e_synth[:, frame_idx_synth[0]],
                                     vel_n_synth[:, frame_idx_synth[0]])

    Q_real = axes[0].quiver(lons, lats, ve_r0, vn_r0, mag_r0,
                            cmap="plasma", clim=[0, max_arrow_mmyr],
                            scale=arrow_scale, scale_units="width",
                            width=0.0035, zorder=3)
    Q_synth = axes[1].quiver(lons, lats, ve_s0, vn_s0, mag_s0,
                             cmap="plasma", clim=[0, max_arrow_mmyr],
                             scale=arrow_scale, scale_units="width",
                             width=0.0035, zorder=3)
    cbar = fig.colorbar(Q_real, ax=axes, shrink=0.7, pad=0.02,
                        label="|v| (mm/yr, capped)")

    title_real = axes[0].text(0.02, 0.98, "", transform=axes[0].transAxes,
                              va="top", fontsize=12, color="black",
                              bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    title_synth = axes[1].text(0.02, 0.98, "", transform=axes[1].transAxes,
                               va="top", fontsize=12, color="black",
                               bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))

    # Earthquake markers (cleared each frame)
    eq_real_arr = np.array(eq_real) if len(eq_real) else np.empty((0, 4))
    eq_synth_arr = np.array(eq_synth) if len(eq_synth) else np.empty((0, 4))
    eq_real_scatter = axes[0].scatter([], [], s=[], c="red", marker="*",
                                      zorder=4, edgecolor="black", linewidth=0.5)
    eq_synth_scatter = axes[1].scatter([], [], s=[], c="red", marker="*",
                                       zorder=4, edgecolor="black", linewidth=0.5)

    fig.suptitle("Horizontal GNSS velocity — central-difference, 1-year window",
                 fontsize=14, y=0.98)

    def update(frame):
        ir = frame_idx_real[frame]
        is_ = frame_idx_synth[frame]
        tr = time_real_yr[ir]
        ts = time_synth_yr[is_]

        ve_r, vn_r, mag_r = clip_vel(vel_e_real[:, ir], vel_n_real[:, ir])
        ve_s, vn_s, mag_s = clip_vel(vel_e_synth[:, is_], vel_n_synth[:, is_])

        Q_real.set_UVC(ve_r, vn_r, mag_r)
        Q_synth.set_UVC(ve_s, vn_s, mag_s)
        title_real.set_text(f"year = {tr:5.1f}")
        title_synth.set_text(f"year = {ts:6.1f}")

        # show events within ±0.5 yr of current display year
        if len(eq_real_arr):
            mask = np.abs(eq_real_arr[:, 0] - tr) < 0.5
            if mask.any():
                xy = eq_real_arr[mask][:, [1, 2]]
                sizes = 10 + 30 * np.maximum(eq_real_arr[mask, 3] - 6, 0)
                eq_real_scatter.set_offsets(xy)
                eq_real_scatter.set_sizes(sizes)
            else:
                eq_real_scatter.set_offsets(np.zeros((0, 2)))
                eq_real_scatter.set_sizes([])
        if len(eq_synth_arr):
            mask = np.abs(eq_synth_arr[:, 0] - ts) < 0.5
            if mask.any():
                xy = eq_synth_arr[mask][:, [1, 2]]
                sizes = 10 + 30 * np.maximum(eq_synth_arr[mask, 3] - 6, 0)
                eq_synth_scatter.set_offsets(xy)
                eq_synth_scatter.set_sizes(sizes)
            else:
                eq_synth_scatter.set_offsets(np.zeros((0, 2)))
                eq_synth_scatter.set_sizes([])

        return Q_real, Q_synth, title_real, title_synth, eq_real_scatter, eq_synth_scatter

    ani = animation.FuncAnimation(fig, update, frames=n_frames, blit=False)
    ani.save(out_path, writer=animation.FFMpegWriter(fps=fps, bitrate=4500))
    plt.close()
    print(f"Saved {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synth", default="emulator/long_run_final/synth_200yr.npz")
    p.add_argument("--out", default="emulator/long_run_final/velocity_movie.mp4")
    p.add_argument("--vel-window-days", type=int, default=365)
    p.add_argument("--n-frames", type=int, default=600)
    p.add_argument("--fps", type=int, default=24)
    args = p.parse_args()

    print("Loading real data...")
    ds = GNSSSnapshotDataset()
    real_e = ds.X_std[:, 0, :] * ds.sigma[:, 0, 0:1] + ds.mu[:, 0, 0:1]
    real_n = ds.X_std[:, 1, :] * ds.sigma[:, 1, 0:1] + ds.mu[:, 1, 0:1]
    print(f"  real: {real_e.shape}")

    print("Loading synth...")
    arr = np.load(args.synth, allow_pickle=True)
    synth_e = arr["e"]
    synth_n = arr["n"]
    print(f"  synth: {synth_e.shape}")

    lons = ds.lons
    lats = ds.lats

    print(f"Computing velocities (window={args.vel_window_days} d)...")
    vel_e_real = central_velocity(real_e, args.vel_window_days)
    vel_n_real = central_velocity(real_n, args.vel_window_days)
    vel_e_synth = central_velocity(synth_e, args.vel_window_days)
    vel_n_synth = central_velocity(synth_n, args.vel_window_days)

    # Time axes: real in years from 2005, synth in years from 0
    real_dates = ds.dates
    real_year0 = (real_dates[0].astype("datetime64[D]").astype(int) -
                  np.datetime64("2005-01-01").astype("datetime64[D]").astype(int)) / 365.25 + 2005
    time_real_yr = np.arange(real_e.shape[1]) / 365.25 + real_year0
    time_synth_yr = np.arange(synth_e.shape[1]) / 365.25

    # Frame strides — chosen so both panels cover their full duration in the
    # same number of frames (real plays its full 19.8 yr while synth plays its
    # full 200 yr).
    half = args.vel_window_days // 2
    n_frames = args.n_frames
    real_valid = real_e.shape[1] - 2 * half
    synth_valid = synth_e.shape[1] - 2 * half
    frame_idx_real = (half + np.linspace(0, real_valid - 1, n_frames)).astype(int)
    frame_idx_synth = (half + np.linspace(0, synth_valid - 1, n_frames)).astype(int)
    print(f"Frames per panel: {n_frames}  "
          f"(real per-frame={real_valid/n_frames:.0f}d, "
          f"synth per-frame={synth_valid/n_frames:.0f}d)")

    # Earthquake annotations
    from emulator.labels import WindowLabeler
    real_lab = WindowLabeler(cmt_path="/home/meade/Desktop/japan-org/gnss_rep/cmt.npz")
    eq_real = [(time_real_yr[d], float(lo), float(la), float(m))
               for d, lo, la, m in zip(real_lab.catalog.day_indices,
                                        real_lab.catalog.lons,
                                        real_lab.catalog.lats,
                                        real_lab.catalog.mags)]
    synth_cat_days = arr["catalog_days"]
    synth_cat_lons = arr["catalog_lons"]
    synth_cat_lats = arr["catalog_lats"]
    synth_cat_mags = arr["catalog_mags"]
    eq_synth = [(d / 365.25, float(lo), float(la), float(m))
                for d, lo, la, m in zip(synth_cat_days, synth_cat_lons,
                                         synth_cat_lats, synth_cat_mags)
                if m >= 6.5]   # only show meaningful ones

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    make_quiver_animation(lons, lats,
                          vel_e_real, vel_n_real,
                          vel_e_synth, vel_n_synth,
                          time_real_yr, time_synth_yr,
                          frame_idx_real, frame_idx_synth,
                          eq_real, eq_synth,
                          args.out, fps=args.fps)


if __name__ == "__main__":
    main()
