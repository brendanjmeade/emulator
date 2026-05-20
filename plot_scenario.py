"""
Generate and visualize earthquake scenario results.
=====================================================
Produces:
  1. Time series panel — selected stations showing E/N/H displacement
  2. Map view — coseismic displacement vectors at all stations

Run:
    python -m emulator.plot_scenario
    python -m emulator.plot_scenario --checkpoint emulator/checkpoints_cond/cond_best.pt
    python -m emulator.plot_scenario --scenario tohoku --magnitude 9.0
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from emulator.hybrid import generate_hybrid_scenario
from emulator.conditional import Scenario, EPICENTERS
from emulator.data import load_pca_results


def extract_coseismic(result, pre_window=5, post_window=5):
    """Extract coseismic displacements by differencing pre/post-event means.

    Args:
        result: dict from generate_scenario()
        pre_window: days before event to average
        post_window: days after event to average

    Returns:
        dict with 'de', 'dn', 'dh' arrays of shape (n_samples, n_stations)
        representing coseismic offsets in mm.
    """
    day = result["scenario"].event_day
    pre_slice = slice(max(0, day - pre_window), day)
    post_slice = slice(day + 1, day + 1 + post_window)

    coseismic = {}
    for key in ["e", "n", "h"]:
        pre_mean = result[key][:, :, pre_slice].mean(axis=2)    # (n_samples, n_sta)
        post_mean = result[key][:, :, post_slice].mean(axis=2)
        coseismic[f"d{key}"] = post_mean - pre_mean

    coseismic["lons"] = result["lons"]
    coseismic["lats"] = result["lats"]
    return coseismic


def plot_time_series(result, n_stations=8, save_path=None):
    """Plot E/N/H time series for selected stations.

    Stations are selected by distance to the epicenter — a mix of near-field,
    mid-field, and far-field.
    """
    scenario = result["scenario"]
    n_samples = result["e"].shape[0]
    W = result["e"].shape[2]

    # Select stations by distance to epicenter
    dists = _haversine(
        scenario.event_lon, scenario.event_lat,
        result["lons"], result["lats"],
    )
    sorted_idx = np.argsort(dists)

    # Pick evenly from near to far
    picks = np.linspace(0, len(sorted_idx) - 1, n_stations, dtype=int)
    station_indices = sorted_idx[picks]

    fig, axes = plt.subplots(n_stations, 3, figsize=(16, 2.2 * n_stations))
    comp_keys = ["e", "n", "h"]
    comp_labels = ["East (mm)", "North (mm)", "Height (mm)"]
    days = np.arange(W)

    for row, si in enumerate(station_indices):
        dist = dists[si]
        for col, (key, label) in enumerate(zip(comp_keys, comp_labels)):
            ax = axes[row, col]
            for s in range(n_samples):
                ax.plot(days, result[key][s, si, :], linewidth=0.6, alpha=0.5)
            # Ensemble mean
            mean = result[key][:, si, :].mean(axis=0)
            ax.plot(days, mean, linewidth=1.2, color="k", alpha=0.8)

            if scenario.event_mag > 0:
                ax.axvline(scenario.event_day, color="red", linewidth=0.8,
                           linestyle="--", alpha=0.6)
            if row == 0:
                ax.set_title(label, fontsize=11)
            if col == 0:
                name = result["names"][si]
                ax.set_ylabel(f"{name}\n({dist:.0f} km)", fontsize=9)
            if row == n_stations - 1:
                ax.set_xlabel("Day")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(labelsize=8)

    fig.suptitle(
        f"{scenario.describe()}\n"
        f"{n_samples} realizations (color) with ensemble mean (black)",
        y=1.02, fontsize=12,
    )
    plt.tight_layout()
    path = save_path or "emulator/scenario_time_series.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved {path}")


def plot_coseismic_map(result, sample_idx=0, scale=None, save_path=None):
    """Map view of coseismic horizontal displacement vectors.

    Shows displacement arrows at each station, colored by vertical displacement.
    The epicenter is marked with a star.
    """
    scenario = result["scenario"]
    coseis = extract_coseismic(result)

    # Use ensemble mean for map
    de = coseis["de"].mean(axis=0)   # (n_sta,)
    dn = coseis["dn"].mean(axis=0)
    dh = coseis["dh"].mean(axis=0)
    horiz = np.sqrt(de**2 + dn**2)

    lons = coseis["lons"]
    lats = coseis["lats"]

    # Auto-scale arrows
    if scale is None:
        p95 = np.percentile(horiz, 95)
        scale = max(p95, 1.0)  # mm per degree of arrow length

    fig, axes = plt.subplots(1, 2, figsize=(16, 9))

    # ── Left panel: horizontal displacement vectors ──
    ax = axes[0]
    ax.set_aspect("equal")

    # Background: station dots colored by horizontal displacement magnitude
    sc = ax.scatter(lons, lats, c=horiz, cmap="YlOrRd", s=12, zorder=2,
                    edgecolors="gray", linewidths=0.3, vmin=0)
    plt.colorbar(sc, ax=ax, shrink=0.6, label="Horizontal displacement (mm)")

    # Arrows: east/north displacement
    arrow_scale = 0.15 / max(scale, 1e-6)  # degrees per mm
    for i in range(len(lons)):
        if horiz[i] > 0.1 * scale:  # skip tiny arrows
            ax.annotate(
                "", xy=(lons[i] + de[i] * arrow_scale, lats[i] + dn[i] * arrow_scale),
                xytext=(lons[i], lats[i]),
                arrowprops=dict(arrowstyle="->", color="black", lw=0.6),
                zorder=3,
            )

    # Epicenter
    ax.plot(scenario.event_lon, scenario.event_lat, "*", color="red",
            markersize=18, markeredgecolor="black", markeredgewidth=0.5, zorder=5)

    # Scale bar
    bar_mm = _nice_number(scale * 0.5)
    bar_lon = lons.min() + 0.5
    bar_lat = lats.min() + 0.5
    ax.annotate(
        "", xy=(bar_lon + bar_mm * arrow_scale, bar_lat),
        xytext=(bar_lon, bar_lat),
        arrowprops=dict(arrowstyle="->", color="blue", lw=1.5),
    )
    ax.text(bar_lon + bar_mm * arrow_scale * 0.5, bar_lat - 0.3,
            f"{bar_mm:.0f} mm", ha="center", fontsize=9, color="blue")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Horizontal coseismic displacement", fontsize=11)

    # ── Right panel: vertical displacement ──
    ax = axes[1]
    ax.set_aspect("equal")

    vmax = max(np.abs(dh).max(), 1.0)
    sc = ax.scatter(lons, lats, c=dh, cmap="RdBu_r", s=20, zorder=2,
                    edgecolors="gray", linewidths=0.3, vmin=-vmax, vmax=vmax)
    plt.colorbar(sc, ax=ax, shrink=0.6, label="Vertical displacement (mm)")

    ax.plot(scenario.event_lon, scenario.event_lat, "*", color="red",
            markersize=18, markeredgecolor="black", markeredgewidth=0.5, zorder=5)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Vertical coseismic displacement", fontsize=11)

    fig.suptitle(
        f"Coseismic displacements — {scenario.describe()}\n"
        f"(ensemble mean of {result['e'].shape[0]} samples)",
        y=1.02, fontsize=12,
    )
    plt.tight_layout()
    path = save_path or "emulator/scenario_coseismic_map.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved {path}")


def plot_displacement_vs_distance(result, save_path=None):
    """Plot coseismic displacement magnitude vs. distance from epicenter."""
    scenario = result["scenario"]
    coseis = extract_coseismic(result)
    n_samples = coseis["de"].shape[0]

    dists = _haversine(
        scenario.event_lon, scenario.event_lat,
        coseis["lons"], coseis["lats"],
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    comp_keys = ["de", "dn", "dh"]
    comp_labels = ["East", "North", "Height"]

    for ax, key, label in zip(axes, comp_keys, comp_labels):
        for s in range(n_samples):
            ax.scatter(dists, coseis[key][s], s=3, alpha=0.3, color="tab:blue")
        # Ensemble mean
        mean = coseis[key].mean(axis=0)
        ax.scatter(dists, mean, s=8, color="black", zorder=3, label="mean")
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.set_xlabel("Distance from epicenter (km)")
        ax.set_ylabel(f"{label} offset (mm)")
        ax.set_title(label)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(f"Coseismic displacement vs. distance — {scenario.describe()}", y=1.02)
    plt.tight_layout()
    path = save_path or "emulator/scenario_displacement_vs_distance.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved {path}")


# ── Helpers ───────────────────────────────────────────────────────────

def _haversine(lon1, lat1, lon2, lat2):
    """Vectorized haversine distance in km."""
    R = 6371.0
    dlon = np.radians(lon2 - lon1)
    dlat = np.radians(lat2 - lat1)
    a = (np.sin(dlat / 2) ** 2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2)
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def _nice_number(x):
    """Round to a 'nice' number for scale bars (1, 2, 5, 10, 20, ...)."""
    if x <= 0:
        return 1.0
    exp = np.floor(np.log10(x))
    frac = x / 10**exp
    if frac < 1.5:
        nice = 1
    elif frac < 3.5:
        nice = 2
    elif frac < 7.5:
        nice = 5
    else:
        nice = 10
    return nice * 10**exp


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate and plot earthquake scenarios")
    parser.add_argument("--scenario", default="nankai", help="Epicenter name or 'quiet'")
    parser.add_argument("--magnitude", type=float, default=8.5)
    parser.add_argument("--event-day", type=int, default=256)
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--no-postseismic", action="store_true", help="Disable postseismic decay")
    parser.add_argument("--real-background", action="store_true",
                        help="Use real pre-Tohoku data instead of diffusion model")
    parser.add_argument("--checkpoint", default="emulator/checkpoints_cond/cond_best.pt")
    args = parser.parse_args()

    if args.scenario == "quiet":
        scenario = Scenario.quiet()
    else:
        scenario = Scenario.from_name(args.scenario, magnitude=args.magnitude,
                                       event_day=args.event_day)

    use_real = args.real_background
    method = "real data background" if use_real else "diffusion model + augmented PCA injection"
    print(f"Generating: {scenario.describe()}")
    print(f"  Samples: {args.n_samples}")
    print(f"  Method: {method}")
    print()

    result = generate_hybrid_scenario(
        scenario,
        n_samples=args.n_samples,
        postseismic=not args.no_postseismic,
        use_real_background=use_real,
        checkpoint_path=args.checkpoint,
    )

    print("\nPlotting time series...")
    plot_time_series(result)

    if scenario.event_mag > 0:
        print("\nPlotting coseismic displacement map...")
        plot_coseismic_map(result)

        print("\nPlotting displacement vs. distance...")
        plot_displacement_vs_distance(result)

    print("\nDone.")


if __name__ == "__main__":
    main()
