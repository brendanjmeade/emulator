"""
Long-Duration Synthetic GNSS Time Series Generator
====================================================
Generates multi-decade synthetic GNSS time series with earthquakes
drawn from the Gutenberg-Richter distribution.

Components:
  1. Synthetic earthquake catalog (GR magnitudes, Poisson times,
     observed spatial distribution from CMT)
  2. Interseismic background (diffusion model in augmented PCA space,
     stitched across windows)
  3. Coseismic + postseismic injection for each catalog event

Usage:
    python -m emulator.longrun
    python -m emulator.longrun --years 50 --mmin 6.5

    from emulator.longrun import generate_long_run
    result = generate_long_run(years=100, mmin=6.0)
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from dataclasses import dataclass

from emulator.data import PCAWindowDataset, load_pca_results
from emulator.unet1d import UNet1d
from emulator.diffusion import GaussianDiffusion
from emulator.conditional import _remap_state_dict
from emulator.pca_augmented import synthetic_coseismic_field


# ── GR distribution and catalog ──────────────────────────────────────

@dataclass
class SyntheticCatalog:
    """A synthetic earthquake catalog."""
    times_days: np.ndarray    # (n_eq,) event times in days from start
    magnitudes: np.ndarray    # (n_eq,)
    lons: np.ndarray          # (n_eq,)
    lats: np.ndarray          # (n_eq,)


def sample_gr_magnitudes(n, mmin, mmax, b=1.0):
    """Sample magnitudes from truncated Gutenberg-Richter distribution.

    P(M) ~ 10^(-b*M), truncated to [mmin, mmax].
    Uses inverse CDF sampling.
    """
    beta = b * np.log(10)
    u = np.random.uniform(0, 1, n)
    # Inverse CDF of truncated exponential
    mags = mmin - np.log(1 - u * (1 - np.exp(-beta * (mmax - mmin)))) / beta
    return mags


# ── Seismogenic zones with independent rates ─────────────────────────

# Each zone: (name, lon_min, lon_max, lat_min, lat_max, rate_M6+_per_year)
# Rates are approximate, based on historical seismicity and tectonic setting.
# Users can override via the `zones` argument to generate_catalog().
DEFAULT_ZONES = [
    {
        "name": "Nankai Trough",
        "lon_range": (132.0, 138.0),
        "lat_range": (32.0, 34.5),
        "rate": 0.8,   # M>=6.0 per year
    },
    {
        "name": "Tokai-Sagami",
        "lon_range": (138.0, 141.0),
        "lat_range": (34.0, 36.0),
        "rate": 0.6,
    },
    {
        "name": "Tohoku offshore",
        "lon_range": (140.0, 145.0),
        "lat_range": (36.0, 42.0),
        "rate": 1.5,
    },
    {
        "name": "Hokkaido-Kuril",
        "lon_range": (142.0, 148.0),
        "lat_range": (41.0, 46.0),
        "rate": 0.8,
    },
    {
        "name": "Japan Sea / inland",
        "lon_range": (129.0, 140.0),
        "lat_range": (34.0, 40.0),
        "rate": 0.7,
    },
    {
        "name": "Kyushu-Ryukyu",
        "lon_range": (128.0, 133.0),
        "lat_range": (28.0, 34.0),
        "rate": 0.7,
    },
    {
        "name": "Hyuga-nada",
        "lon_range": (131.0, 133.0),
        "lat_range": (31.0, 33.0),
        "rate": 0.5,
    },
]


def sample_epicenters_zoned(n_events_per_zone):
    """Sample epicenter locations uniformly within each zone.

    Args:
        n_events_per_zone: list of (zone_dict, n_events) tuples

    Returns:
        lons, lats: concatenated arrays, zone_names: list per event
    """
    all_lons, all_lats, all_zones = [], [], []

    for zone, n in n_events_per_zone:
        if n == 0:
            continue
        lon_min, lon_max = zone["lon_range"]
        lat_min, lat_max = zone["lat_range"]
        lons = np.random.uniform(lon_min, lon_max, n)
        lats = np.random.uniform(lat_min, lat_max, n)
        all_lons.append(lons)
        all_lats.append(lats)
        all_zones.extend([zone["name"]] * n)

    return np.concatenate(all_lons), np.concatenate(all_lats), all_zones


def generate_catalog(years=100, mmin=6.0, mmax=9.5, b=1.0,
                     zones=None):
    """Generate a synthetic earthquake catalog with spatially variable rates.

    Each seismogenic zone has its own rate. Events within each zone are
    Poisson in time with GR magnitudes.

    Args:
        years: Duration in years
        mmin: Minimum magnitude
        mmax: Maximum magnitude
        b: GR b-value
        zones: List of zone dicts (see DEFAULT_ZONES). Each must have
               'name', 'lon_range', 'lat_range', 'rate' (M>=mmin per year).
               If None, uses DEFAULT_ZONES.

    Returns:
        SyntheticCatalog
    """
    if zones is None:
        zones = DEFAULT_ZONES

    total_days = int(years * 365.25)
    total_rate = sum(z["rate"] for z in zones)

    # Sample number of events per zone from Poisson
    events_per_zone = []
    for zone in zones:
        expected = zone["rate"] * years
        n = np.random.poisson(expected)
        events_per_zone.append((zone, n))

    n_events = sum(n for _, n in events_per_zone)

    # Event times: uniform in [0, total_days), then sort
    times = np.sort(np.random.uniform(0, total_days, n_events))

    # Magnitudes from GR distribution
    magnitudes = sample_gr_magnitudes(n_events, mmin, mmax, b)

    # Epicenters from zones
    lons, lats, zone_labels = sample_epicenters_zoned(events_per_zone)

    # Shuffle so events aren't grouped by zone (times are already random)
    shuffle = np.random.permutation(n_events)
    lons = lons[shuffle]
    lats = lats[shuffle]
    zone_labels = [zone_labels[i] for i in shuffle]

    catalog = SyntheticCatalog(
        times_days=times,
        magnitudes=magnitudes,
        lons=lons,
        lats=lats,
    )

    print(f"Synthetic catalog: {n_events} events over {years} years "
          f"(total rate: {sum(z['rate'] for z in zones):.1f}/yr)")
    print(f"  Magnitude range: M{magnitudes.min():.1f} - M{magnitudes.max():.1f}")
    for m in [6.0, 6.5, 7.0, 7.5, 8.0, 8.5]:
        n = np.sum(magnitudes >= m)
        if n > 0:
            print(f"  M>={m}: {n} events ({n/years:.1f}/yr)")
    print(f"  By zone:")
    for zone, n in events_per_zone:
        print(f"    {zone['name']:20s}: {n:4d} events ({zone['rate']:.1f}/yr)")

    return catalog


# ── Interseismic background generation ────────────────────────────────

def load_model(checkpoint_path, device="cpu"):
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


def generate_interseismic_background(total_days, diffusion, config, dataset,
                                      device="cpu", window=512, overlap=64):
    """Generate a long interseismic time series by stitching diffusion windows.

    Uses overlapping windows with linear cross-fade at boundaries to
    avoid discontinuities.

    Returns:
        (d, total_days) PCA coefficient time series in normalized space
    """
    d = config["d"]
    step = window - overlap
    n_windows = (total_days - overlap) // step + 1
    total_gen = step * n_windows + overlap

    print(f"Generating {n_windows} windows (W={window}, overlap={overlap})...")
    result = np.zeros((d, total_gen), dtype=np.float32)
    weight = np.zeros(total_gen, dtype=np.float32)

    # Generate windows in batches
    batch_size = 8
    for batch_start in range(0, n_windows, batch_size):
        batch_end = min(batch_start + batch_size, n_windows)
        n_batch = batch_end - batch_start

        shape = (n_batch, d, window)
        with torch.no_grad():
            samples = diffusion.sample_ddim(shape, device=device, steps=50)
        samples_np = samples.cpu().numpy()

        # Stitch with linear cross-fade
        for i in range(n_batch):
            win_idx = batch_start + i
            start = win_idx * step
            end = start + window

            # Fade-in/fade-out weights for smooth stitching
            fade = np.ones(window, dtype=np.float32)
            if win_idx > 0:  # fade in
                fade[:overlap] = np.linspace(0, 1, overlap)
            if win_idx < n_windows - 1:  # fade out
                fade[-overlap:] = np.linspace(1, 0, overlap)

            result[:, start:end] += samples_np[i] * fade[np.newaxis, :]
            weight[start:end] += fade

        if (batch_start // batch_size) % 5 == 0:
            print(f"  Generated {batch_end}/{n_windows} windows")

    # Normalize by accumulated weight
    weight = np.maximum(weight, 1e-10)
    result /= weight[np.newaxis, :]

    # Trim to requested length
    return result[:, :total_days]


# ── Earthquake injection ─────────────────────────────────────────────

def inject_earthquakes(pca_timeseries, catalog, pca, dataset,
                       postseis_tau=200.0, postseis_frac=0.17):
    """Inject all catalog earthquakes into the PCA time series.

    Args:
        pca_timeseries: (d, T) normalized PCA coefficients
        catalog: SyntheticCatalog
        pca: dict from load_pca_results()
        dataset: PCAWindowDataset (for normalization params)
    """
    U, sigma = pca["U"], pca["sigma"]
    lons, lats = pca["lons"], pca["lats"]
    d, T = pca_timeseries.shape

    n_injected = 0
    for i in range(len(catalog.times_days)):
        day = int(catalog.times_days[i])
        if day >= T:
            continue

        mag = catalog.magnitudes[i]
        elon = catalog.lons[i]
        elat = catalog.lats[i]

        # Compute station-space displacement
        field = synthetic_coseismic_field(elon, elat, lons, lats, magnitude=mag)

        # Project to PCA space (perturbation: divide by sigma, no mu)
        delta_coeffs = U.T @ (field / sigma.squeeze())  # (d,)

        # Normalize to dataset space
        delta_norm = delta_coeffs / dataset.mode_std.squeeze()  # (d,)

        # Coseismic step
        pca_timeseries[:, day:] += delta_norm[:, np.newaxis]

        # Postseismic decay
        days_after = np.arange(T - day, dtype=np.float32)
        decay = postseis_frac * (1 - np.exp(-days_after / postseis_tau))
        pca_timeseries[:, day:] += delta_norm[:, np.newaxis] * decay[np.newaxis, :]

        n_injected += 1

    print(f"Injected {n_injected} earthquakes")
    return pca_timeseries


# ── Projection to station space ──────────────────────────────────────

def project_to_stations(pca_timeseries, pca, dataset):
    """Project PCA time series to station-space displacements.

    Args:
        pca_timeseries: (d, T) normalized PCA coefficients

    Returns:
        e, n, h: (n_stations, T) arrays in mm
    """
    U, mu, sigma = pca["U"], pca["mu"], pca["sigma"]
    n_stations = len(pca["lons"])

    # Undo normalization
    x = dataset.inverse_normalize(pca_timeseries)  # (d, T)

    # Project to station space using torch (avoid numpy BLAS/OpenMP issue)
    U_t = torch.from_numpy(U).float()
    X_std = (U_t @ torch.from_numpy(x).float()).numpy()
    X = X_std * sigma + mu  # (1800, T)

    e = np.nan_to_num(X[:n_stations, :])
    n_comp = np.nan_to_num(X[n_stations:2 * n_stations, :])
    h = np.nan_to_num(X[2 * n_stations:3 * n_stations, :])

    return e, n_comp, h


# ── Main generator ────────────────────────────────────────────────────

def generate_long_run(
    years=100,
    mmin=6.0,
    mmax=9.5,
    b=1.0,
    zones=None,
    checkpoint_path="emulator/checkpoints_cond/cond_best.pt",
    device="cpu",
):
    """Generate a multi-decade synthetic GNSS time series.

    Args:
        years: Duration in years
        mmin: Minimum earthquake magnitude
        mmax: Maximum magnitude
        b: GR b-value
        zones: List of seismogenic zone dicts with per-zone rates.
               If None, uses DEFAULT_ZONES. Each dict has:
               'name', 'lon_range', 'lat_range', 'rate' (M>=mmin per year)
        checkpoint_path: Trained diffusion model
        device: "cpu" or "cuda"

    Returns:
        dict with keys:
            'e', 'n', 'h': (n_stations, total_days) in mm
            'catalog': SyntheticCatalog
            'days': (total_days,) day indices
            'lons', 'lats', 'names': station metadata
    """
    total_days = int(years * 365.25)
    z = zones or DEFAULT_ZONES
    total_rate = sum(zone["rate"] for zone in z)
    print(f"=== Generating {years}-year synthetic GNSS time series ===")
    print(f"  Total days: {total_days:,}")
    print(f"  GR: b={b}, M{mmin}-{mmax}")
    print(f"  Zones: {len(z)}, total rate: {total_rate:.1f}/yr")
    print()

    # 1. Generate earthquake catalog
    catalog = generate_catalog(years, mmin, mmax, b, zones)
    print()

    # 2. Generate interseismic background
    pca = load_pca_results()
    dataset = PCAWindowDataset(window=512, stride=1)
    diffusion, config = load_model(checkpoint_path, device)

    pca_ts = generate_interseismic_background(
        total_days, diffusion, config, dataset, device,
    )
    print()

    # 3. Inject earthquakes
    pca_ts = inject_earthquakes(pca_ts, catalog, pca, dataset)
    print()

    # 4. Project to station space
    print("Projecting to station space...")
    e, n, h = project_to_stations(pca_ts, pca, dataset)

    result = {
        "e": e,               # (600, total_days)
        "n": n,
        "h": h,
        "catalog": catalog,
        "days": np.arange(total_days),
        "years": np.arange(total_days) / 365.25,
        "lons": pca["lons"],
        "lats": pca["lats"],
        "names": pca["names"],
    }

    print(f"Done: {e.shape[0]} stations x {e.shape[1]:,} days")
    return result


# ── Plotting ──────────────────────────────────────────────────────────

def plot_long_run(result, n_stations=6, save_path=None):
    """Plot the full time series with earthquake markers."""
    catalog = result["catalog"]
    years = result["years"]
    n_sta = len(result["lons"])

    # Pick stations spread across Japan
    lat_order = np.argsort(result["lats"])
    picks = np.linspace(0, n_sta - 1, n_stations, dtype=int)
    station_indices = lat_order[picks]

    fig, axes = plt.subplots(n_stations + 1, 1,
                             figsize=(16, 2.5 * (n_stations + 1)),
                             gridspec_kw={"height_ratios": [1] + [2] * n_stations})

    # Top panel: earthquake catalog
    ax = axes[0]
    ax.scatter(catalog.times_days / 365.25, catalog.magnitudes,
               s=3 * (catalog.magnitudes - 5) ** 2, c="red", alpha=0.6, edgecolors="none")
    ax.set_ylabel("Magnitude")
    ax.set_title(f"Synthetic catalog: {len(catalog.magnitudes)} events, "
                 f"M{catalog.magnitudes.min():.1f}-{catalog.magnitudes.max():.1f}")
    ax.set_xlim(0, years[-1])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Station time series
    for row, si in enumerate(station_indices):
        ax = axes[row + 1]
        ax.plot(years, result["e"][si, :], linewidth=0.3, color="tab:blue", alpha=0.7)
        ax.plot(years, result["n"][si, :], linewidth=0.3, color="tab:orange", alpha=0.7)

        # Mark large earthquakes near this station
        for i in range(len(catalog.times_days)):
            if catalog.magnitudes[i] >= 7.0:
                dist = np.sqrt((catalog.lons[i] - result["lons"][si]) ** 2 +
                               (catalog.lats[i] - result["lats"][si]) ** 2)
                if dist < 5:  # within ~5 degrees
                    ax.axvline(catalog.times_days[i] / 365.25, color="red",
                               linewidth=0.5, alpha=0.4)

        name = result["names"][si]
        lat = result["lats"][si]
        ax.set_ylabel(f"{name}\n({lat:.1f}N)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if row < n_stations - 1:
            ax.set_xticklabels([])

    axes[-1].set_xlabel("Year")
    fig.suptitle(f"{result['years'][-1]:.0f}-year synthetic GNSS time series", y=1.01)
    plt.tight_layout()
    path = save_path or "emulator/longrun_timeseries.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved {path}")


def plot_catalog_map(result, save_path=None):
    """Map view of the synthetic earthquake catalog."""
    catalog = result["catalog"]

    fig, ax = plt.subplots(figsize=(8, 10))
    ax.scatter(result["lons"], result["lats"], s=3, c="gray", alpha=0.3, label="Stations")

    # Color by magnitude, size by magnitude
    sizes = 3 * (catalog.magnitudes - 5) ** 2.5
    sc = ax.scatter(catalog.lons, catalog.lats, c=catalog.magnitudes,
                    s=sizes, cmap="YlOrRd", vmin=6, vmax=9, alpha=0.7,
                    edgecolors="black", linewidths=0.3)
    plt.colorbar(sc, ax=ax, shrink=0.6, label="Magnitude")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    ax.set_title(f"Synthetic catalog: {len(catalog.magnitudes)} events")
    ax.legend(loc="lower left")
    plt.tight_layout()
    path = save_path or "emulator/longrun_catalog_map.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved {path}")


# ── CLI ───────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate long-duration synthetic GNSS")
    parser.add_argument("--years", type=float, default=100)
    parser.add_argument("--mmin", type=float, default=6.0)
    parser.add_argument("--mmax", type=float, default=9.5)
    parser.add_argument("--b", type=float, default=1.0)
    parser.add_argument("--checkpoint", default="emulator/checkpoints_cond/cond_best.pt")
    parser.add_argument("--save-npz", default=None, help="Save results to .npz file")
    parser.add_argument("--list-zones", action="store_true", help="Print zone definitions and exit")
    args = parser.parse_args()

    if args.list_zones:
        print("Default seismogenic zones:")
        for z in DEFAULT_ZONES:
            print(f"  {z['name']:20s}  lon={z['lon_range']}  lat={z['lat_range']}  "
                  f"rate={z['rate']:.1f}/yr")
        print(f"\nTotal rate: {sum(z['rate'] for z in DEFAULT_ZONES):.1f}/yr")
        print("\nTo customize, pass a zones list to generate_long_run() in Python.")
        return

    result = generate_long_run(
        years=args.years,
        mmin=args.mmin,
        mmax=args.mmax,
        b=args.b,
        checkpoint_path=args.checkpoint,
    )

    print("\nPlotting...")
    plot_long_run(result)
    plot_catalog_map(result)

    if args.save_npz:
        cat = result["catalog"]
        np.savez(
            args.save_npz,
            e=result["e"], n=result["n"], h=result["h"],
            lons=result["lons"], lats=result["lats"], names=result["names"],
            days=result["days"],
            eq_times=cat.times_days, eq_mags=cat.magnitudes,
            eq_lons=cat.lons, eq_lats=cat.lats,
        )
        print(f"Saved to {args.save_npz}")


if __name__ == "__main__":
    main()
