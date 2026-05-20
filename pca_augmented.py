"""
Augmented PCA: Enriched with Synthetic Coseismic Fields
========================================================
Computes PCA on a data matrix augmented with synthetic coseismic
displacement fields from a grid of epicenters across Japan. This
ensures the PCA basis can represent earthquakes at ANY location,
not just where they've been historically observed.

Run:
    python -m emulator.pca_augmented
"""

import numpy as np
import matplotlib.pyplot as plt


def haversine_km(lon1, lat1, lon2, lat2):
    R = 6371.0
    dlon = np.radians(lon2 - lon1)
    dlat = np.radians(lat2 - lat1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def generate_epicenter_grid(lon_range=(128, 146), lat_range=(30, 45),
                            n_lon=10, n_lat=8):
    """Generate a grid of epicenter locations covering Japan's seismogenic zones."""
    lons = np.linspace(lon_range[0], lon_range[1], n_lon)
    lats = np.linspace(lat_range[0], lat_range[1], n_lat)
    grid_lons, grid_lats = np.meshgrid(lons, lats)
    return grid_lons.ravel(), grid_lats.ravel()


def synthetic_coseismic_field(epi_lon, epi_lat, station_lons, station_lats,
                               magnitude=8.0, decay_scale_km=300.0,
                               peak_mm=5000.0):
    """Compute a synthetic coseismic displacement field at all stations.

    Models subduction thrust: stations move toward epicenter with
    exponential distance decay.

    Returns:
        (3*n_stations,) vector [east; north; height] in mm
    """
    n_sta = len(station_lons)
    dists = haversine_km(epi_lon, epi_lat, station_lons, station_lats)

    # Magnitude-scaled amplitude
    ref_mag = 9.08
    amplitude = peak_mm * 10 ** (magnitude - ref_mag) * np.exp(-dists / decay_scale_km)

    # Directional: toward epicenter
    dlon = epi_lon - station_lons
    dlat = epi_lat - station_lats
    az = np.sqrt(dlon ** 2 + dlat ** 2)
    az = np.maximum(az, 1e-6)

    east = amplitude * (dlon / az)
    north = amplitude * (dlat / az)
    height = -0.3 * amplitude

    return np.concatenate([east, north, height])


def build_augmented_data_matrix(gps_path="gps_arrays_contiguous_N600_K4.npz",
                                 n_lon=10, n_lat=8,
                                 magnitudes=(7.5, 8.0, 8.5, 9.0),
                                 repeats_per_field=50):
    """Build the augmented data matrix: real data + synthetic coseismic fields.

    Args:
        gps_path: Path to real GPS data
        n_lon, n_lat: Grid resolution for synthetic epicenters
        magnitudes: Magnitudes to generate for each epicenter
        repeats_per_field: Number of times to repeat each synthetic snapshot
                          (controls weight relative to real data)

    Returns:
        X_aug: (3*n_stations, T_real + n_synthetic) augmented data matrix
        metadata: dict with station info and synthetic field details
    """
    # Load real data
    with np.load(gps_path, allow_pickle=True) as f:
        gps_e = f["gps_e"]     # (600, 7233)
        gps_n = f["gps_n"]
        gps_h = f["gps_h"]
        lons = f["gps_lons"]
        lats = f["gps_lats"]
        names = f["gps_names"]
        dates = f["gps_dates"]

    n_stations = len(lons)
    X_real = np.vstack([gps_e, gps_n, gps_h])  # (1800, 7233)
    print(f"Real data: {X_real.shape}")

    # Generate epicenter grid
    epi_lons, epi_lats = generate_epicenter_grid(n_lon=n_lon, n_lat=n_lat)
    n_epicenters = len(epi_lons)
    print(f"Epicenter grid: {n_epicenters} locations, {len(magnitudes)} magnitudes each")

    # Generate synthetic coseismic fields
    synth_fields = []
    synth_info = []
    for i in range(n_epicenters):
        for mag in magnitudes:
            field = synthetic_coseismic_field(
                epi_lons[i], epi_lats[i], lons, lats, magnitude=mag,
            )
            synth_fields.append(field)
            synth_info.append((epi_lons[i], epi_lats[i], mag))

    synth_matrix = np.column_stack(synth_fields)  # (1800, n_epicenters * n_mags)
    n_synth_unique = synth_matrix.shape[1]
    print(f"Synthetic fields: {n_synth_unique} unique, {repeats_per_field} repeats each")

    # Repeat synthetic fields to give them weight in PCA
    synth_repeated = np.tile(synth_matrix, repeats_per_field)  # (1800, n_synth * repeats)
    print(f"Synthetic repeated: {synth_repeated.shape}")

    # Augment: [real data | synthetic fields]
    X_aug = np.concatenate([X_real, synth_repeated], axis=1)
    print(f"Augmented matrix: {X_aug.shape} "
          f"({X_real.shape[1]} real + {synth_repeated.shape[1]} synthetic)")

    return X_aug, {
        "lons": lons,
        "lats": lats,
        "names": names,
        "dates": dates,
        "n_real": X_real.shape[1],
        "n_synth": synth_repeated.shape[1],
        "synth_info": synth_info,
        "epi_lons": epi_lons,
        "epi_lats": epi_lats,
    }


def compute_augmented_pca(X_aug, metadata, d=30):
    """Compute PCA on the augmented matrix and save results.

    Only keeps the temporal coefficients for the REAL data portion
    (synthetic fields were just to shape the basis).
    """
    # Handle NaNs
    mu = np.nanmean(X_aug, axis=1, keepdims=True)
    sigma = np.nanstd(X_aug, axis=1, keepdims=True)
    sigma[sigma == 0] = 1.0
    mu = np.nan_to_num(mu, nan=0.0)
    X_std = np.nan_to_num((X_aug - mu) / sigma, nan=0.0)

    n_nan = np.isnan(X_aug).sum()
    if n_nan > 0:
        print(f"  Replaced {n_nan} NaNs")

    # SVD
    print(f"Running SVD on {X_std.shape} matrix...")
    from scipy.linalg import svd
    U, S, Vt = svd(X_std, full_matrices=False)

    # Variance explained
    var = S ** 2
    cum_var = np.cumsum(var) / var.sum()
    print(f"  d={d} captures {cum_var[d-1]:.4f} of augmented variance")

    # Keep only temporal coefficients for REAL data
    n_real = metadata["n_real"]
    Vt_real = Vt[:d, :n_real]  # (d, T_real)

    return U[:, :d], S[:d], Vt_real, mu, sigma, cum_var


def verify_augmented_basis(U, lons, lats, epi_lons, epi_lats):
    """Check that the augmented basis can distinguish different epicenters."""
    n_stations = len(lons)

    results = {}
    test_locations = {
        "Tohoku":  (143.0, 38.0),
        "Nankai":  (135.0, 33.0),
        "Kumamoto": (130.8, 32.8),
        "Noto":    (137.2, 37.5),
    }

    for name, (elon, elat) in test_locations.items():
        field = synthetic_coseismic_field(elon, elat, lons[:n_stations], lats[:n_stations])
        # Standardize the field the same way as the data
        # Project into PCA space
        proj = U.T @ field  # (d,)
        norm = np.linalg.norm(proj)
        results[name] = proj / max(norm, 1e-10)

    print("\nCosine similarities (augmented PCA):")
    names_list = list(results.keys())
    for i in range(len(names_list)):
        for j in range(i + 1, len(names_list)):
            cos = np.dot(results[names_list[i]], results[names_list[j]])
            print(f"  {names_list[i]:10s} - {names_list[j]:10s}: {cos:.3f}")

    return results


def plot_augmented_modes(U, lons, lats, n_show=4, save_path=None):
    """Plot spatial modes from the augmented PCA."""
    n_sta = len(lons)
    fig, axes = plt.subplots(n_show, 3, figsize=(12, 3 * n_show))
    comp_labels = ["East", "North", "Height"]

    for mode in range(n_show):
        for comp in range(3):
            ax = axes[mode, comp]
            weights = U[comp * n_sta:(comp + 1) * n_sta, mode]
            vmax = np.abs(weights).max()
            sc = ax.scatter(lons, lats, c=weights, cmap="RdBu_r", s=8,
                            vmin=-vmax, vmax=vmax)
            plt.colorbar(sc, ax=ax, shrink=0.7)
            ax.set_aspect("equal")
            if mode == 0:
                ax.set_title(comp_labels[comp])
            if comp == 0:
                ax.set_ylabel(f"Mode {mode + 1}")
            ax.tick_params(labelsize=7)

    fig.suptitle("Augmented PCA spatial modes", y=1.01)
    plt.tight_layout()
    path = save_path or "emulator/pca_augmented_modes.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()


def main():
    d = 30

    # Build augmented data matrix
    X_aug, metadata = build_augmented_data_matrix(
        n_lon=10, n_lat=8,
        magnitudes=(7.5, 8.0, 8.5, 9.0),
        repeats_per_field=50,
    )

    # Compute PCA
    U, S, Vt_real, mu, sigma, cum_var = compute_augmented_pca(X_aug, metadata, d=d)

    # Verify spatial discrimination
    results = verify_augmented_basis(
        U, metadata["lons"], metadata["lats"],
        metadata["epi_lons"], metadata["epi_lats"],
    )

    # Save
    print(f"\nSaving augmented PCA results (d={d})...")
    np.savez(
        "emulator/pca_results.npz",
        U=U,
        S=S,
        Vt=Vt_real,
        mu=mu,
        sigma=sigma,
        d=d,
        dates=metadata["dates"],
        lons=metadata["lons"],
        lats=metadata["lats"],
        names=metadata["names"],
    )
    print("Saved emulator/pca_results.npz")

    # Plot
    plot_augmented_modes(U, metadata["lons"], metadata["lats"])

    # Variance plot
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(cum_var[:100], ".-k", markersize=4)
    ax.axhline(0.95, color="tab:blue", linestyle="--", alpha=0.5)
    ax.axvline(d, color="tab:orange", linestyle="--", label=f"d={d}: {cum_var[d-1]:.3f}")
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Cumulative variance explained")
    ax.set_title("Augmented PCA variance")
    ax.legend()
    plt.tight_layout()
    plt.savefig("emulator/pca_augmented_variance.png", dpi=150)
    plt.show()
    print("Done.")


if __name__ == "__main__":
    main()
