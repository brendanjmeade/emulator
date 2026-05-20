"""
Phase 0: PCA Exploration of GNSS Time Series
=============================================
Validates that PCA captures the dominant spatial structure (including
coseismic signals) in a manageable number of modes, which is the
foundation for the diffusion-based emulator.

Run:
    python -m emulator.pca_explore
"""

import numpy as np
import matplotlib.pyplot as plt


def load_data(path="gps_arrays_contiguous_N600_K4.npz"):
    """Load contiguous GNSS data and stack E/N/H into a single matrix."""
    with np.load(path, allow_pickle=True) as f:
        names = f["gps_names"]
        dates = f["gps_dates"]
        lons = f["gps_lons"]
        lats = f["gps_lats"]
        e = f["gps_e"]  # (N, T)
        n = f["gps_n"]
        h = f["gps_h"]

    # Stack into (3N, T) matrix — rows are [e_0, n_0, h_0, e_1, n_1, h_1, ...]
    X = np.vstack([e, n, h])  # (1800, 7233)
    return X, names, dates, lons, lats, e, n, h


def standardize(X):
    """Per-channel zero mean and unit variance. Returns X_std, mean, std.
    Any remaining NaNs are replaced with 0 (channel mean) after standardization."""
    mu = np.nanmean(X, axis=1, keepdims=True)
    sigma = np.nanstd(X, axis=1, keepdims=True)
    sigma[sigma == 0] = 1.0
    # Replace NaN means (all-NaN rows) with 0
    mu = np.nan_to_num(mu, nan=0.0)
    X_std = (X - mu) / sigma
    n_nan = np.isnan(X_std).sum()
    if n_nan > 0:
        print(f"  Replacing {n_nan} remaining NaNs with 0 ({n_nan / X_std.size:.4%} of data)")
    X_std = np.nan_to_num(X_std, nan=0.0)
    return X_std, mu, sigma


def run_pca(X_std):
    """Thin SVD. Returns U, S, Vt where X_std ≈ U @ diag(S) @ Vt."""
    # Use scipy for better convergence on large matrices
    from scipy.linalg import svd
    U, S, Vt = svd(X_std, full_matrices=False)
    return U, S, Vt


def variance_explained(S):
    """Cumulative fraction of variance explained."""
    var = S ** 2
    return np.cumsum(var) / var.sum()


def n_components_for_threshold(cum_var, threshold=0.95):
    return int(np.searchsorted(cum_var, threshold) + 1)


def reconstruction_error(X_std, U, S, Vt, d):
    """Per-channel RMS error using d components."""
    X_approx = U[:, :d] @ np.diag(S[:d]) @ Vt[:d, :]
    rms = np.sqrt(np.mean((X_std - X_approx) ** 2, axis=1))
    return rms, X_approx


# ── Plotting ──────────────────────────────────────────────────────────

def plot_variance_explained(S):
    cum_var = variance_explained(S)
    d95 = n_components_for_threshold(cum_var, 0.95)
    d99 = n_components_for_threshold(cum_var, 0.99)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Scree plot
    ax = axes[0]
    ax.semilogy(S[:100] ** 2 / (S ** 2).sum(), ".-k", markersize=4)
    ax.axvline(d95, color="tab:blue", linestyle="--", label=f"95% ({d95} modes)")
    ax.axvline(d99, color="tab:orange", linestyle="--", label=f"99% ({d99} modes)")
    ax.set_xlabel("Component")
    ax.set_ylabel("Fraction of variance")
    ax.set_title("Scree plot")
    ax.legend()

    # Cumulative
    ax = axes[1]
    ax.plot(cum_var[:100], ".-k", markersize=4)
    ax.axhline(0.95, color="tab:blue", linestyle="--", alpha=0.5)
    ax.axhline(0.99, color="tab:orange", linestyle="--", alpha=0.5)
    ax.axvline(d95, color="tab:blue", linestyle="--", label=f"95% → {d95} modes")
    ax.axvline(d99, color="tab:orange", linestyle="--", label=f"99% → {d99} modes")
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Cumulative variance explained")
    ax.set_title("Cumulative variance")
    ax.legend()

    plt.tight_layout()
    plt.savefig("emulator/pca_variance.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"95% variance: {d95} components")
    print(f"99% variance: {d99} components")
    return d95, d99


def plot_pc_time_series(Vt, S, dates, n_show=10):
    """Plot the leading PC time series (rows of Vt scaled by singular values)."""
    fig, axes = plt.subplots(n_show, 1, figsize=(14, 2 * n_show), sharex=True)
    for i in range(n_show):
        ax = axes[i]
        pc = S[i] * Vt[i, :]
        ax.plot(dates, pc, linewidth=0.5, color="k")
        ax.set_ylabel(f"PC {i+1}")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[-1].set_xlabel("Date")
    fig.suptitle("Leading PCA temporal coefficients (scaled by singular value)", y=1.01)
    plt.tight_layout()
    plt.savefig("emulator/pca_time_series.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_reconstruction_quality(X_std, U, S, Vt, dates, d_values=(5, 10, 20, 30, 50)):
    """Show reconstruction of a few example stations at different d values."""
    n_stations = X_std.shape[0] // 3  # E, N, H stacked
    example_indices = [0, 100, 300, 500]  # Station indices (east component)

    fig, axes = plt.subplots(len(example_indices), 1, figsize=(14, 3 * len(example_indices)), sharex=True)

    for row, sta_idx in enumerate(example_indices):
        ax = axes[row]
        ax.plot(dates, X_std[sta_idx, :], linewidth=0.5, color="lightgray", label="original")
        for d in d_values:
            X_approx = U[:, :d] @ np.diag(S[:d]) @ Vt[:d, :]
            ax.plot(dates, X_approx[sta_idx, :], linewidth=0.5, label=f"d={d}", alpha=0.8)
        ax.set_ylabel(f"Station {sta_idx}")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if row == 0:
            ax.legend(fontsize=7, ncol=len(d_values) + 1, loc="upper left")

    axes[-1].set_xlabel("Date")
    fig.suptitle("East component reconstruction at various PCA truncations", y=1.01)
    plt.tight_layout()
    plt.savefig("emulator/pca_reconstruction.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_rms_vs_d(X_std, U, S, Vt, d_values=(5, 10, 20, 30, 50, 100)):
    """Box plots of per-channel RMS reconstruction error at various d."""
    rms_all = []
    for d in d_values:
        rms, _ = reconstruction_error(X_std, U, S, Vt, d)
        rms_all.append(rms)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(rms_all, tick_labels=[str(d) for d in d_values], showfliers=False)
    ax.set_xlabel("Number of PCA components (d)")
    ax.set_ylabel("Per-channel RMS error (standardized units)")
    ax.set_title("Reconstruction error vs. PCA truncation")
    plt.tight_layout()
    plt.savefig("emulator/pca_rms_vs_d.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_spatial_modes(U, lons, lats, n_show=4):
    """Plot the spatial loading patterns of the first few PCA modes on a map."""
    n_stations = len(lons)
    fig, axes = plt.subplots(n_show, 3, figsize=(12, 3 * n_show))
    comp_labels = ["East", "North", "Height"]

    for mode in range(n_show):
        for comp in range(3):
            ax = axes[mode, comp]
            weights = U[comp * n_stations : (comp + 1) * n_stations, mode]
            sc = ax.scatter(lons, lats, c=weights, cmap="RdBu_r", s=8,
                            vmin=-np.abs(weights).max(), vmax=np.abs(weights).max())
            plt.colorbar(sc, ax=ax, shrink=0.7)
            ax.set_aspect("equal")
            if mode == 0:
                ax.set_title(comp_labels[comp])
            if comp == 0:
                ax.set_ylabel(f"Mode {mode + 1}")
            ax.tick_params(labelsize=7)

    fig.suptitle("PCA spatial loading patterns", y=1.01)
    plt.tight_layout()
    plt.savefig("emulator/pca_spatial_modes.png", dpi=150, bbox_inches="tight")
    plt.show()


# ── Main ──────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    X, names, dates, lons, lats, e, n, h = load_data()
    print(f"  Data matrix X: {X.shape}  ({X.shape[0]} channels x {X.shape[1]} days)")
    print(f"  Stations: {len(names)}, Date range: {dates[0]} to {dates[-1]}")

    print("Standardizing...")
    X_std, mu, sigma = standardize(X)

    print("Running SVD...")
    U, S, Vt = run_pca(X_std)
    print(f"  Singular values shape: {S.shape}")

    print("\n--- Variance explained ---")
    d95, d99 = plot_variance_explained(S)

    print("\n--- PC time series ---")
    plot_pc_time_series(Vt, S, dates, n_show=10)

    print("\n--- Spatial modes ---")
    plot_spatial_modes(U, lons, lats, n_show=4)

    print("\n--- Reconstruction quality ---")
    plot_reconstruction_quality(X_std, U, S, Vt, dates)

    print("\n--- RMS error vs d ---")
    plot_rms_vs_d(X_std, U, S, Vt)

    # Save PCA results for use in later phases
    # Use d=30 rather than d95 — 95% is only 5 modes because Tohoku dominates
    # the variance, but we need more modes to capture smaller events and detail
    print("\nSaving PCA results to emulator/pca_results.npz...")
    d = 30
    np.savez(
        "emulator/pca_results.npz",
        U=U[:, :d],       # (1800, d) spatial modes
        S=S[:d],           # (d,) singular values
        Vt=Vt[:d, :],     # (d, T) temporal coefficients
        mu=mu,             # (1800, 1) channel means
        sigma=sigma,       # (1800, 1) channel stds
        d=d,
        dates=dates,
        lons=lons,
        lats=lats,
        names=names,
    )
    print(f"  Saved with d={d} components")
    print("Done.")


if __name__ == "__main__":
    main()
