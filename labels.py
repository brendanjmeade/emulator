"""
Physics-Based Earthquake Conditioning
=======================================
Computes PCA mode activation vectors from epicenter location using
distance decay + PCA projection. This replaces the old (lon, lat)
conditioning with a 32-dim vector that directly tells the model
WHICH PCA modes should jump for an earthquake at a given location.

Condition vector (32,):
  [mode_activation_0, ..., mode_activation_29, mag_norm, day_norm]

The mode activation is computed analytically:
  1. Distance from each station to epicenter
  2. Distance decay: displacement ~ 1/r (capped)
  3. Project spatial pattern into PCA space: activation = U.T @ decay_pattern
  4. Scale by magnitude

Usage:
    from emulator.labels import compute_mode_activation, WindowLabeler
"""

import numpy as np
from dataclasses import dataclass

COND_DIM = 32  # 30 PCA modes + magnitude + event day


def haversine_km(lon1, lat1, lon2, lat2):
    """Great-circle distance in km between two points."""
    R = 6371.0
    dlon = np.radians(lon2 - lon1)
    dlat = np.radians(lat2 - lat1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def offset_threshold_km(magnitude):
    """Distance threshold for earthquake offset detection.
    From gnss_earthquake_offsets.py: 10^(0.36*Mw - 0.15) km."""
    return 10 ** (0.36 * magnitude - 0.15)


def compute_mode_activation(epi_lon, epi_lat, U, station_lons, station_lats,
                            min_dist_km=50.0, decay_scale_km=300.0):
    """Compute PCA mode activation vector for an earthquake at (epi_lon, epi_lat).

    Models a subduction thrust earthquake: stations move TOWARD the epicenter
    (overriding plate moves toward the trench). Displacement decays
    exponentially with distance, with directional E/N components and
    subsidence for the vertical.

    Args:
        epi_lon, epi_lat: Epicenter coordinates (degrees)
        U: PCA loading matrix (3*n_stations, d)
        station_lons, station_lats: Station coordinates (n_stations,)
        min_dist_km: Minimum distance cap to avoid singularity
        decay_scale_km: Exponential decay length scale

    Returns:
        (d,) unit-normalized mode activation vector
    """
    n_stations = len(station_lons)
    dists = haversine_km(epi_lon, epi_lat, station_lons, station_lats)  # (n_sta,)

    # Exponential decay (sharper than 1/r)
    amplitude = np.exp(-dists / decay_scale_km)

    # Directional displacement: stations move TOWARD the epicenter
    # (approximation for subduction thrust coseismic motion)
    dlon = epi_lon - station_lons  # direction to epicenter
    dlat = epi_lat - station_lats
    azimuth = np.sqrt(dlon ** 2 + dlat ** 2)
    azimuth = np.maximum(azimuth, 1e-6)

    # East and North components: displacement toward epicenter
    east_disp = amplitude * (dlon / azimuth)   # (n_sta,)
    north_disp = amplitude * (dlat / azimuth)  # (n_sta,)
    # Vertical: subsidence in the near field
    height_disp = -0.3 * amplitude             # (n_sta,)

    # Stack into (3*n_sta,) matching the PCA matrix layout [E; N; H]
    displacement = np.concatenate([east_disp, north_disp, height_disp])

    # Project into PCA space
    activation = U.T @ displacement  # (d,)

    # Unit normalize so magnitude is controlled separately
    norm = np.linalg.norm(activation)
    if norm > 0:
        activation = activation / norm

    return activation.astype(np.float32)


def build_condition_vector(epi_lon, epi_lat, magnitude, event_day,
                           U, station_lons, station_lats, window_size=512):
    """Build the full 32-dim condition vector.

    Returns:
        (32,) array: [30 mode activations scaled by mag, mag_norm, day_norm]
    """
    activation = compute_mode_activation(epi_lon, epi_lat, U, station_lons, station_lats)

    # Scale activation by magnitude (larger earthquake → larger mode jumps)
    mag_scale = 10 ** (0.5 * (magnitude - 6.0))  # exponential scaling
    scaled_activation = activation * mag_scale

    mag_norm = (magnitude - 5.5) / 3.5     # M5.5→0, M9→1
    day_norm = event_day / max(window_size - 1, 1)  # [0, 1]

    return np.concatenate([scaled_activation, [mag_norm, day_norm]]).astype(np.float32)


def null_condition():
    """Return a zero condition vector (no event)."""
    return np.zeros(COND_DIM, dtype=np.float32)


# ── Precomputed PCA data for conditioning ─────────────────────────────

class PCAConditioner:
    """Loads PCA data once and provides fast condition vector computation."""

    def __init__(self, pca_path="emulator/pca_results.npz"):
        with np.load(pca_path, allow_pickle=True) as f:
            self.U = f["U"]         # (1800, d)
            self.lons = f["lons"]   # (n_sta,)
            self.lats = f["lats"]   # (n_sta,)
            self.d = int(f["d"])

    def condition_for(self, epi_lon, epi_lat, magnitude, event_day, window_size=512):
        return build_condition_vector(
            epi_lon, epi_lat, magnitude, event_day,
            self.U, self.lons, self.lats, window_size,
        )

    def mode_activation(self, epi_lon, epi_lat):
        return compute_mode_activation(epi_lon, epi_lat, self.U, self.lons, self.lats)


# ── Window labeling (updated for physics-based conditioning) ──────────

@dataclass
class EarthquakeCatalog:
    """Filtered earthquake catalog within GNSS observation window."""
    dates: np.ndarray
    lons: np.ndarray
    lats: np.ndarray
    mags: np.ndarray
    n_affected: np.ndarray
    day_indices: np.ndarray


class WindowLabeler:
    """Labels training windows with physics-based condition vectors."""

    def __init__(
        self,
        cmt_path="/home/meade/Desktop/japan-org/gnss_rep/cmt.npz",
        gnss_path="gps_arrays_contiguous_N600_K4.npz",
        pca_path="emulator/pca_results.npz",
        min_affected_stations=5,
        min_magnitude=6.0,
    ):
        self.min_affected = min_affected_stations
        self.min_mag = min_magnitude
        self.conditioner = PCAConditioner(pca_path)
        self._load_and_filter(cmt_path, gnss_path)

    def _load_and_filter(self, cmt_path, gnss_path):
        with np.load(gnss_path, allow_pickle=True) as f:
            self.gnss_dates = f["gps_dates"]
            self.gnss_lons = f["gps_lons"]
            self.gnss_lats = f["gps_lats"]

        self.n_stations = len(self.gnss_lons)
        self.n_days = len(self.gnss_dates)

        with np.load(cmt_path, allow_pickle=True) as f:
            eq_dates, eq_lons, eq_lats, eq_mags = f["dates"], f["lons"], f["lats"], f["mags"]

        date_start, date_end = self.gnss_dates[0], self.gnss_dates[-1]
        mask = (eq_dates >= date_start) & (eq_dates <= date_end) & (eq_mags >= self.min_mag)
        eq_dates, eq_lons, eq_lats, eq_mags = eq_dates[mask], eq_lons[mask], eq_lats[mask], eq_mags[mask]

        # Deduplicate
        _, uidx = np.unique(
            np.array([eq_dates.astype("int64"), np.round(eq_lons, 2), np.round(eq_lats, 2)]).T,
            axis=0, return_index=True,
        )
        uidx = np.sort(uidx)
        eq_dates, eq_lons, eq_lats, eq_mags = eq_dates[uidx], eq_lons[uidx], eq_lats[uidx], eq_mags[uidx]

        n_affected = np.zeros(len(eq_mags), dtype=int)
        day_indices = np.full(len(eq_mags), -1, dtype=int)

        for i in range(len(eq_mags)):
            threshold = offset_threshold_km(eq_mags[i])
            dists = haversine_km(eq_lons[i], eq_lats[i], self.gnss_lons, self.gnss_lats)
            n_affected[i] = np.sum(dists < threshold)
            eq_day = np.datetime64(eq_dates[i], "D")
            idx = np.where(self.gnss_dates.astype("datetime64[D]") == eq_day)[0]
            if len(idx) > 0:
                day_indices[i] = idx[0]

        keep = (n_affected >= self.min_affected) & (day_indices >= 0)

        self.catalog = EarthquakeCatalog(
            dates=eq_dates[keep], lons=eq_lons[keep], lats=eq_lats[keep],
            mags=eq_mags[keep], n_affected=n_affected[keep], day_indices=day_indices[keep],
        )

        order = np.argsort(self.catalog.day_indices)
        for attr in ["dates", "lons", "lats", "mags", "n_affected", "day_indices"]:
            setattr(self.catalog, attr, getattr(self.catalog, attr)[order])

    def label_window(self, start, window):
        """Return a (32,) condition vector for this window."""
        end = start + window
        in_window = (self.catalog.day_indices >= start) & (self.catalog.day_indices < end)

        if not np.any(in_window):
            return null_condition()

        eq_idx = np.where(in_window)[0]
        biggest = eq_idx[np.argmax(self.catalog.mags[eq_idx])]

        return self.conditioner.condition_for(
            epi_lon=float(self.catalog.lons[biggest]),
            epi_lat=float(self.catalog.lats[biggest]),
            magnitude=float(self.catalog.mags[biggest]),
            event_day=float(self.catalog.day_indices[biggest] - start),
            window_size=window,
        )

    def label_windows(self, window=512, stride=1):
        """Label all sliding windows. Returns list of (32,) arrays."""
        starts = range(0, self.n_days - window + 1, stride)
        return [self.label_window(s, window) for s in starts]

    def summary(self):
        cat = self.catalog
        print(f"Filtered earthquake catalog: {len(cat.mags)} events")
        print(f"  Magnitude range: M{cat.mags.min():.2f} to M{cat.mags.max():.2f}")
        print(f"\n  Largest events:")
        idx = np.argsort(cat.mags)[::-1][:10]
        for i in idx:
            print(f"    M{cat.mags[i]:.2f}  {str(cat.dates[i])[:10]}  "
                  f"({cat.lats[i]:.2f}N, {cat.lons[i]:.2f}E)  {cat.n_affected[i]} stations")


if __name__ == "__main__":
    labeler = WindowLabeler()
    labeler.summary()

    # Show mode activations for different regions
    cond = labeler.conditioner
    print("\nMode activation comparison:")
    regions = [
        ("Tohoku",  143.0, 38.0, 9.0),
        ("Nankai",  135.0, 33.0, 8.5),
        ("Kumamoto", 130.8, 32.8, 7.0),
        ("Noto",    137.2, 37.5, 7.5),
    ]
    for name, lon, lat, mag in regions:
        act = cond.mode_activation(lon, lat)
        top3 = np.argsort(np.abs(act))[::-1][:3]
        vec = cond.condition_for(lon, lat, mag, event_day=256)
        print(f"  {name:10s} M{mag}: top modes={top3+1}, "
              f"cond_norm={np.linalg.norm(vec[:30]):.2f}")

    labels = labeler.label_windows(window=512, stride=8)
    n_event = sum(1 for l in labels if np.any(l != 0))
    print(f"\nWindows: {len(labels)} total, {n_event} with events")
