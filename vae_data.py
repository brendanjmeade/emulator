"""
Data Loading for VAE + Neural ODE
==================================
Serves individual daily GNSS snapshots as (600, 3) tensors with
station coordinates, plus earthquake-segmented sequences for ODE training.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from emulator.labels import WindowLabeler


def load_raw_gnss(path="gps_arrays_contiguous_N600_K4.npz"):
    """Load raw GNSS data and station metadata."""
    with np.load(path, allow_pickle=True) as f:
        return {
            "e": f["gps_e"],       # (600, 7233)
            "n": f["gps_n"],
            "h": f["gps_h"],
            "lons": f["gps_lons"], # (600,)
            "lats": f["gps_lats"],
            "names": f["gps_names"],
            "dates": f["gps_dates"],
        }


def compute_standardization(data):
    """Per-station, per-component standardization parameters."""
    # Stack to (600, 3, T)
    X = np.stack([data["e"], data["n"], data["h"]], axis=1)  # (600, 3, 7233)
    with np.errstate(all="ignore"):
        mu = np.nanmean(X, axis=2, keepdims=True)     # (600, 3, 1)
        sigma = np.nanstd(X, axis=2, keepdims=True)   # (600, 3, 1)
    sigma = np.nan_to_num(sigma, nan=1.0)
    sigma[sigma == 0] = 1.0
    mu = np.nan_to_num(mu, nan=0.0)
    return mu, sigma


def normalize_coords(lons, lats):
    """Normalize station coordinates to roughly [0, 1]."""
    lon_norm = (lons - 125.0) / 25.0   # Japan: ~125-150E
    lat_norm = (lats - 24.0) / 22.0    # Japan: ~24-46N
    return np.stack([lon_norm, lat_norm], axis=1).astype(np.float32)  # (600, 2)


class GNSSSnapshotDataset(Dataset):
    """Individual daily GNSS snapshots for VAE training.

    Each sample is:
        x: (600, 3) standardized displacement [E, N, H]
        coords: (600, 2) normalized station coordinates [lon, lat]
    """

    def __init__(self, path="gps_arrays_contiguous_N600_K4.npz"):
        data = load_raw_gnss(path)
        self.mu, self.sigma = compute_standardization(data)

        # Stack and standardize: (600, 3, T)
        X = np.stack([data["e"], data["n"], data["h"]], axis=1)
        X = np.nan_to_num(X, nan=0.0)
        self.X_std = ((X - self.mu) / self.sigma).astype(np.float32)  # (600, 3, T)

        self.coords = normalize_coords(data["lons"], data["lats"])  # (600, 2)
        self.n_stations = len(data["lons"])
        self.n_days = self.X_std.shape[2]

        # Store raw metadata for inverse transform
        self.lons = data["lons"]
        self.lats = data["lats"]
        self.names = data["names"]
        self.dates = data["dates"]

    def __len__(self):
        return self.n_days

    def __getitem__(self, idx):
        x = torch.tensor(self.X_std[:, :, idx])           # (600, 3)
        coords = torch.tensor(self.coords)                  # (600, 2)
        return x, coords

    def inverse_transform(self, x_std):
        """Convert standardized (batch, 600, 3) back to mm."""
        if isinstance(x_std, torch.Tensor):
            x_std = x_std.detach().cpu().numpy()
        mu = self.mu.squeeze(-1)      # (600, 3)
        sigma = self.sigma.squeeze(-1)
        return x_std * sigma + mu


class GNSSSequenceDataset(Dataset):
    """Earthquake-segmented sequences for Neural ODE training.

    Each sample is a segment of the latent trajectory between two
    earthquakes (or between start/end and an earthquake).

    Returns:
        z_segment: (seg_len, latent_dim) encoded latent states
        times: (seg_len,) absolute fractional time within the full series, in [0, 1]
        has_jump: bool — whether this segment ends with a coseismic jump
        jump_cond: (3,) [lon_norm, lat_norm, mag_norm] if has_jump, else zeros
        z_post_jump: (latent_dim,) latent state after jump (if has_jump)
    """

    def __init__(self, z_all, dates, max_segment_len=256,
                 cmt_path="/home/meade/Desktop/japan-org/gnss_rep/cmt.npz",
                 gnss_path="gps_arrays_contiguous_N600_K4.npz"):
        """
        Args:
            z_all: (T, latent_dim) encoded latent states for all days
            dates: (T,) datetime64 array
            max_segment_len: Maximum segment length for training efficiency
        """
        self.z_all = z_all
        self.max_len = max_segment_len
        self.T_total = len(z_all)

        # Get earthquake times from catalog
        labeler = WindowLabeler(cmt_path=cmt_path, gnss_path=gnss_path)
        eq_days = labeler.catalog.day_indices
        eq_lons = labeler.catalog.lons
        eq_lats = labeler.catalog.lats
        eq_mags = labeler.catalog.mags

        # Build segments: intervals between earthquakes
        T = len(z_all)
        boundaries = sorted(set([0] + list(eq_days) + [T - 1]))

        self.segments = []
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]
            if end - start < 5:
                continue

            # Check if this segment ends with an earthquake
            eq_mask = eq_days == end
            has_jump = np.any(eq_mask)
            if has_jump:
                eq_idx = np.where(eq_mask)[0][0]
                jump_cond = np.array([
                    (eq_lons[eq_idx] - 125.0) / 25.0,
                    (eq_lats[eq_idx] - 24.0) / 22.0,
                    (eq_mags[eq_idx] - 5.5) / 4.0,
                ], dtype=np.float32)
                z_post = z_all[min(end + 1, T - 1)]
            else:
                jump_cond = np.zeros(3, dtype=np.float32)
                z_post = z_all[end]

            self.segments.append({
                "start": start,
                "end": end,
                "has_jump": has_jump,
                "jump_cond": jump_cond,
                "z_post": z_post,
            })

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        seg = self.segments[idx]
        start, end = seg["start"], seg["end"]

        # Subsample if too long
        seg_len = end - start
        if seg_len > self.max_len:
            offset = np.random.randint(0, seg_len - self.max_len)
            start = start + offset
            end = start + self.max_len

        z_seg = torch.tensor(self.z_all[start:end], dtype=torch.float32)
        # Absolute fractional time within the full series, consistent with
        # inference-time integrate_with_jumps (total_time = total_days / T_total).
        times = torch.linspace(start / self.T_total,
                               (end - 1) / self.T_total,
                               end - start)

        return {
            "z": z_seg,                                           # (L, latent_dim)
            "times": times,                                        # (L,)
            "has_jump": seg["has_jump"],
            "jump_cond": torch.tensor(seg["jump_cond"]),           # (3,)
            "z_post": torch.tensor(seg["z_post"], dtype=torch.float32),
        }


if __name__ == "__main__":
    dataset = GNSSSnapshotDataset()
    print(f"Snapshot dataset: {len(dataset)} days")
    x, coords = dataset[0]
    print(f"  x: {x.shape}, coords: {coords.shape}")
    print(f"  x range: [{x.min():.3f}, {x.max():.3f}]")

    loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)
    batch_x, batch_c = next(iter(loader))
    print(f"  Batch: x={batch_x.shape}, coords={batch_c.shape}")
