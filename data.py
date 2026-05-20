"""
Phase 1: Windowed PCA Dataset for Diffusion Training
=====================================================
Loads pre-computed PCA results, creates overlapping windows of PCA
temporal coefficients, and wraps them in a PyTorch Dataset.

Usage:
    from emulator.data import PCAWindowDataset
    dataset = PCAWindowDataset(window=512, stride=1)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
"""

import numpy as np
import torch
from torch.utils.data import Dataset


def load_pca_results(path="emulator/pca_results.npz"):
    """Load saved PCA decomposition."""
    with np.load(path, allow_pickle=True) as f:
        return {
            "U": f["U"],           # (1800, d) spatial modes
            "S": f["S"],           # (d,) singular values
            "Vt": f["Vt"],         # (d, T) temporal coefficients
            "mu": f["mu"],         # (1800, 1) channel means
            "sigma": f["sigma"],   # (1800, 1) channel stds
            "d": int(f["d"]),
            "dates": f["dates"],
            "lons": f["lons"],
            "lats": f["lats"],
            "names": f["names"],
        }


class PCAWindowDataset(Dataset):
    """Sliding-window dataset over PCA temporal coefficients.

    Each sample is a (d, W) tensor representing a window of d PCA coefficient
    time series, each of length W days.

    The coefficients are the rows of S * Vt (scaled by singular values so that
    the magnitude reflects importance).

    If conditional=True, also returns a condition vector (5,) encoding the
    largest earthquake event in each window (location, magnitude, timing).
    """

    def __init__(self, window=512, stride=1, pca_path="emulator/pca_results.npz",
                 conditional=False):
        pca = load_pca_results(pca_path)

        # Temporal coefficients scaled by singular values: (d, T)
        # Use broadcasting instead of np.diag @ matmul to avoid BLAS/OpenMP conflicts
        self.coeffs = pca["S"][:, None] * pca["Vt"]  # (d, T)
        self.d, self.T = self.coeffs.shape
        self.window = window
        self.stride = stride
        self.conditional = conditional

        # Per-mode normalization for training stability
        self.mode_mean = self.coeffs.mean(axis=1, keepdims=True)  # (d, 1)
        self.mode_std = self.coeffs.std(axis=1, keepdims=True)    # (d, 1)
        self.mode_std[self.mode_std == 0] = 1.0
        self.coeffs_norm = (self.coeffs - self.mode_mean) / self.mode_std

        # Window start indices
        self.starts = list(range(0, self.T - window + 1, stride))

        # Build earthquake labels if conditional
        self._labels = None
        if conditional:
            from emulator.labels import WindowLabeler
            labeler = WindowLabeler()
            self._labels = labeler.label_windows(window=window, stride=stride)
            self.cond_dim = len(self._labels[0])  # 32

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        s = self.starts[idx]
        window = self.coeffs_norm[:, s : s + self.window]  # (d, W)
        x = torch.tensor(window, dtype=torch.float32)

        if self.conditional and self._labels is not None:
            cond = self._labels[idx]  # already a numpy array (32,)
            return x, torch.tensor(cond, dtype=torch.float32)
        return x

    def inverse_normalize(self, x):
        """Convert normalized PCA coefficients back to original scale.
        x: (d, W) or (batch, d, W) numpy array or tensor."""
        if isinstance(x, torch.Tensor):
            x = x.numpy()
        if x.ndim == 2:
            return x * self.mode_std + self.mode_mean
        # batch
        return x * self.mode_std[np.newaxis] + self.mode_mean[np.newaxis]

    def to_station_space(self, x, pca_path="emulator/pca_results.npz"):
        """Project PCA coefficients back to station space.
        x: (d, W) normalized PCA coefficients.
        Returns: (1800, W) station-space data in standardized units."""
        pca = load_pca_results(pca_path)
        U = pca["U"]  # (1800, d)
        S_inv = np.diag(1.0 / pca["S"])  # (d, d)
        x_scaled = self.inverse_normalize(x)  # (d, W) in original PCA scale
        # x_scaled = diag(S) @ Vt_window, so Vt_window = diag(1/S) @ x_scaled
        Vt_window = S_inv @ x_scaled
        # Reconstruct: X_std_approx = U @ diag(S) @ Vt_window = U @ x_scaled
        X_std = U @ x_scaled
        # Unstandardize
        return X_std * pca["sigma"] + pca["mu"]


if __name__ == "__main__":
    dataset = PCAWindowDataset(window=512, stride=1)
    print(f"Dataset: {len(dataset)} windows of shape ({dataset.d}, {dataset.window})")
    print(f"  PCA modes: {dataset.d}")
    print(f"  Total days: {dataset.T}")
    print(f"  Window: {dataset.window} days ({dataset.window / 365.25:.1f} years)")

    sample = dataset[0]
    print(f"  Sample shape: {sample.shape}")
    print(f"  Sample dtype: {sample.dtype}")
    print(f"  Sample range: [{sample.min():.3f}, {sample.max():.3f}]")

    # Quick test of round-trip
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)
    batch = next(iter(loader))
    print(f"  Batch shape: {batch.shape}")
