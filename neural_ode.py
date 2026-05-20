"""
Neural ODE + Jump Function for Latent GNSS Dynamics
=====================================================
Models continuous-time dynamics in the VAE latent space:
  - Drift f(z, t): interseismic accumulation + postseismic relaxation
  - Jump g(z, c): coseismic displacement at earthquake times

Uses torchdiffeq for ODE integration.
"""

import math
import torch
import torch.nn as nn
from torchdiffeq import odeint


class SinusoidalTimeEmb(nn.Module):
    """Sinusoidal embedding for continuous time."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        # t: scalar or (batch,)
        if t.dim() == 0:
            t = t.unsqueeze(0)
        half = self.dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
        args = t[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ODEFunc(nn.Module):
    """Right-hand side of the latent ODE: dz/dt = f(z, t).

    3-layer MLP with residual connections and time embedding.
    Learns interseismic drift and postseismic relaxation dynamics.
    """

    def __init__(self, latent_dim=32, hidden_dim=128, time_emb_dim=16):
        super().__init__()
        self.time_embed = SinusoidalTimeEmb(time_emb_dim)

        input_dim = latent_dim + time_emb_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        # Initialize last layer near zero so initial dynamics are small
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, t, z):
        """
        Args:
            t: scalar time (required by torchdiffeq)
            z: (batch, latent_dim) current state
        Returns:
            dz/dt: (batch, latent_dim)
        """
        t_emb = self.time_embed(t.expand(z.shape[0]))  # (batch, time_emb_dim)
        h = torch.cat([z, t_emb], dim=-1)               # (batch, latent_dim + time_emb)
        return self.net(h)


class JumpFunction(nn.Module):
    """Learned coseismic jump: Δz = g(z_pre, c_eq).

    Takes the pre-earthquake latent state and earthquake conditioning
    (normalized lon, lat, magnitude) and outputs the latent-space
    coseismic displacement.
    """

    def __init__(self, latent_dim=32, cond_dim=3, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_pre, c_eq):
        """
        Args:
            z_pre: (batch, latent_dim) pre-earthquake state
            c_eq: (batch, 3) [lon_norm, lat_norm, mag_norm]
        Returns:
            delta_z: (batch, latent_dim) coseismic jump
        """
        h = torch.cat([z_pre, c_eq], dim=-1)
        return self.net(h)


class LatentODEModel(nn.Module):
    """Complete latent dynamics model: ODE drift + coseismic jumps.

    Integrates the ODE between earthquake times, applying learned jumps
    at each event.
    """

    def __init__(self, latent_dim=32, hidden_dim=128, time_emb_dim=16,
                 jump_hidden_dim=64, cond_dim=3):
        super().__init__()
        self.latent_dim = latent_dim
        self.ode_func = ODEFunc(latent_dim, hidden_dim, time_emb_dim)
        self.jump_func = JumpFunction(latent_dim, cond_dim, jump_hidden_dim)

    def integrate_segment(self, z0, t_span, method="dopri5", rtol=1e-4, atol=1e-5):
        """Integrate ODE over a time span without jumps.

        Args:
            z0: (batch, latent_dim) initial state
            t_span: (n_times,) evaluation times
            method: ODE solver ('dopri5', 'rk4', 'euler')

        Returns:
            z_trajectory: (n_times, batch, latent_dim)
        """
        return odeint(self.ode_func, z0, t_span, method=method, rtol=rtol, atol=atol)

    def integrate_with_jumps(self, z0, total_time, eq_times, eq_conds,
                              dt=1.0, method="rk4"):
        """Integrate ODE with coseismic jumps at specified times.

        Args:
            z0: (batch, latent_dim) initial state
            total_time: total integration time (in normalized units)
            eq_times: list of earthquake times (normalized to [0, total_time])
            eq_conds: list of (batch, 3) condition tensors [lon, lat, mag]
            dt: time step for output (normalized)
            method: ODE solver

        Returns:
            z_all: (n_output_times, batch, latent_dim)
            times: (n_output_times,)
        """
        device = z0.device
        n_steps = int(total_time / dt) + 1
        times_out = torch.linspace(0, total_time, n_steps, device=device)

        # Sort earthquakes by time
        if len(eq_times) > 0:
            eq_order = sorted(range(len(eq_times)), key=lambda i: eq_times[i])
            eq_times = [eq_times[i] for i in eq_order]
            eq_conds = [eq_conds[i] for i in eq_order]

        # Build segment boundaries
        boundaries = [0.0] + [t for t in eq_times if 0 < t < total_time] + [total_time]

        z_segments = []
        z_current = z0

        for i in range(len(boundaries) - 1):
            t_start = boundaries[i]
            t_end = boundaries[i + 1]

            # Find output times in this segment
            mask = (times_out >= t_start) & (times_out <= t_end)
            t_seg = times_out[mask]
            if len(t_seg) < 2:
                t_seg = torch.tensor([t_start, t_end], device=device)

            # Integrate this segment
            z_seg = odeint(self.ode_func, z_current, t_seg, method=method)
            z_segments.append((t_seg, z_seg))

            # Apply jump at boundary (if it's an earthquake time)
            z_current = z_seg[-1]  # end of segment
            eq_idx = i  # corresponds to i-th earthquake (0-indexed from first eq)
            if eq_idx < len(eq_conds) and i < len(boundaries) - 2:
                delta_z = self.jump_func(z_current, eq_conds[eq_idx])
                z_current = z_current + delta_z

        # Concatenate all segments at output times
        z_all = torch.zeros(n_steps, z0.shape[0], self.latent_dim, device=device)
        for t_seg, z_seg in z_segments:
            for j, t in enumerate(t_seg):
                idx = torch.argmin((times_out - t).abs())
                z_all[idx] = z_seg[j]

        return z_all, times_out

    def forward(self, z0, t_span, method="rk4"):
        """Simple forward pass for training (no jumps)."""
        return self.integrate_segment(z0, t_span, method=method)


if __name__ == "__main__":
    model = LatentODEModel(latent_dim=32)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"LatentODEModel parameters: {n_params:,}")

    # Test ODE integration
    z0 = torch.randn(2, 32)
    t_span = torch.linspace(0, 1, 50)

    z_traj = model(z0, t_span)
    print(f"ODE trajectory: {z_traj.shape}")  # (50, 2, 32)

    # Test jump
    c_eq = torch.randn(2, 3)
    delta_z = model.jump_func(z0, c_eq)
    print(f"Jump: {delta_z.shape}")

    # Test backward
    loss = z_traj.mean()
    loss.backward()
    print("Backward OK")
