"""
Spatial VAE for GNSS Displacement Fields
==========================================
Encodes daily (600, 3) displacement snapshots into a 32-dim latent
space using station-grouped MLPs with cross-station attention.
Station coordinates are embedded, enabling spatial awareness.
"""

import math
import torch
import torch.nn as nn


class CoordEmbedding(nn.Module):
    """Embed normalized station coordinates (lon, lat) into feature space."""

    def __init__(self, coord_dim=2, embed_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(coord_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, coords):
        # coords: (batch, n_stations, 2)
        return self.net(coords)  # (batch, n_stations, embed_dim)


class StationEncoder(nn.Module):
    """Encode (batch, 600, 3) displacement snapshots → (batch, latent_dim) μ, logvar.

    Architecture:
      1. Per-station: concat displacement (3) + coord embedding (16) → project to 64
      2. Cross-station: 2× TransformerEncoder layers (d=64, 4 heads)
      3. Pool: mean over stations → (64,) → linear → μ, logvar
    """

    def __init__(self, n_components=3, coord_embed_dim=16, hidden_dim=64,
                 n_heads=4, n_layers=2, latent_dim=32):
        super().__init__()
        self.coord_embed = CoordEmbedding(2, coord_embed_dim)
        self.input_proj = nn.Linear(n_components + coord_embed_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            batch_first=True, dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x, coords):
        """
        Args:
            x: (batch, n_stations, 3) displacement
            coords: (batch, n_stations, 2) normalized (lon, lat)
        Returns:
            mu: (batch, latent_dim)
            logvar: (batch, latent_dim)
        """
        # Per-station features
        c = self.coord_embed(coords)                          # (B, 600, 16)
        h = torch.cat([x, c], dim=-1)                        # (B, 600, 19)
        h = self.input_proj(h)                                # (B, 600, 64)

        # Cross-station attention
        h = self.transformer(h)                               # (B, 600, 64)

        # Pool over stations
        h = h.mean(dim=1)                                     # (B, 64)

        return self.mu_head(h), self.logvar_head(h)


class StationDecoder(nn.Module):
    """Decode (batch, latent_dim) → (batch, 600, 3) displacement snapshots.

    Architecture:
      1. Project latent → (64,), broadcast to all stations + add coord embed
      2. 2× TransformerEncoder layers (d=64, 4 heads)
      3. Per-station MLP: 64 → 3
    """

    def __init__(self, n_stations=600, n_components=3, coord_embed_dim=16,
                 hidden_dim=64, n_heads=4, n_layers=2, latent_dim=32):
        super().__init__()
        self.n_stations = n_stations
        self.coord_embed = CoordEmbedding(2, coord_embed_dim)
        self.latent_proj = nn.Linear(latent_dim, hidden_dim)

        # Combine broadcast latent + coord embedding
        self.combine = nn.Linear(hidden_dim + coord_embed_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            batch_first=True, dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.output_proj = nn.Linear(hidden_dim, n_components)

    def forward(self, z, coords):
        """
        Args:
            z: (batch, latent_dim)
            coords: (batch, n_stations, 2)
        Returns:
            x_hat: (batch, n_stations, 3)
        """
        B = z.shape[0]

        # Broadcast latent to all stations
        h = self.latent_proj(z)                               # (B, 64)
        h = h.unsqueeze(1).expand(B, self.n_stations, -1)     # (B, 600, 64)

        # Add coordinate embedding
        c = self.coord_embed(coords)                          # (B, 600, 16)
        h = torch.cat([h, c], dim=-1)                         # (B, 600, 80)
        h = self.combine(h)                                   # (B, 600, 64)

        # Cross-station attention
        h = self.transformer(h)                               # (B, 600, 64)

        # Per-station output
        return self.output_proj(h)                            # (B, 600, 3)


class SpatialVAE(nn.Module):
    """Variational Autoencoder for GNSS displacement fields.

    Encodes daily (600, 3) snapshots into a structured latent space
    using station-aware attention. The latent space captures both
    interseismic and coseismic spatial patterns.
    """

    def __init__(self, n_stations=600, n_components=3, latent_dim=32,
                 hidden_dim=64, n_heads=4, n_layers=2, coord_embed_dim=16):
        super().__init__()
        self.latent_dim = latent_dim

        self.encoder = StationEncoder(
            n_components=n_components,
            coord_embed_dim=coord_embed_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            latent_dim=latent_dim,
        )

        self.decoder = StationDecoder(
            n_stations=n_stations,
            n_components=n_components,
            coord_embed_dim=coord_embed_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            latent_dim=latent_dim,
        )

    def encode(self, x, coords):
        return self.encoder(x, coords)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, coords):
        return self.decoder(z, coords)

    def forward(self, x, coords):
        mu, logvar = self.encode(x, coords)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z, coords)
        return x_hat, mu, logvar

    def loss(self, x, x_hat, mu, logvar, beta=1.0):
        """ELBO loss with beta-VAE weighting."""
        recon_loss = nn.functional.mse_loss(x_hat, x, reduction="mean")
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + beta * kl_loss, recon_loss, kl_loss

    def sample(self, n_samples, coords, device="cpu"):
        """Sample from the prior and decode."""
        z = torch.randn(n_samples, self.latent_dim, device=device)
        coords = coords.unsqueeze(0).expand(n_samples, -1, -1).to(device)
        return self.decode(z, coords)


if __name__ == "__main__":
    model = SpatialVAE(n_stations=600, latent_dim=32)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SpatialVAE parameters: {n_params:,}")

    x = torch.randn(4, 600, 3)
    coords = torch.randn(4, 600, 2)

    x_hat, mu, logvar = model(x, coords)
    print(f"Input:   {x.shape}")
    print(f"Output:  {x_hat.shape}")
    print(f"Latent:  mu={mu.shape}, logvar={logvar.shape}")

    loss, recon, kl = model.loss(x, x_hat, mu, logvar, beta=0.01)
    print(f"Loss: {loss.item():.4f} (recon={recon.item():.4f}, kl={kl.item():.4f})")

    loss.backward()
    print("Backward OK")
