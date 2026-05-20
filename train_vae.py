"""
Stage 1: VAE Training
======================
Train the Spatial VAE on individual daily GNSS snapshots.
KL annealing prevents posterior collapse.

Run:
    python -m emulator.train_vae
    python -m emulator.train_vae --epochs 500 --latent-dim 32
"""

import copy
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

from emulator.vae_data import GNSSSnapshotDataset
from emulator.vae_model import SpatialVAE


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_vae(
    epochs=300,
    batch_size=128,
    lr=1e-3,
    latent_dim=32,
    beta_start=0.0,
    beta_end=1.0,
    beta_warmup=100,
    ema_decay=0.999,
    save_every=50,
    checkpoint_dir="emulator/vae_checkpoints",
):
    device = get_device()
    print(f"Device: {device}")

    dataset = GNSSSnapshotDataset()
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0,
    )
    print(f"Dataset: {len(dataset)} snapshots, {dataset.n_stations} stations")
    print(f"Batches per epoch: {len(loader)}")

    model = SpatialVAE(
        n_stations=dataset.n_stations, latent_dim=latent_dim,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} params, latent_dim={latent_dim}")

    ema_model = copy.deepcopy(model)
    ema_model.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    losses_history = []
    best_loss = float("inf")
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        # KL annealing
        beta = beta_start + (beta_end - beta_start) * min(epoch / beta_warmup, 1.0)

        epoch_losses = {"total": [], "recon": [], "kl": []}

        for batch_x, batch_coords in loader:
            batch_x = batch_x.to(device)
            batch_coords = batch_coords.to(device)

            x_hat, mu, logvar = model(batch_x, batch_coords)
            loss, recon, kl = model.loss(batch_x, x_hat, mu, logvar, beta=beta)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(ema_decay).add_(p.data, alpha=1 - ema_decay)

            epoch_losses["total"].append(loss.item())
            epoch_losses["recon"].append(recon.item())
            epoch_losses["kl"].append(kl.item())

        scheduler.step()
        avg = {k: np.mean(v) for k, v in epoch_losses.items()}
        losses_history.append(avg)

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - t_start
            print(f"Epoch {epoch:4d}/{epochs}  "
                  f"loss={avg['total']:.6f} recon={avg['recon']:.6f} kl={avg['kl']:.4f}  "
                  f"β={beta:.3f}  lr={scheduler.get_last_lr()[0]:.2e}  "
                  f"elapsed={elapsed/60:.0f}m")

        if epoch % save_every == 0:
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "losses": losses_history,
                "config": {
                    "latent_dim": latent_dim,
                    "n_stations": dataset.n_stations,
                },
                "standardization": {
                    "mu": dataset.mu,
                    "sigma": dataset.sigma,
                },
            }
            torch.save(ckpt, f"{checkpoint_dir}/vae_epoch{epoch:04d}.pt")
            if avg["total"] < best_loss:
                best_loss = avg["total"]
                torch.save(ckpt, f"{checkpoint_dir}/vae_best.pt")

    # Save final
    torch.save({
        "epoch": epochs,
        "model": model.state_dict(),
        "ema_model": ema_model.state_dict(),
        "losses": losses_history,
        "config": {"latent_dim": latent_dim, "n_stations": dataset.n_stations},
        "standardization": {"mu": dataset.mu, "sigma": dataset.sigma},
    }, f"{checkpoint_dir}/vae_final.pt")

    # Plot losses
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key in zip(axes, ["total", "recon", "kl"]):
        vals = [l[key] for l in losses_history]
        ax.semilogy(vals)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key)
        ax.set_title(key.capitalize())
    plt.tight_layout()
    plt.savefig(f"{checkpoint_dir}/vae_losses.png", dpi=150)
    plt.show()

    # Visualize latent trajectory
    print("\nEncoding full time series for latent visualization...")
    model.eval()
    coords_t = torch.tensor(dataset.coords, device=device).unsqueeze(0)

    z_all = []
    with torch.no_grad():
        for i in range(0, len(dataset), batch_size):
            end = min(i + batch_size, len(dataset))
            batch = torch.tensor(dataset.X_std[:, :, i:end].transpose(2, 0, 1),
                                 device=device)
            batch_coords = coords_t.expand(batch.shape[0], -1, -1)
            mu, _ = model.encode(batch, batch_coords)
            z_all.append(mu.cpu().numpy())

    z_all = np.concatenate(z_all, axis=0)  # (7233, 32)
    print(f"Latent trajectory: {z_all.shape}")

    # Save encoded trajectory for ODE training
    np.save(f"{checkpoint_dir}/z_encoded.npy", z_all)
    print(f"Saved {checkpoint_dir}/z_encoded.npy")

    # Plot first 3 latent dims
    fig, axes = plt.subplots(3, 1, figsize=(14, 6), sharex=True)
    for i in range(3):
        axes[i].plot(z_all[:, i], linewidth=0.5, color="k")
        axes[i].set_ylabel(f"z_{i+1}")
        axes[i].axvline(2059, color="red", linewidth=0.5, linestyle="--", alpha=0.5)
    axes[-1].set_xlabel("Day")
    axes[0].set_title("VAE latent trajectory (red = Tohoku)")
    plt.tight_layout()
    plt.savefig(f"{checkpoint_dir}/vae_latent_trajectory.png", dpi=150)
    plt.show()

    print(f"\nTraining complete. Total: {(time.time()-t_start)/60:.0f} min")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_vae(
        epochs=args.epochs,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim,
        lr=args.lr,
    )
