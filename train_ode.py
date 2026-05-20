"""
Stage 2: Neural ODE + Jump Function Training
==============================================
Freezes the VAE, encodes the full time series to latent space,
then trains the ODE drift and coseismic jump function.

Run:
    python -m emulator.train_ode
    python -m emulator.train_ode --epochs 500 --vae-checkpoint emulator/vae_checkpoints/vae_best.pt
"""

import copy
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

from emulator.vae_data import GNSSSnapshotDataset, GNSSSequenceDataset
from emulator.vae_model import SpatialVAE
from emulator.neural_ode import LatentODEModel


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_vae(checkpoint_path, device):
    """Load trained VAE and return model + encoded trajectory."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt["config"]

    vae = SpatialVAE(
        n_stations=config["n_stations"],
        latent_dim=config["latent_dim"],
    ).to(device)
    vae.load_state_dict(ckpt["ema_model"])
    vae.eval()

    return vae, config


def encode_all(vae, dataset, device, batch_size=256):
    """Encode entire time series through frozen VAE."""
    coords_t = torch.tensor(dataset.coords, device=device).unsqueeze(0)
    z_all = []

    with torch.no_grad():
        for i in range(0, len(dataset), batch_size):
            end = min(i + batch_size, len(dataset))
            batch = torch.tensor(
                dataset.X_std[:, :, i:end].transpose(2, 0, 1), device=device,
            )
            batch_coords = coords_t.expand(batch.shape[0], -1, -1)
            mu, _ = vae.encode(batch, batch_coords)
            z_all.append(mu.cpu().numpy())

    return np.concatenate(z_all, axis=0)  # (T, latent_dim)


def train_ode(
    epochs=500,
    batch_size=16,
    lr=1e-3,
    latent_dim=32,
    ode_hidden=128,
    jump_hidden=64,
    lambda_jump=10.0,
    max_segment_len=256,
    ema_decay=0.999,
    save_every=50,
    vae_checkpoint="emulator/vae_checkpoints/vae_best.pt",
    checkpoint_dir="emulator/ode_checkpoints",
):
    device = get_device()
    print(f"Device: {device}")

    # Load VAE and encode data
    print("Loading VAE...")
    vae, vae_config = load_vae(vae_checkpoint, device)
    latent_dim = vae_config["latent_dim"]

    dataset = GNSSSnapshotDataset()

    # Check for pre-encoded trajectory
    z_path = Path(vae_checkpoint).parent / "z_encoded.npy"
    if z_path.exists():
        print(f"Loading pre-encoded trajectory from {z_path}")
        z_all = np.load(z_path)
    else:
        print("Encoding full time series...")
        z_all = encode_all(vae, dataset, device)
        np.save(z_path, z_all)
        print(f"Saved to {z_path}")

    print(f"Latent trajectory: {z_all.shape}")

    # Per-dim std for weighted-MSE loss. Without this, dims with large variance
    # (e.g. those carrying the Tohoku step) are washed out by collapsed dims
    # contributing ~zero MSE; the optimum becomes "predict mean", and the
    # synthetic latent has 5–50× too little amplitude on dims that matter.
    per_dim_std = torch.tensor(z_all.std(axis=0), dtype=torch.float32, device=device)
    loss_weights = 1.0 / torch.clamp(per_dim_std, min=0.1)  # cap weight at 10
    loss_weights = loss_weights / loss_weights.mean()         # mean-1 normalize
    print(f"Per-dim loss weights: {loss_weights.cpu().numpy().round(2).tolist()}")

    # Build sequence dataset
    seq_dataset = GNSSSequenceDataset(z_all, dataset.dates, max_segment_len=max_segment_len)
    print(f"Segments: {len(seq_dataset)}")

    # Model
    model = LatentODEModel(
        latent_dim=latent_dim,
        hidden_dim=ode_hidden,
        jump_hidden_dim=jump_hidden,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ODE model: {n_params:,} params")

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
        epoch_ode_losses = []
        epoch_jump_losses = []

        # Iterate over segments
        indices = np.random.permutation(len(seq_dataset))
        for batch_start in range(0, len(indices), batch_size):
            batch_indices = indices[batch_start:batch_start + batch_size]

            ode_loss_accum = 0.0
            jump_loss_accum = 0.0
            n_ode = 0
            n_jump = 0

            for idx in batch_indices:
                seg = seq_dataset[idx]
                z_seg = seg["z"].to(device)      # (L, latent_dim)
                times = seg["times"].to(device)  # (L,)

                # ODE loss: integrate from z[0] and compare to z[1:]
                z0 = z_seg[0:1]  # (1, latent_dim)
                try:
                    z_pred = model(z0, times, method="rk4")  # (L, 1, latent_dim)
                    z_pred = z_pred.squeeze(1)                # (L, latent_dim)
                    sq_err = (z_pred - z_seg).pow(2)          # (L, D)
                    ode_loss = (sq_err * loss_weights).mean()
                    ode_loss_accum += ode_loss
                    n_ode += 1
                except Exception:
                    continue  # skip problematic segments

                # Jump loss (if segment ends at an earthquake)
                if seg["has_jump"]:
                    z_pre = z_seg[-1:].to(device)
                    c_eq = seg["jump_cond"].unsqueeze(0).to(device)
                    z_post_true = seg["z_post"].unsqueeze(0).to(device)
                    delta_z_pred = model.jump_func(z_pre, c_eq)
                    delta_z_true = z_post_true - z_pre
                    sq_err_j = (delta_z_pred - delta_z_true).pow(2)
                    jump_loss = (sq_err_j * loss_weights).mean()
                    jump_loss_accum += jump_loss
                    n_jump += 1

            if n_ode == 0:
                continue

            total_loss = ode_loss_accum / n_ode
            if n_jump > 0:
                total_loss += lambda_jump * jump_loss_accum / n_jump

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(ema_decay).add_(p.data, alpha=1 - ema_decay)

            epoch_ode_losses.append((ode_loss_accum / n_ode).item())
            if n_jump > 0:
                epoch_jump_losses.append((jump_loss_accum / n_jump).item())

        scheduler.step()
        avg_ode = np.mean(epoch_ode_losses) if epoch_ode_losses else 0
        avg_jump = np.mean(epoch_jump_losses) if epoch_jump_losses else 0
        losses_history.append({"ode": avg_ode, "jump": avg_jump})

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - t_start
            print(f"Epoch {epoch:4d}/{epochs}  "
                  f"ode={avg_ode:.6f}  jump={avg_jump:.6f}  "
                  f"elapsed={elapsed/60:.0f}m")

        if epoch % save_every == 0:
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "losses": losses_history,
                "config": {
                    "latent_dim": latent_dim,
                    "ode_hidden": ode_hidden,
                    "jump_hidden": jump_hidden,
                },
            }
            torch.save(ckpt, f"{checkpoint_dir}/ode_epoch{epoch:04d}.pt")
            if avg_ode < best_loss:
                best_loss = avg_ode
                torch.save(ckpt, f"{checkpoint_dir}/ode_best.pt")

    # Save final
    torch.save({
        "epoch": epochs,
        "model": model.state_dict(),
        "ema_model": ema_model.state_dict(),
        "losses": losses_history,
        "config": {"latent_dim": latent_dim, "ode_hidden": ode_hidden, "jump_hidden": jump_hidden},
    }, f"{checkpoint_dir}/ode_final.pt")

    # Plot losses
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].semilogy([l["ode"] for l in losses_history])
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("ODE Loss"); axes[0].set_title("ODE Drift")
    axes[1].semilogy([l["jump"] for l in losses_history if l["jump"] > 0])
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Jump Loss"); axes[1].set_title("Coseismic Jump")
    plt.tight_layout()
    plt.savefig(f"{checkpoint_dir}/ode_losses.png", dpi=150)
    plt.show()

    print(f"\nTraining complete. Total: {(time.time()-t_start)/60:.0f} min")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--vae-checkpoint", default="emulator/vae_checkpoints/vae_best.pt")
    parser.add_argument("--max-segment-len", type=int, default=256)
    parser.add_argument("--ode-hidden", type=int, default=128)
    parser.add_argument("--lambda-jump", type=float, default=10.0)
    parser.add_argument("--checkpoint-dir", default="emulator/ode_checkpoints")
    args = parser.parse_args()

    train_ode(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        vae_checkpoint=args.vae_checkpoint,
        max_segment_len=args.max_segment_len,
        ode_hidden=args.ode_hidden,
        lambda_jump=args.lambda_jump,
        checkpoint_dir=args.checkpoint_dir,
    )
