"""
Training Loop for GNSS Diffusion Emulator
==========================================
Trains the 1D U-Net diffusion model on windowed PCA coefficients.

Run:
    python -m emulator.train
"""

import copy
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from emulator.data import PCAWindowDataset
from emulator.unet1d import UNet1d
from emulator.diffusion import GaussianDiffusion


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    # MPS (Apple Silicon) can segfault on backward pass with some ops; use CPU
    return torch.device("cpu")


def train(
    epochs=100,
    batch_size=32,
    lr=1e-4,
    weight_decay=0.01,
    window=512,
    stride=8,
    ema_decay=0.999,
    save_every=25,
    sample_every=25,
    n_sample=4,
    checkpoint_dir="emulator/checkpoints",
):
    device = get_device()
    print(f"Device: {device}")

    # Data
    dataset = PCAWindowDataset(window=window, stride=stride)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0,
    )
    print(f"Dataset: {len(dataset)} windows, d={dataset.d}, W={window}")
    print(f"Batches per epoch: {len(loader)}")

    # Model — use smaller architecture for CPU training
    model = UNet1d(
        in_channels=dataset.d,
        base_channels=32,
        channel_mults=(1, 2, 2),
        attn_levels=(2,),
    ).to(device)
    diffusion = GaussianDiffusion(model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # EMA copy
    ema_model = copy.deepcopy(model)
    ema_model.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    losses = []
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []

        for batch in loader:
            batch = batch.to(device)
            loss = diffusion.training_loss(batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # EMA update
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(ema_decay).add_(p.data, alpha=1 - ema_decay)

            epoch_losses.append(loss.item())

        scheduler.step()
        avg_loss = np.mean(epoch_losses)
        losses.append(avg_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{epochs}  loss={avg_loss:.6f}  lr={scheduler.get_last_lr()[0]:.2e}")

        # Save checkpoint
        if epoch % save_every == 0:
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "losses": losses,
                "dataset_config": {"window": window, "d": dataset.d},
            }
            path = f"{checkpoint_dir}/ckpt_epoch{epoch:04d}.pt"
            torch.save(ckpt, path)

            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(ckpt, f"{checkpoint_dir}/ckpt_best.pt")

        # Generate samples for visual inspection
        if epoch % sample_every == 0:
            plot_samples(diffusion, ema_model, dataset, n_sample, epoch, device, checkpoint_dir)

    # Save final
    torch.save({
        "epoch": epochs,
        "model": model.state_dict(),
        "ema_model": ema_model.state_dict(),
        "losses": losses,
        "dataset_config": {"window": window, "d": dataset.d},
    }, f"{checkpoint_dir}/ckpt_final.pt")

    # Plot loss curve
    plt.figure(figsize=(10, 4))
    plt.semilogy(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training loss")
    plt.tight_layout()
    plt.savefig(f"{checkpoint_dir}/loss_curve.png", dpi=150)
    plt.show()
    print("Training complete.")


def plot_samples(diffusion, ema_model, dataset, n_sample, epoch, device, save_dir):
    """Generate and plot sample PCA coefficient windows."""
    # Swap in EMA model for sampling
    orig_model = diffusion.model
    diffusion.model = ema_model

    shape = (n_sample, dataset.d, dataset.window)
    samples = diffusion.sample_ddim(shape, device=device, steps=50)
    samples = samples.cpu().numpy()

    diffusion.model = orig_model

    # Get a real batch for comparison
    real = dataset[len(dataset) // 2].numpy()  # (d, W)

    fig, axes = plt.subplots(min(6, dataset.d), 2, figsize=(14, 2 * min(6, dataset.d)))
    for i in range(min(6, dataset.d)):
        # Real
        axes[i, 0].plot(real[i], linewidth=0.5, color="k")
        if i == 0:
            axes[i, 0].set_title("Real")
        axes[i, 0].set_ylabel(f"PC {i+1}")

        # Generated
        for s in range(n_sample):
            axes[i, 1].plot(samples[s, i], linewidth=0.5, alpha=0.7)
        if i == 0:
            axes[i, 1].set_title("Generated (DDIM 50 steps)")

    plt.suptitle(f"Epoch {epoch}", y=1.01)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/samples_epoch{epoch:04d}.png", dpi=150, bbox_inches="tight")
    plt.close()


def train_conditional(
    epochs=100,
    batch_size=32,
    lr=1e-4,
    weight_decay=0.01,
    window=512,
    stride=8,
    ema_decay=0.999,
    save_every=25,
    sample_every=25,
    n_sample=4,
    cond_dropout=0.15,
    base_channels=32,
    channel_mults=(1, 2, 2),
    attn_levels=(2,),
    checkpoint_dir="emulator/checkpoints_cond",
):
    """Train a conditional diffusion model with classifier-free guidance.

    Same as train() but:
    - Dataset returns (window, condition_vector) pairs
    - U-Net accepts a 5-dim condition vector (event flag, lon, lat, mag, day)
    - Random dropout of conditioning (set to zeros) with probability cond_dropout
    - Checkpoints store architecture config for loading with conditional.py
    """
    device = get_device()
    print(f"Device: {device}")

    # Data (conditional=True adds earthquake labels)
    dataset = PCAWindowDataset(window=window, stride=stride, conditional=True)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0,
    )
    print(f"Dataset: {len(dataset)} windows, d={dataset.d}, W={window}")
    print(f"Batches per epoch: {len(loader)}")

    # Conditional model — cond_dim from dataset (32 for physics-based conditioning)
    from emulator.labels import COND_DIM
    cond_dim = getattr(dataset, "cond_dim", COND_DIM)
    model = UNet1d(
        in_channels=dataset.d,
        base_channels=base_channels,
        channel_mults=channel_mults,
        attn_levels=attn_levels,
        cond_dim=cond_dim,
    ).to(device)
    diffusion = GaussianDiffusion(model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} (cond_dim={cond_dim})")
    print(f"Condition dropout: {cond_dropout:.0%}")

    # EMA copy
    ema_model = copy.deepcopy(model)
    ema_model.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    losses = []
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []

        for batch_x, batch_cond in loader:
            batch_x = batch_x.to(device)
            batch_cond = batch_cond.to(device)

            # CFG dropout: randomly zero out condition vectors
            drop_mask = torch.rand(batch_x.shape[0], device=device) < cond_dropout
            batch_cond = batch_cond.clone()
            batch_cond[drop_mask] = 0.0

            # Forward: add noise and predict it (with condition)
            batch_size_actual = batch_x.shape[0]
            t = torch.randint(0, diffusion.timesteps, (batch_size_actual,), device=device)
            noise = torch.randn_like(batch_x)
            x_noisy, _ = diffusion.q_sample(batch_x, t, noise)
            predicted_noise = model(x_noisy, t, batch_cond)
            loss = torch.nn.functional.mse_loss(predicted_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # EMA update
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(ema_decay).add_(p.data, alpha=1 - ema_decay)

            epoch_losses.append(loss.item())

        scheduler.step()
        avg_loss = np.mean(epoch_losses)
        losses.append(avg_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{epochs}  loss={avg_loss:.6f}  lr={scheduler.get_last_lr()[0]:.2e}")

        # Save checkpoint (with architecture config for loading)
        if epoch % save_every == 0:
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "losses": losses,
                "dataset_config": {
                    "window": window,
                    "d": dataset.d,
                    "base_channels": base_channels,
                    "channel_mults": list(channel_mults),
                    "attn_levels": list(attn_levels),
                    "cond_dim": cond_dim,
                },
            }
            path = f"{checkpoint_dir}/cond_epoch{epoch:04d}.pt"
            torch.save(ckpt, path)

            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(ckpt, f"{checkpoint_dir}/cond_best.pt")

        # Generate conditional samples for visual inspection
        if epoch % sample_every == 0:
            plot_conditional_samples(diffusion, ema_model, dataset, epoch, device, checkpoint_dir)

    # Save final
    torch.save({
        "epoch": epochs,
        "model": model.state_dict(),
        "ema_model": ema_model.state_dict(),
        "losses": losses,
        "dataset_config": {
            "window": window,
            "d": dataset.d,
            "base_channels": base_channels,
            "channel_mults": list(channel_mults),
            "attn_levels": list(attn_levels),
        },
    }, f"{checkpoint_dir}/cond_final.pt")

    # Plot loss curve
    plt.figure(figsize=(10, 4))
    plt.semilogy(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Conditional training loss")
    plt.tight_layout()
    plt.savefig(f"{checkpoint_dir}/cond_loss_curve.png", dpi=150)
    plt.show()
    print("Conditional training complete.")


def plot_conditional_samples(diffusion, ema_model, dataset, epoch, device, save_dir):
    """Generate conditional samples for a few different scenarios."""
    from emulator.conditional import Scenario, ConditionalDiffusion

    orig_model = diffusion.model
    diffusion.model = ema_model
    cond_diff = ConditionalDiffusion(diffusion, guidance_scale=3.0)

    scenarios = [
        Scenario.quiet(),
        Scenario.from_name("tohoku", magnitude=9.0, event_day=256),
        Scenario.from_name("nankai", magnitude=8.5, event_day=256),
    ]

    fig, axes = plt.subplots(6, len(scenarios), figsize=(5 * len(scenarios), 12))

    for col, scenario in enumerate(scenarios):
        cond_vec = scenario.to_condition_vector(dataset.window)
        cond = torch.tensor(cond_vec, dtype=torch.float32).unsqueeze(0).to(device)
        shape = (1, dataset.d, dataset.window)

        sample = cond_diff.sample_ddim_cfg(cond, shape, device=device, steps=50)
        sample = sample[0].cpu().numpy()

        for row in range(6):
            ax = axes[row, col]
            ax.plot(sample[row], linewidth=0.5, color="k")
            if row == 0:
                ax.set_title(scenario.describe(), fontsize=8)
            if col == 0:
                ax.set_ylabel(f"PC {row+1}")
            if scenario.event_mag > 0:
                ax.axvline(scenario.event_day, color="red", linewidth=0.5,
                           linestyle="--", alpha=0.4)

    diffusion.model = orig_model

    plt.suptitle(f"Conditional samples — Epoch {epoch}", y=1.01)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/cond_samples_epoch{epoch:04d}.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--conditional":
        train_conditional()
    else:
        train()
