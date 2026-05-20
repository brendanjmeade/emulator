"""
Generate a 200-year synthetic GNSS time series.

Strategy: tile the 200 years into 19.8-year chunks (the training span). Each
chunk runs the ODE in absolute fractional time `[0, 1]` — same as training —
and carries its final latent state over as the next chunk's initial state.
Earthquakes from a synthetic Gutenberg-Richter catalog are injected as jumps
within each chunk at their relative time.

Run:
    python -m emulator.long_run_200yr --years 200 --seed 42
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchdiffeq import odeint

from emulator.vae_data import GNSSSnapshotDataset
from emulator.vae_model import SpatialVAE
from emulator.neural_ode import LatentODEModel
from emulator.longrun import generate_catalog, DEFAULT_ZONES
from emulator.labels import offset_threshold_km, haversine_km


T_TRAIN_DAYS = 7233  # length of the training observation window

# Subduction-zone-only seismicity for 200-yr generation. Reduces Tohoku-
# offshore dominance, boosts Nankai and Hokkaido (both overdue on megathrust
# recurrence vs the 19.8-yr training span), and eliminates the Japan-Sea/
# inland zone where the trained jump function had only 9 events to learn from
# and produces wrong-direction (westward) coseismic motion at coastal stations.
#
# `trench_azimuth_deg` is the trench-perpendicular direction (clockwise from
# north) that subduction-thrust coseismic motion points along. All zones use
# azimuths in [90°, 150°] so the east component is always positive — real
# Japan coseismic GPS is always trench-ward (eastward or south-eastward),
# never westward, regardless of station position relative to epicenter.
SUBDUCTION_ZONES = [
    {"name": "Hyuga-nada",      "lon_range": (131.0, 133.0),
     "lat_range": (31.0, 33.0), "rate": 0.5, "trench_azimuth_deg": 145.0},
    {"name": "Tokai-Sagami",    "lon_range": (138.0, 141.0),
     "lat_range": (34.0, 36.0), "rate": 0.5, "trench_azimuth_deg": 110.0},
    {"name": "Tohoku offshore", "lon_range": (140.0, 145.0),
     "lat_range": (36.0, 42.0), "rate": 0.7, "trench_azimuth_deg":  90.0},
    {"name": "Hokkaido-Kuril",  "lon_range": (142.0, 148.0),
     "lat_range": (41.0, 46.0), "rate": 1.2, "trench_azimuth_deg": 100.0},
    {"name": "Nankai Trough",   "lon_range": (132.0, 138.0),
     "lat_range": (32.0, 34.5), "rate": 1.2, "trench_azimuth_deg": 130.0},
    {"name": "Kyushu-Ryukyu",   "lon_range": (128.0, 133.0),
     "lat_range": (28.0, 34.0), "rate": 0.7, "trench_azimuth_deg": 150.0},
]


def zone_azimuth_for(lon, lat, zones=SUBDUCTION_ZONES, fallback_deg=90.0):
    """Return the trench azimuth (deg cw from N) for the zone containing
    (lon, lat). First-match wins; SUBDUCTION_ZONES is ordered with the
    smallest/most-specific zones first to handle overlapping bounding boxes.
    Falls back to 90° (pure east) for events outside any defined zone."""
    for z in zones:
        lo_min, lo_max = z["lon_range"]
        la_min, la_max = z["lat_range"]
        if lo_min <= lon < lo_max and la_min <= lat < la_max:
            return z["trench_azimuth_deg"]
    return fallback_deg


def compute_coseismic_step(epi_lon, epi_lat, mag, station_lons, station_lats,
                            peak_mm_M9=5500.0, mag_exponent=0.7,
                            trench_azimuth_deg=None):
    """Physics-based per-station coseismic displacement, in mm.

    Models offshore subduction-thrust geometry: stations on the overriding
    plate snap *toward the trench* (not toward the epicenter). Real Japan
    coseismic GPS motion is trench-ward at every station regardless of where
    the epicenter falls relative to the station — Tohoku 2011 produced
    eastward motion at every station, even ones west of the epicenter,
    because the trench is east. The toward-epicenter geometry I had earlier
    produced unphysical westward motion at stations east of Nankai/Hyuga
    epicenters, which the user spotted in the velocity animation.

    `trench_azimuth_deg`: direction of motion (clockwise from north).
        90° = pure east (Tohoku, Kuril); 130° = SE (Nankai); 150° = SSE
        (Kyushu-Ryukyu). All zones use [90°, 150°] so east-component is
        always positive. If None, falls back to 90° (pure east).

    Decay: `decay_km(mag) = 200 * 10^(0.4 * (mag - 9))`. M9 = 200 km
    (~Tohoku 1100 km → 22 mm, matches real far-field), M8 ≈ 80 km,
    M7 ≈ 32 km, M6.5 ≈ 20 km — small events don't reach far.

    Magnitude scaling: `peak = peak_mm_M9 * 10^(mag_exponent * (mag - 9))`.
    Calibrated so M9 at ~95 km matches Tohoku's ~5000 mm coseismic step.
    M8 → 1100, M7 → 220, M6.5 → 100 mm peak.

    Returns (east_mm, north_mm, height_mm), each (n_stations,) float32.
    """
    dists = haversine_km(epi_lon, epi_lat, station_lons, station_lats)
    decay_km = 200.0 * 10 ** (0.4 * (mag - 9.0))
    amplitude_norm = np.exp(-dists / decay_km)

    az_deg = 90.0 if trench_azimuth_deg is None else trench_azimuth_deg
    az_rad = np.radians(az_deg)
    east_dir = np.full_like(station_lons, np.sin(az_rad), dtype=np.float64)
    north_dir = np.full_like(station_lons, np.cos(az_rad), dtype=np.float64)

    peak_mm = peak_mm_M9 * 10 ** (mag_exponent * (mag - 9.0))

    east = peak_mm * amplitude_norm * east_dir
    north = peak_mm * amplitude_norm * north_dir
    height = -0.3 * peak_mm * amplitude_norm
    return (east.astype(np.float32),
            north.astype(np.float32),
            height.astype(np.float32))


def filter_catalog_by_station_impact(cat_days, cat_lons, cat_lats, cat_mags,
                                      stn_lons, stn_lats, min_affected=5):
    """Mirror WindowLabeler's station-impact filter onto a synthetic catalog.

    An event is kept iff at least `min_affected` GNSS stations lie within the
    magnitude-dependent offset radius `offset_threshold_km(mag)`. This drops
    sub-threshold events the trained jump function never saw, which otherwise
    show up as spurious step-jumps in the synth.
    """
    keep = np.zeros(len(cat_mags), dtype=bool)
    for i in range(len(cat_mags)):
        radius = offset_threshold_km(cat_mags[i])
        dists = haversine_km(cat_lons[i], cat_lats[i], stn_lons, stn_lats)
        if int(np.sum(dists < radius)) >= min_affected:
            keep[i] = True
    return keep


def load_models(vae_path, ode_path, device):
    vae_ckpt = torch.load(vae_path, map_location=device, weights_only=False)
    cfg_v = vae_ckpt["config"]
    vae = SpatialVAE(n_stations=cfg_v["n_stations"],
                     latent_dim=cfg_v["latent_dim"]).to(device)
    vae.load_state_dict(vae_ckpt["ema_model"])
    vae.eval()

    ode_ckpt = torch.load(ode_path, map_location=device, weights_only=False)
    cfg_o = ode_ckpt["config"]
    ode = LatentODEModel(latent_dim=cfg_o["latent_dim"],
                         hidden_dim=cfg_o.get("ode_hidden", 128),
                         jump_hidden_dim=cfg_o.get("jump_hidden", 64)).to(device)
    ode.load_state_dict(ode_ckpt["ema_model"])
    ode.eval()
    return vae, ode, cfg_v, cfg_o


def integrate_chunk(ode, z0, n_days, eq_in_chunk, device, apply_jumps=True):
    """Integrate one training-span chunk with ODE drift + earthquake jumps.

    Time runs in [0, n_days/T_TRAIN_DAYS] within the chunk, matching training.
    eq_in_chunk: list of (day_within_chunk, lon, lat, mag) tuples.
    apply_jumps: if False, skip the trained latent jump at each event (used
        when --physics-jumps applies physics-based steps post-decoding).
    Returns (n_days, latent_dim) numpy array.
    """
    t_max = n_days / T_TRAIN_DAYS
    t_axis = torch.linspace(0.0, t_max, n_days, device=device)

    # boundaries: 0, eq days (sorted), n_days
    eq_sorted = sorted([(int(d), lo, la, m) for d, lo, la, m in eq_in_chunk
                        if 0 < int(d) < n_days])
    boundaries = [0] + [d for d, *_ in eq_sorted] + [n_days]
    boundaries = sorted(set(boundaries))

    out = torch.zeros(n_days, z0.shape[-1], device=device)
    z_curr = z0.reshape(1, -1)
    eq_iter = iter(eq_sorted)
    pending = next(eq_iter, None)

    with torch.no_grad():
        for i in range(len(boundaries) - 1):
            a = boundaries[i]
            b = boundaries[i + 1]
            t_seg = t_axis[a:b]
            if len(t_seg) < 2:
                # too short — extend by one step
                t_seg = torch.stack([t_axis[a], t_axis[a] + 1.0 / T_TRAIN_DAYS])
                z_seg = odeint(ode.ode_func, z_curr, t_seg, method="rk4")
                out[a:b] = z_seg[0]
            else:
                z_seg = odeint(ode.ode_func, z_curr, t_seg, method="rk4")
                out[a:b] = z_seg.squeeze(1)
                z_curr = z_seg[-1]

            # apply jump if this boundary is an earthquake (and not the chunk's end)
            if pending is not None and pending[0] == b and i < len(boundaries) - 2:
                _, lo, la, m = pending
                if apply_jumps:
                    c = torch.tensor([(lo - 125.0) / 25.0,
                                      (la - 24.0) / 22.0,
                                      (m - 5.5) / 4.0],
                                     dtype=torch.float32, device=device).unsqueeze(0)
                    delta = ode.jump_func(z_curr, c)
                    z_curr = z_curr + delta
                pending = next(eq_iter, None)

    return out.cpu().numpy()


def decode_in_batches(vae, dataset, z_traj, device, batch_size=512):
    coords = torch.tensor(dataset.coords, device=device).unsqueeze(0)
    out = []
    with torch.no_grad():
        for i in range(0, len(z_traj), batch_size):
            zb = torch.tensor(z_traj[i:i + batch_size], dtype=torch.float32, device=device)
            xb = vae.decode(zb, coords.expand(zb.shape[0], -1, -1))
            out.append(xb.cpu().numpy())
    x_std = np.concatenate(out, axis=0)              # (T, 600, 3)
    x_mm = dataset.inverse_transform(x_std)           # (T, 600, 3)
    return x_mm.transpose(1, 2, 0)                    # (600, 3, T)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vae", default="emulator/vae_checkpoints/vae_final.pt")
    p.add_argument("--ode", default="emulator/ode_checkpoints/ode_best.pt")
    p.add_argument("--years", type=float, default=200.0)
    p.add_argument("--mmin", type=float, default=6.5,
                   help="Minimum magnitude for synthetic catalog. Default raised "
                        "from 6.0 to 6.5 to match the median of the training "
                        "filter; M6.0-6.5 events were over-represented in the "
                        "synth catalog vs the trained jump function.")
    p.add_argument("--mmax", type=float, default=9.1,
                   help="Maximum magnitude for synthetic catalog. Default 9.1 "
                        "matches Tohoku 2011, the largest event in the training "
                        "set; events larger than the largest training event are "
                        "out-of-distribution for the trained jump function.")
    p.add_argument("--b", type=float, default=1.4,
                   help="Gutenberg-Richter b-value. Default 1.4 (was 1.0) "
                        "suppresses the M8+ tail to match real Japan-wide M8+ "
                        "rate of ~0.025/yr; with total rate 4.8/yr at M>=6.5, "
                        "b=1.4 gives ~0.04/yr M8+ (8 events / 200 yr) and ~5e-4/yr "
                        "M9+ (matches real Tohoku-class recurrence ~1100 yr).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--zones", choices=["subduction", "default"],
                   default="subduction",
                   help="Which seismogenic-zone set to use. 'subduction' "
                        "(default) drops the Japan-Sea/inland zone (where the "
                        "trained jump function produces wrong-direction motion) "
                        "and rebalances rates toward Nankai and Hokkaido; "
                        "'default' uses the historical-rate zones from longrun.py.")
    p.add_argument("--chunk-days", type=int, default=1500,
                   help="Length of each ODE integration chunk in days. Default "
                        "1500 (~4 yr) keeps the integrator within ~6x the "
                        "training horizon; the previous 7233-day chunks ran "
                        "~28x beyond training and produced multi-year drift.")
    p.add_argument("--min-affected", type=int, default=5,
                   help="Station-impact filter threshold for synthetic events "
                        "(matches WindowLabeler.min_affected_stations).")
    p.add_argument("--no-filter-catalog", action="store_true",
                   help="Skip the station-impact filter on the synthetic catalog.")
    p.add_argument("--use-trained-jumps", action="store_true",
                   help="Use the trained latent jump function instead of the "
                        "physics-based directional step. The trained jump "
                        "function produces wrong-direction (westward) motion "
                        "on some events because it was conditioned on only "
                        "(lon, lat, mag) over 69 training events; the default "
                        "physics step models stations moving toward the "
                        "epicenter with magnitude-scaled exponential decay.")
    p.add_argument("--peak-mm-M9", type=float, default=8500.0,
                   help="Calibration: peak coseismic step (mm) for a M9 event "
                        "at zero distance. Default 8500 anchors Tohoku 020918 "
                        "(~95 km from epicenter, real ~5300 mm step): "
                        "8500 * exp(-95/200) = 5290 mm. Calibrated against "
                        "M>=7 events in the WindowLabeler-filtered catalog.")
    p.add_argument("--mag-exponent", type=float, default=0.7,
                   help="Exponent for peak amplitude vs magnitude scaling: "
                        "peak = peak_mm_M9 * 10^(exponent * (mag - 9)). "
                        "Calibrated value (M>=7 per-event peak fit) ≈ 0.69.")
    p.add_argument("--postseismic-alpha", type=float, default=0.5,
                   help="Asymptotic postseismic fraction. After each event, "
                        "displacement grows from coseismic step `s` to "
                        "`s * (1 + α)` over time. Real Tohoku postseismic adds "
                        "~2-3 m over a decade vs the 5.3 m coseismic step, "
                        "so α ≈ 0.4-0.6. Set 0 to disable postseismic.")
    p.add_argument("--postseismic-tau", type=float, default=365.0,
                   help="Postseismic time constant in days. Displacement "
                        "follows u(t) = step*(1 + α*(1 - exp(-Δt/τ))). "
                        "Real Tohoku postseismic decays over ~years; τ=365 "
                        "(1 yr) gives ~63%% of asymptote at 1 yr, 86%% at 2 yr.")
    p.add_argument("--out", default="emulator/long_run")
    p.add_argument("--save-arrays", action="store_true",
                   help="Also save the (600,3,T) synthetic arrays to .npz")
    p.add_argument("--rescale-amplitude", action="store_true",
                   help="Per-chunk per-dim rescale of synth latent to match real std "
                        "(corrects under-amplitude from ODE drift)")
    p.add_argument("--add-baseline", action="store_true",
                   help="Add a per-station linear plate-motion velocity layer "
                        "(t × v_baseline) to the decoded synth output. "
                        "Restores the systematic ~+30 mm/yr E drift that the "
                        "per-station time-mean standardisation removes.")
    p.add_argument("--baseline-path", default="emulator/baseline_velocity.npz")
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading models...")
    vae, ode, cfg_v, cfg_o = load_models(args.vae, args.ode, device)
    print(f"  VAE latent_dim={cfg_v['latent_dim']}  ODE hidden={cfg_o.get('ode_hidden', 128)}")

    print("Loading dataset...")
    dataset = GNSSSnapshotDataset()

    print(f"Generating {args.years}-year earthquake catalog...")
    zones = SUBDUCTION_ZONES if args.zones == "subduction" else DEFAULT_ZONES
    catalog = generate_catalog(args.years, args.mmin, args.mmax, args.b, zones)

    cat_days = catalog.times_days
    cat_lons = catalog.lons
    cat_lats = catalog.lats
    cat_mags = catalog.magnitudes

    if not args.no_filter_catalog:
        keep = filter_catalog_by_station_impact(
            cat_days, cat_lons, cat_lats, cat_mags,
            dataset.lons, dataset.lats, min_affected=args.min_affected,
        )
        n_in = len(cat_mags)
        n_keep = int(keep.sum())
        print(f"  Station-impact filter: kept {n_keep}/{n_in} events "
              f"(min_affected={args.min_affected}).")
        for thr in (6.0, 6.5, 7.0, 7.5, 8.0):
            kept_at = int(((cat_mags[keep] >= thr)).sum())
            tot_at = int((cat_mags >= thr).sum())
            print(f"    M>={thr}: kept {kept_at}/{tot_at}")
        cat_days = cat_days[keep]
        cat_lons = cat_lons[keep]
        cat_lats = cat_lats[keep]
        cat_mags = cat_mags[keep]

    total_days = int(args.years * 365.25)
    chunk_days = int(args.chunk_days)
    n_chunks = int(np.ceil(total_days / chunk_days))
    print(f"Total days: {total_days}, chunk size: {chunk_days}, n_chunks: {n_chunks}")

    # ── Integrate latent over chunks ──
    # Each chunk starts from a sample of the empirical encoded distribution
    # (a random real day). This keeps the ODE in-distribution chunk by chunk;
    # carrying state across chunks failed because earthquake jumps push the
    # latent OOD over a 19.8-yr horizon.
    latent_dim = cfg_v["latent_dim"]
    z_real_emp = np.load(Path(args.vae).parent / "z_encoded.npy")  # (T, d)
    rng = np.random.default_rng(args.seed)

    z_full = np.zeros((total_days, latent_dim), dtype=np.float32)
    cursor = 0
    t0 = time.time()

    for c in range(n_chunks):
        chunk_start = c * chunk_days
        chunk_end = min(chunk_start + chunk_days, total_days)
        n_in_chunk = chunk_end - chunk_start

        # Earthquakes whose day falls within this chunk
        in_chunk = (cat_days >= chunk_start) & (cat_days < chunk_end)
        eq_local = list(zip(
            (cat_days[in_chunk] - chunk_start).astype(int).tolist(),
            cat_lons[in_chunk].tolist(),
            cat_lats[in_chunk].tolist(),
            cat_mags[in_chunk].tolist(),
        ))

        # Fresh in-distribution start for each chunk
        seed_day = int(rng.integers(0, len(z_real_emp)))
        z0 = torch.tensor(z_real_emp[seed_day], dtype=torch.float32, device=device)

        z_chunk = integrate_chunk(ode, z0, n_in_chunk, eq_local, device,
                                   apply_jumps=args.use_trained_jumps)

        if args.rescale_amplitude:
            # For each active dim, rescale synth chunk variance to match
            # real per-dim variance over the trained 7233-day window. Inactive
            # dims (real std < 0.05) are left alone — they don't carry signal.
            real_std = z_real_emp.std(axis=0)
            real_mean = z_real_emp.mean(axis=0)
            chunk_mean = z_chunk.mean(axis=0)
            chunk_std = z_chunk.std(axis=0)
            for d in range(latent_dim):
                if real_std[d] < 0.05:
                    continue
                if chunk_std[d] < 1e-6:
                    continue
                z_chunk[:, d] = ((z_chunk[:, d] - chunk_mean[d])
                                 * (real_std[d] / chunk_std[d])
                                 + real_mean[d])

        z_full[chunk_start:chunk_end] = z_chunk

        elapsed = time.time() - t0
        print(f"  chunk {c+1}/{n_chunks}  days [{chunk_start}, {chunk_end})  "
              f"events={in_chunk.sum()}  elapsed={elapsed:.1f}s")

    print(f"\nDecoding {total_days} days x 600 stations x 3 components...")
    t1 = time.time()
    synth_mm = decode_in_batches(vae, dataset, z_full, device)
    print(f"  decoded in {time.time()-t1:.1f}s, shape={synth_mm.shape}")

    # Per-chunk z₀ re-initialization (sampling from real-encoded latent every
    # `chunk_days`) creates discontinuities in the decoded synth at each
    # boundary. The user spotted these as spurious negative-east velocity
    # spikes in the 1-yr-window animation. Shift each chunk so its first day
    # matches the previous chunk's last day — removes the step changes
    # without touching within-chunk dynamics. Coseismic + baseline are
    # applied below on top of the corrected smooth series.
    n_corrected = 0
    for c in range(1, n_chunks):
        boundary = c * chunk_days
        if boundary >= total_days:
            break
        delta = synth_mm[:, :, boundary - 1] - synth_mm[:, :, boundary]
        synth_mm[:, :, boundary:] += delta[:, :, None]
        n_corrected += 1
    if n_corrected > 0:
        print(f"  + chunk-boundary continuity correction applied to "
              f"{n_corrected} boundaries")

    if not args.use_trained_jumps:
        # Physics-based coseismic steps applied directly to decoded output.
        # Each event contributes u(t) = step * (1 + α * (1 - exp(-Δt/τ))) from
        # event_day onward — a coseismic step plus exponentially-decaying
        # postseismic transient. When α=0, this reduces to a permanent step.
        n_events_applied = 0
        alpha = args.postseismic_alpha
        tau = args.postseismic_tau
        for d, lo, la, m in zip(cat_days, cat_lons, cat_lats, cat_mags):
            day = int(d)
            if day >= total_days or day < 0:
                continue
            az = zone_azimuth_for(lo, la, zones=zones)
            step_e, step_n, step_h = compute_coseismic_step(
                lo, la, m, dataset.lons, dataset.lats,
                peak_mm_M9=args.peak_mm_M9, mag_exponent=args.mag_exponent,
                trench_azimuth_deg=az,
            )
            n_remain = total_days - day
            if alpha > 0:
                dt = np.arange(n_remain, dtype=np.float32)
                env = (1.0 + alpha * (1.0 - np.exp(-dt / tau))).astype(np.float32)
                synth_mm[:, 0, day:] += np.outer(step_e, env)
                synth_mm[:, 1, day:] += np.outer(step_n, env)
                synth_mm[:, 2, day:] += np.outer(step_h, env)
            else:
                synth_mm[:, 0, day:] += step_e[:, None]
                synth_mm[:, 1, day:] += step_n[:, None]
                synth_mm[:, 2, day:] += step_h[:, None]
            n_events_applied += 1
        print(f"  + physics coseismic + postseismic applied to {n_events_applied} "
              f"events  (peak_M9={args.peak_mm_M9:.0f}, mag_exp={args.mag_exponent}, "
              f"α={alpha:.2f}, τ={tau:.0f}d)")

    if args.add_baseline:
        bdata = np.load(args.baseline_path, allow_pickle=True)
        slope_per_day = bdata["slope_per_day"]              # (600, 3) mm/day
        t_days = np.arange(total_days, dtype=np.float32)
        # baseline contribution per station, per component, per day
        # synth_mm is (600, 3, T); broadcast (600, 3, 1) * (1, 1, T)
        baseline = slope_per_day[:, :, None] * t_days[None, None, :]
        synth_mm = synth_mm + baseline
        print(f"  + baseline velocity applied  "
              f"(median East baseline = {np.median(slope_per_day[:, 0]) * 365.25:+.1f} mm/yr)")

    # ── Save arrays + plots ──
    if args.save_arrays:
        npz_path = out_dir / f"synth_{int(args.years)}yr.npz"
        np.savez(
            npz_path,
            e=synth_mm[:, 0, :].astype(np.float32),
            n=synth_mm[:, 1, :].astype(np.float32),
            h=synth_mm[:, 2, :].astype(np.float32),
            lons=dataset.lons, lats=dataset.lats, names=dataset.names,
            catalog_days=cat_days, catalog_lons=cat_lons,
            catalog_lats=cat_lats, catalog_mags=cat_mags,
        )
        print(f"  arrays saved -> {npz_path}")

    # Pick a few stations to visualize
    lons, lats = dataset.lons, dataset.lats
    sample_idx = [
        int(np.argmin((lats - 38.5) ** 2 + (lons - 141.3) ** 2)),  # Tohoku coast
        int(np.argmin((lats - 35.0) ** 2 + (lons - 137.0) ** 2)),  # Central
        int(np.argmin((lats - 33.0) ** 2 + (lons - 132.0) ** 2)),  # Kyushu
        int(np.argmin((lats - 43.0) ** 2 + (lons - 144.0) ** 2)),  # Hokkaido
    ]
    years_axis = np.arange(total_days) / 365.25

    fig, axes = plt.subplots(len(sample_idx), 3, figsize=(20, 2.5 * len(sample_idx)),
                             sharex='col')
    comp_names = ["East (mm)", "North (mm)", "Height (mm)"]
    for r, si in enumerate(sample_idx):
        for c in range(3):
            ax = axes[r, c]
            ax.plot(years_axis, synth_mm[si, c, :], color="C3", linewidth=0.5)
            # mark earthquakes affecting this station within 200km
            from emulator.labels import haversine_km
            dists = haversine_km(lons[si], lats[si], cat_lons, cat_lats)
            near = dists < 200
            for d, m in zip(cat_days[near], cat_mags[near]):
                ax.axvline(d / 365.25, color="b",
                           linewidth=0.4 + 0.3 * (m - 6),
                           alpha=0.2 + 0.15 * (m - 6))
            if r == 0:
                ax.set_title(comp_names[c])
            if c == 0:
                ax.set_ylabel(f"sta {dataset.names[si]}\n({lats[si]:.1f}N, {lons[si]:.1f}E)")
            if r == len(sample_idx) - 1:
                ax.set_xlabel("year")
    fig.suptitle(f"{args.years}-yr synthetic GNSS — {len(cat_days)} M{args.mmin}+ events "
                 f"(blue lines = events near station)", y=1.0)
    plt.tight_layout()
    plt.savefig(out_dir / f"synth_{int(args.years)}yr_overview.png", dpi=140)
    plt.close()
    print(f"  overview saved -> {out_dir}/synth_{int(args.years)}yr_overview.png")

    # Zoom in on the largest event window
    if len(cat_days) > 0:
        big_idx = int(np.argmax(cat_mags))
        big_day = cat_days[big_idx]
        big_year = big_day / 365.25
        zoom_a = int(max(0, big_day - 365))
        zoom_b = int(min(total_days, big_day + 1825))  # 5 years post
        fig, axes = plt.subplots(len(sample_idx), 3, figsize=(20, 2.5 * len(sample_idx)),
                                 sharex='col')
        for r, si in enumerate(sample_idx):
            for c in range(3):
                ax = axes[r, c]
                ax.plot(years_axis[zoom_a:zoom_b], synth_mm[si, c, zoom_a:zoom_b],
                        color="C3", linewidth=0.7)
                ax.axvline(big_year, color="b", linewidth=0.7, linestyle="--")
                if r == 0:
                    ax.set_title(comp_names[c])
                if c == 0:
                    ax.set_ylabel(f"sta {dataset.names[si]}")
                if r == len(sample_idx) - 1:
                    ax.set_xlabel("year")
        fig.suptitle(
            f"Zoom: largest event (M{cat_mags[big_idx]:.1f} at "
            f"{cat_lats[big_idx]:.1f}N, {cat_lons[big_idx]:.1f}E, year {big_year:.1f})",
            y=1.0,
        )
        plt.tight_layout()
        plt.savefig(out_dir / f"synth_{int(args.years)}yr_biggest_event.png", dpi=140)
        plt.close()
        print(f"  biggest-event zoom -> {out_dir}/synth_{int(args.years)}yr_biggest_event.png")

    print(f"\nTotal: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
