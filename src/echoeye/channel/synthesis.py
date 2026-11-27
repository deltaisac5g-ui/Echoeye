"""S4 M5 — echo synthesis onto the S3 waveform → ``data/processed/iq.h5``.

The stage that was WAITING on S3: the delivered waveform (tx_samples.npy /
srs_grid.npy / nr_config.yaml) now meets the answer key (echo_gt_*.parquet)
and the link budget (M3) to produce the raw receiver IQ record — data
contract #3, handed to S5 (impairments) and S6–S8 (DSP).

Synthesis per echo_gt row (L0 clean channel, exactly the M3 model):
    echo = α(t) · Delay_frac(s_beacon, τ(t)) + n(t)
    α(t) = √σ/(Rt·Rr) · e^(−j2π·fc·τ)          (M3 link budget, untouched)
    Delay_frac — FREQUENCY-DOMAIN fractional delay (per-subcarrier phase
    ramp e^(−j2π·f_k·τ)); integer roll is FORBIDDEN (handover rule).
    Doppler is INTRINSIC: d/dt of the carrier phase −2πfc·τ(t) equals
    +2π·fD(t), so S7 measuring the phase slope recovers the key fd_hz.

Record mapping (documented): one echo record per S2 row (dt = 1 ms) for the
requested scenario; each record is the beacon-symbol echo (4096 complex
samples — symbols 0–12 carry zeros in the delivered waveform, their echo is
noise-only). Echoes of multiple targets are SUMMED (what the receiver sees).

Provenance (handover requirement): sensor_id / capture_id / sha256 of the
S3 inputs + scene / health_flags / seed — written as HDF5 root attrs with
track_times=False so the same seed reproduces a bit-identical file.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[3]
if __name__ == "__main__":
    # Direct execution: bootstrap the src layout BEFORE the package imports below
    # (same intent as echo_gt.py's __main__ block).
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import h5py
import numpy as np
import pandas as pd

from echoeye.channel.geometry import C_MPS
from echoeye.channel.link import make_noise

# Data contract: iq.h5 layout.
IQ_ECHO_DATASET = "echo"          # (n_rows, n_fft) complex64 — beacon-symbol echo
IQ_META_DATASETS = (
    "t_sec", "target_ids",        # answer-key snapshot per record
    "tau_s", "fd_hz", "dl_m",
    "alpha_mag", "alpha_phase_rad",
)
IQ_DTYPE = np.complex64
SENSOR_ID = "EchoEye-PBR-001"     # passive bistatic receiver unit 1

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "data" / "processed"


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_s3_waveform(nr_config_path: str | Path | None = None):
    """Load the S3 artifacts (grid + tx + config) — the sanctioned inputs."""
    cfg_dir = _REPO_ROOT / "configs"
    data_dir = _REPO_ROOT / "data" / "processed"
    cfg_path = Path(nr_config_path) if nr_config_path is not None else cfg_dir / "nr_config.yaml"
    import yaml

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    grid = np.load(data_dir / "srs_grid.npy")
    tx_path = data_dir / "tx_samples.npy"
    tx = np.load(tx_path)
    return cfg, grid, tx, tx_path


def echo_grid(
    beacon_grid: np.ndarray,
    tau_s: float,
    alpha_mag: float,
    alpha_phase_rad: float,
    scs_khz: float,
) -> np.ndarray:
    """Frequency-domain echo contribution (before the IFFT).

    Keeping the grid separate lets the rotor model sum the body and every
    blade scatterer in the frequency domain and pay for ONE IFFT per row.
    """
    n_fft = beacon_grid.shape[0]
    delta_f = float(scs_khz) * 1e3
    f_k = (np.arange(n_fft) - n_fft / 2.0) * delta_f
    delayed_grid = beacon_grid * np.exp(-1j * 2.0 * np.pi * f_k * float(tau_s))
    return delayed_grid * float(alpha_mag) * np.exp(1j * float(alpha_phase_rad))


def synth_echo_row(
    beacon_grid: np.ndarray,
    tau_s: float,
    alpha_mag: float,
    alpha_phase_rad: float,
    scs_khz: float,
) -> np.ndarray:
    """One row's deterministic echo (no noise): α · freq-domain fractional delay.

    ``beacon_grid`` is the centered beacon symbol (n_fft,). The delay phase
    ramp uses each subcarrier's physical frequency f_k = (k − N/2)·Δf; a
    delay of τ shifts time by τ, i.e. multiplies the spectrum by e^(−j2πfτ).
    """
    grid = echo_grid(beacon_grid, tau_s, alpha_mag, alpha_phase_rad, scs_khz)
    return np.fft.ifft(np.fft.ifftshift(grid)) * np.sqrt(beacon_grid.shape[0])


def synth_echo_multi_row(
    beacon_grid: np.ndarray,
    components: Sequence[tuple[float, float, float]],
    scs_khz: float,
) -> np.ndarray:
    """Sum several scatterers in the frequency domain, then one IFFT.

    ``components`` = (tau_s, alpha_mag, alpha_phase_rad) per scatterer. The
    body echo is simply the first component; rotor blades follow.
    """
    if not components:
        raise ValueError("at least one echo component is required")
    grid = None
    for tau_s, alpha_mag, alpha_phase_rad in components:
        part = echo_grid(beacon_grid, tau_s, alpha_mag, alpha_phase_rad, scs_khz)
        grid = part if grid is None else grid + part
    return np.fft.ifft(np.fft.ifftshift(grid)) * np.sqrt(beacon_grid.shape[0])


def write_iq_h5(
    mode: str = "const_v",
    n_rows: int | None = None,
    output_dir: str | Path | None = None,
    scene: dict | None = None,
    nr_config_path: str | Path | None = None,
    key_df: pd.DataFrame | None = None,
    rotor: bool = False,
    output_name: str | None = None,
    scene_path: str | Path | None = None,
    trajectory_df: pd.DataFrame | None = None,
) -> dict:
    """Synthesize the channel onto the S3 waveform and write ``iq.h5``.

    ``mode="const_v"`` (the official S-0001 scenario) writes the contract
    file ``data/processed/iq.h5``; auxiliary modes write ``iq_{mode}.h5``.
    ``n_rows`` limits the record count (CPI subset for tests/E03); ``None``
    = every S2 row of the scenario. ``key_df`` injects an echo_gt subset
    directly (tests); provenance still references the mode's answer-key
    file. Returns a summary dict.

    Phase 2 rotor: ``rotor=True`` adds the physical blade scatterers from
    ``echoeye.microdoppler.rotor`` and writes a SEPARATE record
    (``iq_rotor.h5`` by default); the default ``rotor=False`` path is
    byte-identical to Phase 1. The scene's ``rotor.enabled`` must be true.
    """
    if scene is None:
        from echoeye.config import load_scene

        scene = load_scene(scene_path)
    scene_file = Path(scene_path) if scene_path is not None else _REPO_ROOT / "configs" / "scene.yaml"
    if not scene_file.is_file():
        raise FileNotFoundError(f"scene file not found: {scene_file}")

    cfg, grid, _tx, tx_path = load_s3_waveform(nr_config_path)
    fs_hz = float(cfg["fs_hz"])
    scs_khz = float(cfg["scs_khz"])
    beacon_symbol = int(cfg["srs"]["symbol_index"])
    beacon_grid = grid[beacon_symbol].astype(np.complex128)
    n_fft = beacon_grid.shape[0]

    gt_path = _REPO_ROOT / "data" / "processed" / f"echo_gt_{mode}.parquet"
    key = key_df if key_df is not None else pd.read_parquet(gt_path)
    if n_rows is not None:
        key = key.iloc[:n_rows]
    key = key.reset_index(drop=True)
    n_rows = len(key)

    # ---- Phase 2 rotor setup (OFF by default; no extra work when False) ----
    rotor_cfg = None
    traj = None
    rotor_tx = rotor_rx = rotor_rcs = rotor_fc = None
    if rotor:
        from echoeye.microdoppler.rotor import config_from_scene, scatterer_row

        rotor_cfg = config_from_scene(scene)
        if not rotor_cfg.enabled:
            raise ValueError("rotor=True requires scene.targets[0].rotor.enabled: true")
        if trajectory_df is not None:
            traj = trajectory_df.reset_index(drop=True)
        else:
            traj_path = _REPO_ROOT / "data" / "processed" / f"trajectory_{mode}.parquet"
            if not traj_path.is_file():
                raise FileNotFoundError(f"trajectory file not found: {traj_path}")
            traj = pd.read_parquet(traj_path)
        traj = traj.iloc[:n_rows].reset_index(drop=True)
        if len(traj) != n_rows:
            raise ValueError(f"trajectory has {len(traj)} rows for {n_rows} echo_gt rows")
        if not np.allclose(
            traj["t_sec"].to_numpy(dtype=float),
            key["t_sec"].to_numpy(dtype=float),
            atol=1e-9,
        ):
            raise ValueError("trajectory rows are not time-aligned with echo_gt")
        if not np.array_equal(
            traj["target_id"].astype(str).to_numpy(),
            key["target_id"].astype(str).to_numpy(),
        ):
            raise ValueError("trajectory target_ids are not aligned with echo_gt")
        if key["target_id"].nunique() != 1:
            raise NotImplementedError(
                "rotor model supports the official single-target scenario only"
            )
        rotor_tx = np.asarray(scene["geometry"]["tx_xyz_m"], dtype=float)
        rotor_rx = np.asarray(scene["geometry"]["rx_xyz_m"], dtype=float)
        rotor_rcs = float(scene["targets"][0]["rcs_sqm"])
        rotor_fc = float(scene["nr"]["fc_hz"])

    # Per-target synthesis: group rows by target, synthesize, then SUM per
    # time-step (the receiver sees the superposition).
    time_vals = key["t_sec"].to_numpy()
    unique_times, time_index = np.unique(time_vals, return_inverse=True)
    n_time = unique_times.size

    echo_sum = np.zeros((n_time, n_fft), dtype=np.complex128)
    per_target_meta: dict[str, dict] = {}
    base_seed = int(scene["seed"])

    for target_id, grp in key.groupby("target_id", sort=True):
        rows = grp.index.to_numpy()
        # per-row noise seed: base_seed + stable hash of (target_id, t) →
        # deterministic and independent of row ordering
        tgt_seed_offset = int(hashlib.sha256(target_id.encode()).hexdigest()[:8], 16) % (2**30)
        for r in rows:
            ti = time_index[r]
            row = key.loc[r]
            if rotor_cfg is None:
                echo = synth_echo_row(
                    beacon_grid,
                    float(row["tau_s"]),
                    float(row["alpha_mag"]),
                    float(row["alpha_phase_rad"]),
                    scs_khz,
                )
                sig_power = float(np.mean(np.abs(echo) ** 2))
            else:
                traj_row = traj.iloc[int(r)]
                taus, alphas, phases = scatterer_row(
                    traj_row[["x_m", "y_m", "z_m"]].to_numpy(dtype=float),
                    float(row["t_sec"]),
                    rotor_tx,
                    rotor_rx,
                    rotor_cfg,
                    rcs_sqm=rotor_rcs,
                    fc_hz=rotor_fc,
                )
                # One IFFT for the full signal; the noise variance is derived
                # from the BODY grid only, so the rotor/no-rotor ablation uses
                # exactly the same noise realisation and level.
                center_grid = echo_grid(
                    beacon_grid,
                    float(row["tau_s"]),
                    float(row["alpha_mag"]),
                    float(row["alpha_phase_rad"]),
                    scs_khz,
                )
                grid = center_grid
                for i in range(len(taus)):
                    grid = grid + echo_grid(
                        beacon_grid,
                        float(taus[i]),
                        float(alphas[i]),
                        float(phases[i]),
                        scs_khz,
                    )
                echo = np.fft.ifft(np.fft.ifftshift(grid)) * np.sqrt(n_fft)
                sig_power = float(np.mean(np.abs(center_grid) ** 2))

            if sig_power > 0:
                noise = make_noise(
                    n_fft, sig_power, float(scene["channel"]["snr_db"]),
                    seed=base_seed + tgt_seed_offset + int(round(float(row["t_sec"]) * 1000)),
                )
                echo = echo + noise
            echo_sum[ti] += echo
        per_target_meta[str(target_id)] = {
            "rows": int(len(rows)),
            "t_min": float(grp["t_sec"].min()),
            "t_max": float(grp["t_sec"].max()),
            "rotor_scatterers": int(rotor_cfg.n_scatterers) if rotor_cfg is not None else 0,
        }

    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if output_name is not None:
        fname = output_name
    elif rotor:
        fname = "iq_rotor.h5" if mode == "const_v" else f"iq_{mode}_rotor.h5"
    else:
        fname = "iq.h5" if mode == "const_v" else f"iq_{mode}.h5"
    out_path = out_dir / fname

    traj_path = _REPO_ROOT / "data" / "processed" / f"trajectory_{mode}.parquet"
    impairments = str(scene["channel"]["impairments_level"])

    # index-aligned meta (time-grid snapshot of the answer key, first target
    # per time-step for ids — multi-target detail lives in echo_gt itself)
    key_by_time = key.groupby("t_sec", sort=True).first().reset_index()
    meta = key_by_time.iloc[:n_time]

    with h5py.File(out_path, "w") as h5:
        h5.create_dataset(
            IQ_ECHO_DATASET, data=echo_sum.astype(IQ_DTYPE),
            chunks=(1, n_fft), track_times=False,
        )
        h5.create_dataset("t_sec", data=meta["t_sec"].to_numpy(), track_times=False)
        h5.create_dataset("target_ids", data=meta["target_id"].astype("S10").to_numpy(), track_times=False)
        for col in ("tau_s", "fd_hz", "dl_m", "alpha_mag", "alpha_phase_rad"):
            h5.create_dataset(col, data=meta[col].to_numpy(), track_times=False)

        h5.attrs["stage"] = "S4-M5"
        h5.attrs["scenario_id"] = scene["scenario_id"]
        h5.attrs["mode"] = mode
        h5.attrs["sensor_id"] = SENSOR_ID
        h5.attrs["capture_id"] = hashlib.sha256(
            (scene["scenario_id"] + "|" + mode + "|" + str(scene["seed"])).encode()
        ).hexdigest()[:16]
        h5.attrs["impairments_level"] = impairments
        h5.attrs["seed"] = int(scene["seed"])
        h5.attrs["fs_hz"] = fs_hz
        h5.attrs["n_fft"] = n_fft
        h5.attrs["beacon_symbol"] = beacon_symbol
        h5.attrs["dt_sec"] = float(unique_times[1] - unique_times[0]) if n_time > 1 else 0.0
        h5.attrs["n_time"] = n_time
        h5.attrs["targets"] = json.dumps(list(per_target_meta.keys()))
        h5.attrs["per_target_rows"] = json.dumps(per_target_meta)
        h5.attrs["sha256_tx_samples"] = _sha256(tx_path)
        h5.attrs["sha256_srs_grid"] = _sha256(_REPO_ROOT / "data" / "processed" / "srs_grid.npy")
        h5.attrs["sha256_scene"] = _sha256(scene_file)
        h5.attrs["sha256_trajectory"] = _sha256(traj_path)
        h5.attrs["sha256_echo_gt"] = _sha256(gt_path)
        h5.attrs["rotor_enabled"] = bool(rotor_cfg is not None)
        if rotor_cfg is not None:
            h5.attrs["rotor_blades"] = int(rotor_cfg.blades)
            h5.attrs["rotor_rpm"] = float(rotor_cfg.rpm)
            h5.attrs["rotor_radius_m"] = float(rotor_cfg.radius_m)
            h5.attrs["rotor_pitch_deg"] = float(rotor_cfg.pitch_deg)
            h5.attrs["n_rotor_scatterers"] = int(rotor_cfg.n_scatterers)
        flags = [
            "nominal" if impairments == "L0" else f"impairments-{impairments}",
            "synthetic-data",
            "single-static-rcs",
        ]
        if rotor_cfg is not None:
            flags.extend([
                "rotor-enabled",
                f"rotor-blades{rotor_cfg.blades}",
                f"rotor-rpm{rotor_cfg.rpm:g}",
                f"rotor-radius{rotor_cfg.radius_m:g}m",
                f"rotor-pitch{rotor_cfg.pitch_deg:g}deg",
            ])
        h5.attrs["health_flags"] = json.dumps(flags)
        h5.attrs["coordinate_frame"] = scene["geometry"]["frame"]
        echo_model = "alpha=√σ/(Rt·Rr)·e^(−j2πfc·τ); freq-domain fractional delay; doppler intrinsic"
        if rotor_cfg is not None:
            echo_model += "; rotor=physical blade scatterers with exact bistatic delay per blade"
        h5.attrs["echo_model"] = echo_model
        h5.attrs["tool_version"] = "echoeye-s4-m5-1.1" if rotor_cfg is not None else "echoeye-s4-m5-1.0"

    return {
        "path": out_path,
        "mode": mode,
        "n_time": n_time,
        "n_fft": n_fft,
        "targets": list(per_target_meta.keys()),
        "rotor": bool(rotor_cfg is not None),
        "n_rotor_scatterers": int(rotor_cfg.n_scatterers) if rotor_cfg is not None else 0,
        "sha256_iq": _sha256(out_path),
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
    }


if __name__ == "__main__":  # standalone: python src/echoeye/channel/synthesis.py [mode] [n_rows] [--rotor]
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Arabic output on cp1252 consoles

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    mode = args[0] if args else "const_v"
    n_rows = int(args[1]) if len(args) > 1 else None
    rotor = "--rotor" in flags
    scene = None
    if rotor:
        from echoeye.config import load_scene

        scene = load_scene()
        # CLI override: the base scene keeps enabled:false; the explicit flag
        # turns the rotor on for this run and the attrs record the parameters.
        scene["targets"][0]["rotor"]["enabled"] = True

    summary = write_iq_h5(mode=mode, n_rows=n_rows, rotor=rotor, scene=scene)
    print("=" * 60)
    print("EchoEye | S4-M5 iq synthesis ->", summary["path"].name)
    print("=" * 60)
    print(f"mode        : {summary['mode']}")
    print(f"n_time      : {summary['n_time']}")
    print(f"targets     : {summary['targets']}")
    print(f"rotor       : {summary['rotor']} ({summary['n_rotor_scatterers']} scatterers)")
    print(f"size        : {summary['size_mb']} MB")
    print(f"sha256(iq)  : {summary['sha256_iq'][:16]}")
