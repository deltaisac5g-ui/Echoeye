"""S5 — output writers: the per-level IQ files and the metrics report.

Data contract #3 (iq.h5) is EXTENDED, not replaced: S5 writes one file per
realism level — ``iq_{level}.h5`` (e.g. iq_L1.h5) — keeping the S4 contract
datasets and attrs (S6/S8 read the SAME schema) plus the S5 additions:

- ``cfo_applied_hz`` / ``sfo_drift_samples`` per-row datasets (the applied
  impairment, so downstream stages can correct it),
- a ``metrics`` group with the level's measurements (SNR, SQNR, IRR, IF),
- SEC-1 provenance attrs: sensor_id / capture_id (lineage-derived from the
  parent S4 capture) / sha256 of EVERY input (parent file included —
  tamper-evident chain S3→S4→S5) / health_flags (plan §2.4, SEC-1).

``track_times=False`` everywhere + no wall-clock timestamps anywhere: the
same scene seed reproduces a bit-identical file (the reproducibility law;
the capture timestamp is the config's fixed ``sample_start_utc``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

IQ_DTYPE = np.complex64

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_SCENE_PATH = REPO_ROOT / "configs" / "scene.yaml"
DEFAULT_NR_CONFIG_PATH = REPO_ROOT / "configs" / "nr_config.yaml"
DEFAULT_REALISM_PATH = REPO_ROOT / "configs" / "realism.yaml"
TOOL_VERSION = "echoeye-s5-realism-1.0"

# Datasets carried over from the S4 contract + the S5 additions.
S4_DATASETS = ("t_sec", "target_ids", "tau_s", "fd_hz", "alpha_mag", "alpha_phase_rad")
S5_DATASETS = ("cfo_applied_hz", "sfo_drift_samples")

# Parent attrs the rotor-enabled S4 record carries; copied so E06 can prove
# the S5 levels came from a rotor-enabled capture.
ROTOR_ATTRS = (
    "rotor_enabled",
    "rotor_blades",
    "rotor_rpm",
    "rotor_radius_m",
    "rotor_pitch_deg",
    "n_rotor_scatterers",
)

HEALTH_FLAG_BASE = ("synthetic-data", "single-static-rcs")


def sha256_file(path: str | Path) -> str:
    """SHA-256 hex digest of a file (the SEC-1 signature primitive)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def health_flags_for_level(level: str, realism: dict, measurements: dict) -> list[str]:
    """SEC-1 health_flags: L0 base + one flag per applied realism effect."""
    flags = [f"impairments-{level}", *HEALTH_FLAG_BASE]
    flags.append(f"thermal-noise-nf{float(realism['thermal']['noise_figure_db']):g}dB")
    if level == "L1":
        return flags
    alpha = float(realism["iq_imbalance"]["alpha"])
    beta = float(realism["iq_imbalance"]["beta"])
    flags.append("iq-balanced" if float(beta) == 0.0 else f"iq-imbalance-irr{measurements.get('irr_db', float('nan')):.1f}dB")
    if float(realism["cfo"]["delta_f_hz"]) != 0.0:
        flags.append(f"cfo-{float(realism['cfo']['delta_f_hz']):g}Hz")
    if float(realism["sfo"]["eps_ppm"]) != 0.0:
        flags.append(f"sfo-{float(realism['sfo']['eps_ppm']):g}ppm")
    if level == "L2":
        return flags
    flags.append(f"clutter-scr{float(realism['clutter']['scr_db']):g}dB")
    flags.append(f"clutter-suppressed-notch{float(realism['suppression']['notch_hz']):g}Hz")
    return flags


def write_iq_level(
    level: str,
    echo: np.ndarray,
    meta: dict,
    scene: dict,
    realism: dict,
    nr_config: dict,
    measurements: dict,
    applied: dict,
    parent_capture_id: str,
    parent_iq_path: Path,
    mode: str,
    output_dir: str | Path | None = None,
) -> dict:
    """Write ``iq_{level}.h5`` — the S5 contract file for one realism level.

    ``meta`` carries the per-row S4 datasets (t_sec / target_ids / tau_s /
    fd_hz / alpha_mag / alpha_phase_rad) plus ``cfo_applied_hz`` and
    ``sfo_drift_samples``. Provenance attrs reference every input file.
    """
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"iq_{level}.h5"

    n_time, n_fft = int(echo.shape[0]), int(echo.shape[1])
    t_sec = np.asarray(meta["t_sec"], dtype=float)
    dt = float(t_sec[1] - t_sec[0]) if n_time > 1 else 0.0

    # capture_id: stable lineage hash of the parent capture + level + seed
    capture_id = hashlib.sha256(
        f"{parent_capture_id}|{level}|{scene['seed']}".encode()
    ).hexdigest()[:16]

    # Parent provenance: Phase 2 rotor attrs (absent on Phase 1 records) and
    # the parent's scene hash (the rotor scene differs from the shipped one).
    with h5py.File(parent_iq_path, "r") as parent_h5:
        parent_attrs = {key: parent_h5.attrs[key] for key in parent_h5.attrs}
    parent_rotor_enabled = bool(parent_attrs.get("rotor_enabled", False))
    parent_sha_scene = parent_attrs.get("sha256_scene")

    with h5py.File(out_path, "w") as h5:
        h5.create_dataset("echo", data=echo.astype(IQ_DTYPE),
                          chunks=(1, n_fft), track_times=False)
        h5.create_dataset("t_sec", data=t_sec, track_times=False)
        h5.create_dataset("target_ids", data=meta["target_ids"], track_times=False)
        for col in ("tau_s", "fd_hz", "alpha_mag", "alpha_phase_rad"):
            h5.create_dataset(col, data=np.asarray(meta[col], dtype=float), track_times=False)
        h5.create_dataset("cfo_applied_hz",
                          data=np.asarray(meta["cfo_applied_hz"], dtype=float), track_times=False)
        h5.create_dataset("sfo_drift_samples",
                          data=np.asarray(meta["sfo_drift_samples"], dtype=float), track_times=False)

        m = h5.create_group("metrics")
        for k, v in measurements.items():
            if isinstance(v, bool) or v is None:
                continue
            if isinstance(v, (int, float)):
                if np.isfinite(v):
                    m.attrs[k] = float(v)
            elif isinstance(v, str):
                m.attrs[k] = v

        # ---------------- SEC-1 provenance (plan §2.4) ----------------
        h5.attrs["stage"] = "S5-realism"
        h5.attrs["scenario_id"] = scene["scenario_id"]
        h5.attrs["mode"] = mode
        h5.attrs["sensor_id"] = str(realism["sensor_id"])
        h5.attrs["channel_id"] = str(realism["channel_id"])
        h5.attrs["sample_start_utc"] = str(realism["sample_start_utc"])
        h5.attrs["capture_id"] = capture_id
        h5.attrs["parent_stage"] = "S4-M5"
        h5.attrs["parent_capture_id"] = str(parent_capture_id)
        h5.attrs["impairments_level"] = level
        h5.attrs["seed"] = int(scene["seed"])
        h5.attrs["fs_hz"] = float(nr_config["fs_hz"])
        h5.attrs["n_fft"] = n_fft
        h5.attrs["beacon_symbol"] = int(nr_config["srs"]["symbol_index"])
        h5.attrs["dt_sec"] = dt
        h5.attrs["n_time"] = n_time
        h5.attrs["coordinate_frame"] = scene["geometry"]["frame"]
        h5.attrs["tool_version"] = TOOL_VERSION

        h5.attrs["sha256_parent_iq"] = sha256_file(parent_iq_path)
        h5.attrs["sha256_scene"] = (
            parent_sha_scene if parent_sha_scene is not None
            else sha256_file(DEFAULT_SCENE_PATH)
        )
        h5.attrs["sha256_nr_config"] = sha256_file(DEFAULT_NR_CONFIG_PATH)
        h5.attrs["sha256_realism"] = sha256_file(DEFAULT_REALISM_PATH)
        h5.attrs["sha256_echo_gt"] = sha256_file(
            REPO_ROOT / "data" / "processed" / f"echo_gt_{mode}.parquet")
        h5.attrs["sha256_trajectory"] = sha256_file(
            REPO_ROOT / "data" / "processed" / f"trajectory_{mode}.parquet")
        h5.attrs["sha256_tx_samples"] = sha256_file(
            REPO_ROOT / "data" / "processed" / "tx_samples.npy")
        h5.attrs["sha256_srs_grid"] = sha256_file(
            REPO_ROOT / "data" / "processed" / "srs_grid.npy")

        h5.attrs["health_flags"] = json.dumps(
            health_flags_for_level(level, realism, measurements)
            + (["rotor-enabled"] if parent_rotor_enabled else [])
        )
        h5.attrs["realism_summary"] = json.dumps(applied, sort_keys=True)

        # Phase 2 rotor provenance (copied only when the parent has it).
        for attr in ROTOR_ATTRS:
            if attr in parent_attrs:
                h5.attrs[attr] = parent_attrs[attr]

    return {"path": out_path, "capture_id": capture_id,
            "sha256": sha256_file(out_path),
            "size_mb": round(out_path.stat().st_size / 1e6, 2)}


def write_metrics_json(summary: dict, output_dir: str | Path | None = None) -> Path:
    """Write the S5 metrics report next to the IQ files (E05 evidence)."""
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "s5_metrics.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return out_path
