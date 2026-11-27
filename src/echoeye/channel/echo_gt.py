"""S4 — echo ground-truth writer (M4): the answer-key file.

Combines the three S4 layers — geometry (delay), Doppler (tone shift) and
link budget (strength) — into one row-aligned frame per scenario. This is
the table S6–S8 measurements are judged against (acceptance: "measured
delay/Doppler = this file").

Contract note: the plan names a single ``echo_gt.parquet``; like S2's
per-scenario trajectories we write ``echo_gt_{mode}.parquet`` (same team
decision pattern, documented here). RCS: the scene carries one target
(T-01) whose σ is applied to every modelled UAV — the auxiliary S2 IDs
(UAV002, ...) inherit it by design and the report must say so.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if __name__ == "__main__":
    # Direct execution: bootstrap the src layout BEFORE the package imports below
    # (same intent as trajectory.py's __main__ block).
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import pandas as pd

from echoeye.channel.doppler import compute_doppler
from echoeye.channel.geometry import compute_geometry
from echoeye.channel.link import compute_link
from echoeye.config import load_scene
from echoeye.motion.trajectory import SCENARIOS

# Data contract: the S4 answer-key columns, in order.
ECHO_GT_COLUMNS = (
    "t_sec",
    "target_id",
    "rt_m",
    "rr_m",
    "lt_m",
    "dl_m",
    "tau_s",
    "fd_hz",
    "fspl_t_db",
    "fspl_r_db",
    "alpha_mag",
    "alpha_phase_rad",
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRAJ_DIR = _REPO_ROOT / "data" / "processed"
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "data" / "processed"


def build_echo_gt(traj_df: pd.DataFrame, scene: dict) -> pd.DataFrame:
    """One scenario's answer key: trajectory + geometry + Doppler + link.

    Rows stay aligned with ``traj_df`` (the S2 contract frame).
    """
    tx = scene["geometry"]["tx_xyz_m"]
    rx = scene["geometry"]["rx_xyz_m"]
    fc = scene["nr"]["fc_hz"]
    rcs = float(scene["targets"][0]["rcs_sqm"])

    geom = compute_geometry(traj_df, tx, rx)
    fd = compute_doppler(traj_df, geom, tx, rx, fc)
    link = compute_link(geom, rcs, fc)

    out = pd.DataFrame({
        "t_sec": geom["t_sec"].to_numpy(),
        "target_id": geom["target_id"].to_numpy(),
        "rt_m": geom["rt_m"].to_numpy(),
        "rr_m": geom["rr_m"].to_numpy(),
        "lt_m": geom["lt_m"].to_numpy(),
        "dl_m": geom["dl_m"].to_numpy(),
        "tau_s": geom["tau_s"].to_numpy(),
        "fd_hz": fd["fd_hz"].to_numpy(),
        "fspl_t_db": link["fspl_t_db"].to_numpy(),
        "fspl_r_db": link["fspl_r_db"].to_numpy(),
        "alpha_mag": link["alpha_mag"].to_numpy(),
        "alpha_phase_rad": link["alpha_phase_rad"].to_numpy(),
    })
    if list(out.columns) != list(ECHO_GT_COLUMNS):
        raise AssertionError("echo_gt column contract violated — refusing to deliver")
    return out


def write_echo_gt_files(
    output_dir: str | Path | None = None,
    traj_dir: str | Path | None = None,
    scene: dict | None = None,
) -> dict[str, Path]:
    """Write ``echo_gt_{mode}.parquet`` for all six S2 scenarios.

    Reads each ``trajectory_{mode}.parquet`` from ``traj_dir`` (defaults to
    ``data/processed``). Returns {mode: path}.
    """
    if scene is None:
        scene = load_scene()
    src_dir = Path(traj_dir) if traj_dir is not None else DEFAULT_TRAJ_DIR
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, Path] = {}
    for mode in SCENARIOS:
        traj = pd.read_parquet(src_dir / f"trajectory_{mode}.parquet")
        path = out_dir / f"echo_gt_{mode}.parquet"
        build_echo_gt(traj, scene).to_parquet(path, index=False)
        files[mode] = path
    return files


if __name__ == "__main__":  # standalone run: python src/echoeye/channel/echo_gt.py
    written = write_echo_gt_files()
    for mode, path in written.items():
        print(f"OK {mode:16s} -> {path}")
