"""S2 — 3D kinematics and trajectory generation (SIM-01).

Generates the ground-truth motion Parquet files consumed by S4
(bistatic geometry) and S9 (micro-Doppler features).

Decisions locked with the team lead (2026-11-14):
- Tx position AND the official scenario target come from ``configs/scene.yaml``
  via ``echoeye.config.load_scene`` — scene.yaml wins on numbers. The
  ``const_v`` file IS the official S-0001 scenario: it reads ``p0_m`` and
  ``v0_mps`` of target T-01 straight from the contract (no hard-coded
  trajectory numbers anywhere).
- The other five scenarios are **auxiliary test scenarios**: their numbers are
  valid simulation inputs for edge-case testing (zero-Doppler, crossing for
  S10 association, ...) but they do NOT represent the official scene target.
- One Parquet file per scenario (6 files) under ``data/processed/``.
- Target IDs follow the plan contract: ``UAV001`` for single-target files and
  ``UAV001``/``UAV002`` for the crossing files.

Time grid: ``t = np.arange(n) * dt`` with dt = 1 ms — 10,000 samples per
target over [0, 9.999] s (no ``linspace`` slippage). Positions are the exact
closed-form solutions of the plan's kinematics equations
``p[k+1] = p[k] + v·Δt + ½·a·Δt²``, ``v[k+1] = v[k] + a·Δt`` — no numeric
drift, and ``rt_m = ‖p − p_Tx‖`` (straight-line Tx→Target only; the full
bistatic path Tx→Target→Rx is S4's job).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Time grid (plan: Δt = 1 ms, 10 s per scenario)
# ---------------------------------------------------------------------------
DT = 1e-3          # seconds
DURATION = 10.0    # seconds
NUM_STEPS = int(DURATION / DT)  # 10,000 samples per target

SCENARIOS = (
    "hover",
    "const_v",
    "circle",
    "approach_recede",
    "crossing",
    "near_crossing",
)

# Data contract 2.4 — trajectory.parquet column order
COLUMNS = (
    "t_sec",
    "target_id",
    "x_m", "y_m", "z_m",
    "vx_mps", "vy_mps", "vz_mps",
    "rt_m",
)

# Near-crossing vertical separation (m) — near-miss variant, no collision
NEAR_CROSSING_SEPARATION_M = 5.0

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "data" / "processed"


def time_grid() -> np.ndarray:
    """Uniform 1 ms grid: 10,000 samples over [0, 9.999] s."""
    return np.arange(NUM_STEPS) * DT


def _single_target_state(mode: str, t: np.ndarray, target: dict | None = None):
    """Closed-form state (x, y, z, vx, vy, vz) for one-target scenarios.

    ``target`` is the official scene target from ``configs/scene.yaml``
    (contract fields: ``p0_m``, ``v0_mps``). The ``const_v`` scenario IS the
    official S-0001 scenario and MUST be built from it — the auxiliary
    scenarios (hover, circle, approach_recede) keep their own test numbers.
    """
    one = lambda v: np.full_like(t, v, dtype=float)
    if mode == "hover":
        # Auxiliary: stationary target — zero-Doppler verification
        return one(40.0), one(40.0), one(30.0), one(0.0), one(0.0), one(0.0)
    if mode == "const_v":
        # OFFICIAL S-0001 scenario — p0/v0 come from scene.yaml target T-01.
        if target is None:
            raise ValueError(
                "const_v is the official scene scenario: target (p0_m/v0_mps) "
                "from configs/scene.yaml is required"
            )
        px0, py0, pz0 = (float(v) for v in target["p0_m"])
        vx0, vy0, vz0 = (float(v) for v in target["v0_mps"])
        return (
            px0 + vx0 * t,
            py0 + vy0 * t,
            pz0 + vz0 * t,
            one(vx0),
            one(vy0),
            one(vz0),
        )
    if mode == "circle":
        # Auxiliary: coordinated turn R = 40 m, v = 20 m/s, ω = 0.5 rad/s (≈ 286.5° in 10 s)
        w = 0.5
        return (
            40.0 * np.cos(w * t),
            100.0 + 40.0 * np.sin(w * t),
            one(40.0),
            -40.0 * w * np.sin(w * t),
            40.0 * w * np.cos(w * t),
            one(0.0),
        )
    if mode == "approach_recede":
        # Auxiliary: straight-line fly-by at 16 m/s — radial Doppler reverses at CPA
        # (reversal comes from geometry, not from a speed change — documented).
        return one(30.0), 80.0 - 16.0 * t, one(50.0), one(0.0), one(-16.0), one(0.0)
    raise ValueError(f"unknown single-target scenario: {mode!r}")


def _radial_range(x, y, z, tx_xyz_m):
    """rt_m — straight-line distance Tx→Target (NOT the bistatic echo path)."""
    tx = np.asarray(tx_xyz_m, dtype=float)
    return np.sqrt((x - tx[0]) ** 2 + (y - tx[1]) ** 2 + (z - tx[2]) ** 2)


def _single_target_frame(mode: str, tx_xyz_m, target: dict | None = None) -> pd.DataFrame:
    t = time_grid()
    x, y, z, vx, vy, vz = _single_target_state(mode, t, target)
    rt = _radial_range(x, y, z, tx_xyz_m)
    return pd.DataFrame({
        "t_sec": np.round(t, 4),
        "target_id": "UAV001",
        "x_m": np.round(x, 3),
        "y_m": np.round(y, 3),
        "z_m": np.round(z, 3),
        "vx_mps": np.round(vx, 3),
        "vy_mps": np.round(vy, 3),
        "vz_mps": np.round(vz, 3),
        "rt_m": np.round(rt, 3),
    })


def _crossing_frame(tx_xyz_m, near: bool) -> pd.DataFrame:
    """Two targets crossing — exact collision (intended edge case for S10) or
    the realistic near-miss variant (UAV002 flies ``NEAR_CROSSING_SEPARATION_M``
    higher; minimum inter-target distance = 5 m at closest approach)."""
    t = time_grid()
    z2 = 50.0 if near else 45.0

    # UAV001: west→east along X at 12 m/s · UAV002: south→north along Y at 12 m/s
    x1, y1, z1 = -60.0 + 12.0 * t, np.full(NUM_STEPS, 50.0), np.full(NUM_STEPS, 45.0)
    x2, y2, z2a = np.zeros(NUM_STEPS), -10.0 + 12.0 * t, np.full(NUM_STEPS, z2)
    vx1, vy1, vz1 = np.full(NUM_STEPS, 12.0), np.zeros(NUM_STEPS), np.zeros(NUM_STEPS)
    vx2, vy2, vz2 = np.zeros(NUM_STEPS), np.full(NUM_STEPS, 12.0), np.zeros(NUM_STEPS)
    rt1 = _radial_range(x1, y1, z1, tx_xyz_m)
    rt2 = _radial_range(x2, y2, z2a, tx_xyz_m)

    return pd.DataFrame({
        "t_sec": np.round(np.tile(t, 2), 4),
        "target_id": ["UAV001"] * NUM_STEPS + ["UAV002"] * NUM_STEPS,
        "x_m": np.round(np.concatenate([x1, x2]), 3),
        "y_m": np.round(np.concatenate([y1, y2]), 3),
        "z_m": np.round(np.concatenate([z1, z2a]), 3),
        "vx_mps": np.round(np.concatenate([vx1, vx2]), 3),
        "vy_mps": np.round(np.concatenate([vy1, vy2]), 3),
        "vz_mps": np.round(np.concatenate([vz1, vz2]), 3),
        "rt_m": np.round(np.concatenate([rt1, rt2]), 3),
    })


def generate(mode: str, tx_xyz_m, target: dict | None = None) -> pd.DataFrame:
    """Generate one scenario frame.

    ``tx_xyz_m`` and ``target`` come from the scene contract — ``target`` is
    required for the official ``const_v`` scenario (T-01's p0_m/v0_mps).
    """
    if mode in ("crossing", "near_crossing"):
        return _crossing_frame(tx_xyz_m, near=(mode == "near_crossing"))
    return _single_target_frame(mode, tx_xyz_m, target)


def generate_all(output_dir: str | Path | None = None, scene: dict | None = None) -> dict[str, Path]:
    """Generate all six scenario Parquet files.

    ``scene`` defaults to the shipped ``configs/scene.yaml`` loaded through
    ``echoeye.config.load_scene`` — the only sanctioned entry point (S1 rule).
    ``const_v`` (the official scenario) is built from the scene target T-01.
    """
    if scene is None:
        from echoeye.config import load_scene  # local import: keeps module importable standalone

        scene = load_scene()
    tx = scene["geometry"]["tx_xyz_m"]
    target = scene["targets"][0]  # T-01 — official scenario target

    out = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    files: dict[str, Path] = {}
    for mode in SCENARIOS:
        df = generate(mode, tx, target)
        missing = [c for c in COLUMNS if c not in df.columns]
        if missing:
            raise AssertionError(f"{mode}: missing contract columns {missing}")
        path = out / f"trajectory_{mode}.parquet"
        df.to_parquet(path, index=False)
        files[mode] = path
    return files


if __name__ == "__main__":  # standalone run: python src/echoeye/motion/trajectory.py
    import sys

    sys.path.insert(0, str(_REPO_ROOT / "src"))
    written = generate_all()
    for mode, path in written.items():
        print(f"OK {mode:16s} -> {path}")
