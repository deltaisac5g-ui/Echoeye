"""S4 — Bistatic geometry (SIM-03 core): the heart of the project.

The echo path is Tx → target → Rx while the reference travels the direct
Tx→Rx leg. The excess path over that reference defines the measured delay:

    ΔL = |Tx−T| + |T−Rx| − |Tx−Rx|      τ = ΔL / c

Monostatic ``R = cτ/2`` is FORBIDDEN (master-plan governing rule 1) — the
two legs differ, so there is no factor 2. This module produces the delay
ground truth that S6–S8's measurements must reproduce (acceptance:
"measured delay = geometry").

Inputs are the S2 trajectory contract columns (t_sec, target_id, x/y/z_m);
geometry is computed per row, so multi-target files (crossing) just work.
Rounding matches S2's style: distances 3 dp, τ 12 dp (≈ ps resolution).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Speed of light in vacuum (exact SI value, m/s).
C_MPS = 299_792_458.0

# Data contract: echo ground-truth geometry columns (S4 → S6/S7/S8).
GEOMETRY_COLUMNS = ("t_sec", "target_id", "rt_m", "rr_m", "lt_m", "dl_m", "tau_s")

_REQUIRED_TRAJ_COLUMNS = ("t_sec", "target_id", "x_m", "y_m", "z_m")


def compute_geometry(
    traj_df: pd.DataFrame,
    tx_xyz_m: tuple[float, float, float],
    rx_xyz_m: tuple[float, float, float],
) -> pd.DataFrame:
    """Per-row bistatic geometry for one trajectory frame.

    ``traj_df`` is an S2 trajectory frame (t_sec, target_id, x/y/z_m, ...).
    ``tx_xyz_m`` / ``rx_xyz_m`` come from the scene contract via
    ``echoeye.config.load_scene`` — never hard-coded here.

    Returns:
        DataFrame with GEOMETRY_COLUMNS: ``rt_m`` (Tx→target),
        ``rr_m`` (target→Rx), ``lt_m`` (direct Tx→Rx), ``dl_m`` (excess
        path ΔL) and ``tau_s`` (excess delay = ΔL/c).

    Raises:
        ValueError: missing trajectory columns, or a target coinciding
            with Tx/Rx (the geometry is undefined there).
    """
    missing = [c for c in _REQUIRED_TRAJ_COLUMNS if c not in traj_df.columns]
    if missing:
        raise ValueError(f"trajectory frame is missing contract columns: {missing}")

    tx = np.asarray(tx_xyz_m, dtype=float)
    rx = np.asarray(rx_xyz_m, dtype=float)
    points = traj_df[["x_m", "y_m", "z_m"]].to_numpy(dtype=float)

    rt = np.linalg.norm(points - tx, axis=1)
    rr = np.linalg.norm(points - rx, axis=1)
    if (rt < 1e-9).any() or (rr < 1e-9).any():
        raise ValueError(
            "target coincides with Tx or Rx — bistatic geometry is undefined there"
        )

    lt = float(np.linalg.norm(rx - tx))
    dl = rt + rr - lt  # excess path — deliberately NO division by 2 (bistatic ≠ monostatic)
    tau = dl / C_MPS

    return pd.DataFrame({
        "t_sec": traj_df["t_sec"].to_numpy(),
        "target_id": traj_df["target_id"].to_numpy(),
        "rt_m": np.round(rt, 3),
        "rr_m": np.round(rr, 3),
        "lt_m": np.round(lt, 3),
        "dl_m": np.round(dl, 3),
        "tau_s": np.round(tau, 12),
    })
