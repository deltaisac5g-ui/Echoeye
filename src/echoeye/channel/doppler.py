"""S4 — Bistatic Doppler (SIM-03): geometry-dependent, never 2v/λ.

The bistatic Doppler projects the target velocity onto BOTH line-of-sight
unit vectors (Tx→target and Rx→target):

    fD = −(1/λ) · vᵀ (u_t + u_r)        λ = c / fc

``2v/λ`` is the monostatic shortcut and is FORBIDDEN (governing rule 1).

Sign convention (documented once, here — S7 must use the same one):
- fD > 0 ⇔ the excess path ΔL is shrinking (target approaching the
  bistatic geometry — echo tones shift UP)
- fD < 0 ⇔ ΔL is growing (receding — tones shift DOWN)

Equivalent physics: fD = −(1/λ)·dΔL/dt exactly, so a correctly
time-varying delay automatically produces this Doppler — the acceptance
test ``test_doppler_matches_delta_L_rate`` enforces the identity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from echoeye.channel.geometry import C_MPS

# Data contract: echo ground-truth Doppler columns (S4 → S7/S9).
DOPPLER_COLUMNS = ("t_sec", "target_id", "fd_hz")

_REQUIRED_TRAJ_COLUMNS = (
    "t_sec", "target_id", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps",
)
_REQUIRED_GEOM_COLUMNS = ("rt_m", "rr_m")


def compute_doppler(
    traj_df: pd.DataFrame,
    geom_df: pd.DataFrame,
    tx_xyz_m: tuple[float, float, float],
    rx_xyz_m: tuple[float, float, float],
    fc_hz: float,
) -> pd.DataFrame:
    """Per-row bistatic Doppler, row-aligned with ``geom_df``.

    ``fc_hz`` comes from the scene contract (``scene["nr"]["fc_hz"]``).
    Returns DOPPLER_COLUMNS; ``fd_hz`` rounded to 6 dp.

    Raises:
        ValueError: missing contract columns, or geometry frame not
            row-aligned with the trajectory frame.
    """
    missing = [c for c in _REQUIRED_TRAJ_COLUMNS if c not in traj_df.columns]
    if missing:
        raise ValueError(f"trajectory frame is missing contract columns: {missing}")
    missing_g = [c for c in _REQUIRED_GEOM_COLUMNS if c not in geom_df.columns]
    if missing_g:
        raise ValueError(f"geometry frame is missing contract columns: {missing_g}")
    if len(geom_df) != len(traj_df):
        raise ValueError(
            "geometry frame must be row-aligned with the trajectory frame "
            f"({len(geom_df)} vs {len(traj_df)} rows)"
        )

    lam = C_MPS / float(fc_hz)
    tx = np.asarray(tx_xyz_m, dtype=float)
    rx = np.asarray(rx_xyz_m, dtype=float)
    points = traj_df[["x_m", "y_m", "z_m"]].to_numpy(dtype=float)
    vel = traj_df[["vx_mps", "vy_mps", "vz_mps"]].to_numpy(dtype=float)
    rt = geom_df["rt_m"].to_numpy(dtype=float)
    rr = geom_df["rr_m"].to_numpy(dtype=float)

    u_t = (points - tx) / rt[:, None]  # unit vector Tx → target
    u_r = (points - rx) / rr[:, None]  # unit vector Rx → target
    radial_rate = np.sum(vel * (u_t + u_r), axis=1)  # = dΔL/dt (m/s)
    fd = -radial_rate / lam

    return pd.DataFrame({
        "t_sec": traj_df["t_sec"].to_numpy(),
        "target_id": traj_df["target_id"].to_numpy(),
        "fd_hz": np.round(fd, 6),
    })
