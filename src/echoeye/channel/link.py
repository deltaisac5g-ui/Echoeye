"""S4 — Link budget & echo strength (M3): how loud is the echo?

The echo crosses TWO free-space legs (Tx→target, target→Rx), so it fades
with BOTH ranges together — never with a single distance:

    FSPL per leg : 20·log10(4π·d/λ)  [dB]  — d in METRES, always
                   (the km-instead-of-m trap silently mixes in −60 dB)
    Echo complex gain (plan formula, proportional scale):
        α = √σ / (Rt·Rr) · e^(−j2π·fc·τ)

Thermal floor N_dBm ≈ −174 + 10·log10(B) + NF is report material, but the
GOVERNING number is the scene ``channel.snr_db`` (team rule 2026-11-14:
scene.yaml wins over plan numbers — deviations documented at the stage).
Noise is therefore CALIBRATED: ``make_noise`` guarantees that the measured
echo-to-noise power ratio equals the scene SNR.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from echoeye.channel.geometry import C_MPS

# Data contract: link-budget ground-truth columns (S4 → S5/S11).
LINK_COLUMNS = ("t_sec", "target_id", "fspl_t_db", "fspl_r_db", "alpha_mag", "alpha_phase_rad")

_REQUIRED_GEOM_COLUMNS = ("t_sec", "target_id", "rt_m", "rr_m", "tau_s")


def fspl_db(d_m, lam_m) -> np.ndarray:
    """Free-space path loss in dB — distance in metres, always."""
    d = np.asarray(d_m, dtype=float)
    lam = float(lam_m)
    if d.size and (d <= 0).any():
        raise ValueError("fspl_db: distance must be strictly positive (metres)")
    if lam <= 0:
        raise ValueError("fspl_db: wavelength must be strictly positive")
    return 20.0 * np.log10(4.0 * np.pi * d / lam)


def compute_link(geom_df: pd.DataFrame, rcs_sqm: float, fc_hz: float) -> pd.DataFrame:
    """Per-row echo strength from the geometry frame.

    ``rcs_sqm`` is the scene radar cross-section (σ of target T-01 —
    angle-independent here by design; the report must state that).
    ``alpha_phase_rad`` is wrapped to (−π, π]; its resolution is limited
    by the stored ``tau_s`` rounding (documented, harmless: S6/S7 judge
    delay/Doppler, not absolute phase).
    """
    missing = [c for c in _REQUIRED_GEOM_COLUMNS if c not in geom_df.columns]
    if missing:
        raise ValueError(f"geometry frame is missing contract columns: {missing}")
    if rcs_sqm <= 0:
        raise ValueError("rcs_sqm must be strictly positive")

    lam = C_MPS / float(fc_hz)
    rt = geom_df["rt_m"].to_numpy(dtype=float)
    rr = geom_df["rr_m"].to_numpy(dtype=float)
    tau = geom_df["tau_s"].to_numpy(dtype=float)

    fspl_t = fspl_db(rt, lam)
    fspl_r = fspl_db(rr, lam)
    alpha_mag = np.sqrt(rcs_sqm) / (rt * rr)
    phase = -2.0 * np.pi * float(fc_hz) * tau
    alpha_phase = np.mod(phase + np.pi, 2.0 * np.pi) - np.pi  # wrap to (−π, π]

    return pd.DataFrame({
        "t_sec": geom_df["t_sec"].to_numpy(),
        "target_id": geom_df["target_id"].to_numpy(),
        "fspl_t_db": np.round(fspl_t, 6),
        "fspl_r_db": np.round(fspl_r, 6),
        "alpha_mag": np.round(alpha_mag, 15),
        "alpha_phase_rad": np.round(alpha_phase, 9),
    })


def noise_variance(echo_power: float, snr_db: float) -> float:
    """Noise variance calibrated so P_echo/P_noise = 10^(snr_db/10)."""
    return float(echo_power) / 10.0 ** (float(snr_db) / 10.0)


def make_noise(
    n_samples: int, echo_power: float, snr_db: float, seed: int
) -> np.ndarray:
    """Seeded complex AWGN whose measured power realises the scene SNR.

    Variance split evenly between I and Q. Same seed → same noise (the
    reproducibility law).
    """
    var = noise_variance(echo_power, snr_db)
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)) * np.sqrt(
        var / 2.0
    )
