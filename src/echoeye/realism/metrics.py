"""S5 — Measurement core: SQNR, SNR, IRR, and interference-factor metrics.

Every number S5 reports comes from here, with the plan equations (S5 section):

- SQNR theory   : ``6.02·b + 1.76``  (b-bit uniform ADC, full-scale sine)
- SQNR measured : ``10·log10(P_signal / P_quantization-error)``
- IRR           : ``10·log10(|α|²/|β|²)`` — wanted vs image path of the
  IQ imbalance ``r = α·s + β·s*``; estimated from symmetric SRS pilot pairs
  with a complex least-squares fit (independent of the channel gain).
- IF            : ``IF_dB = 10·log10(P_before / P_after)`` — power at the
  target's range bin before vs after clutter suppression.

Oracle philosophy (same as S2/S4 tests): the estimators only use quantities
available on the wire (stored IQ + the public beacon grid), never the very
effect parameters they are supposed to judge.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# SQNR — the plan law
# ---------------------------------------------------------------------------
SQNR_BITS_COEFF = 6.02
SQNR_OFFSET_DB = 1.76


def sqnr_theory_db(bits: int) -> float:
    """Theoretical b-bit ADC SQNR: 6.02·b + 1.76 dB."""
    return SQNR_BITS_COEFF * int(bits) + SQNR_OFFSET_DB


def quantize_adc(
    x: np.ndarray,
    bits: int,
    backoff_db: float = 0.0,
    dither_rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Uniform mid-rise quantizer on I and Q rails (b bits per rail).

    Full scale is derived from the record peak with ``backoff_db`` headroom
    (an AGC convention, documented: the same record → the same scale, so the
    quantizer stays deterministic). Returns ``(quantized, full_scale)``.
    """
    peak = float(np.max(np.abs(x))) if np.asarray(x).size else 0.0
    if peak == 0.0:
        return np.asarray(x, dtype=np.complex128).copy(), 0.0
    full_scale = peak * 10.0 ** (float(backoff_db) / 20.0)
    n_levels = 2 ** (int(bits) - 1)          # levels per sign per rail
    step = full_scale / n_levels             # quantization step Δ
    xr = np.asarray(x, dtype=np.complex128)
    if dither_rng is not None:
        xr = xr + (dither_rng.uniform(-step / 2.0, step / 2.0, xr.shape)
                   + 1j * dither_rng.uniform(-step / 2.0, step / 2.0, xr.shape))
    q = np.clip(np.round(xr.real / step), -n_levels, n_levels - 1) * step \
        + 1j * np.clip(np.round(xr.imag / step), -n_levels, n_levels - 1) * step
    return q, full_scale


def power_db(x: np.ndarray) -> float:
    """Mean complex power of a block, in dB (−inf for an empty block)."""
    p = float(np.mean(np.abs(np.asarray(x, dtype=np.complex128)) ** 2))
    return 10.0 * np.log10(p) if p > 0 else float("-inf")


def sqnr_measured_db(x: np.ndarray, xq: np.ndarray) -> float:
    """Measured SQNR of a quantized block: P_x / P_(x−xq)."""
    err = np.asarray(x, dtype=np.complex128) - np.asarray(xq, dtype=np.complex128)
    p_err = float(np.mean(np.abs(err) ** 2))
    if p_err <= 0.0:
        return float("inf")
    return power_db(x) - 10.0 * np.log10(p_err)


def fidelity_db(reference: np.ndarray, degraded: np.ndarray) -> float:
    """Overall realism distance of a level vs the clean L0 record (dB).

    ``10·log10(P_L0 / P_error)``, error = degraded − reference. NOT the ADC
    SQNR — it aggregates every applied effect (thermal, IQ, CFO, SFO, clutter).
    """
    err = np.asarray(degraded, dtype=np.complex128) - np.asarray(reference, dtype=np.complex128)
    p_err = float(np.mean(np.abs(err) ** 2))
    if p_err <= 0.0:
        return float("inf")
    return power_db(reference) - 10.0 * np.log10(p_err)


# ---------------------------------------------------------------------------
# Subcarrier geometry of the SRS beacon (comb-2)
# ---------------------------------------------------------------------------

def subcarrier_masks(pilot_positions: np.ndarray, n_fft: int, symbol: int):
    """Split the centered FFT grid into (pilot, in-band empty) index arrays.

    ``pilot_positions`` is the S3 contract array (n_pilots, 2) = (symbol, idx).
    In-band empties are the non-pilot indices inside the occupied span —
    with comb-2 offset 0 those are the odd subcarriers: noise-only bins that
    make a clean thermal-floor probe.
    """
    rows = np.asarray(pilot_positions)
    if rows.ndim != 2 or rows.shape[1] != 2:
        raise ValueError(f"pilot_positions must be (n,2)=(symbol,idx), got {rows.shape}")
    idx = rows[rows[:, 0] == int(symbol), 1].astype(int)
    if idx.size == 0:
        raise ValueError(f"no pilot positions for symbol {symbol}")
    pilots = np.unique(idx)
    span = np.arange(int(pilots.min()), int(pilots.max()) + 1)
    empty_inband = np.setdiff1d(span, pilots, assume_unique=False)
    return pilots, empty_inband


def mirror_pairs(pilots: np.ndarray, n_fft: int) -> np.ndarray:
    """Symmetric pilot pairs (i, m) with i < m and m = (n_fft − i) mod n_fft.

    Both members occupied → the image of X(i) lands exactly on bin m. The
    self-mirrored bins (DC and Nyquist, m == i) are excluded.
    """
    pilot_set = set(int(p) for p in pilots)
    pairs = [(i, (n_fft - i) % n_fft) for i in sorted(pilot_set)
             if i < (n_fft - i) % n_fft and (n_fft - i) % n_fft in pilot_set]
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def estimate_snr_db(rows: np.ndarray, pilots: np.ndarray, empty_inband: np.ndarray) -> float:
    """Pilot-bin SNR estimate: (P_pilot − P_empty)/P_empty, dB.

    ``rows`` are TIME-domain records — they are FFT'd here (centered
    convention, matching the srs_grid indexing). Signal lives only on the
    comb pilots; the in-band empties carry noise alone, so the difference
    isolates the per-bin signal power. Robustized with the per-row median.
    """
    rows = np.atleast_2d(np.asarray(rows, dtype=np.complex128))
    spec = np.fft.fftshift(np.fft.fft(rows, axis=1), axes=1)
    p_pilot = np.mean(np.abs(spec[:, pilots]) ** 2, axis=1)
    p_empty = np.mean(np.abs(spec[:, empty_inband]) ** 2, axis=1)
    ratio = np.clip((p_pilot - p_empty) / p_empty, 1e-30, None)
    return float(10.0 * np.log10(np.median(ratio)))


# ---------------------------------------------------------------------------
# IQ imbalance image measurement (complex LS over mirror pilot pairs)
# ---------------------------------------------------------------------------

def measure_image_rejection(
    rows: np.ndarray,
    beacon_grid: np.ndarray,
    tau_s_rows: np.ndarray,
    pairs: np.ndarray,
    scs_khz: float,
) -> dict:
    """Estimate the IQ imbalance image level from the stored IQ rows.

    Model per row (frequency domain, centered index i, mirror m):
        R(i) = c·X_τ(i) + d·conj(X_τ(m)),
        X_τ = beacon grid × the delay ramp e^(−j2πf_k·τ) built from the
        row's OWN stored τ (never from the applied β).
    c/d is channel-independent: |c/d| = |α/β| → IRR_dB = 10·log10(|c|²/|d|²).
    Returns the median-fit estimate over the rows.
    """
    rows = np.atleast_2d(np.asarray(rows, dtype=np.complex128))
    n_fft = beacon_grid.shape[0]
    delta_f = float(scs_khz) * 1e3
    i_idx, m_idx = pairs[:, 0], pairs[:, 1]
    f_i = (i_idx - n_fft / 2.0) * delta_f
    f_m = (m_idx - n_fft / 2.0) * delta_f

    irr_list, c_mag, d_mag = [], [], []
    for row, tau in zip(rows, np.atleast_1d(tau_s_rows)):
        xi = beacon_grid[i_idx] * np.exp(-1j * 2.0 * np.pi * f_i * float(tau))
        xm = beacon_grid[m_idx] * np.exp(-1j * 2.0 * np.pi * f_m * float(tau))
        spec = np.fft.fftshift(np.fft.fft(row))   # centered convention of srs_grid
        r_i = spec[i_idx]
        # complex LS normal equations for [c; d] with design cols (xi, conj(xm))
        a11 = float(np.sum(np.abs(xi) ** 2))
        a22 = float(np.sum(np.abs(xm) ** 2))
        a12 = complex(np.sum(np.conj(xi) * np.conj(xm)))   # a21 = conj(a12)
        b1 = complex(np.sum(np.conj(xi) * r_i))
        b2 = complex(np.sum(xm * r_i))
        det = a11 * a22 - abs(a12) ** 2                     # real by construction
        if abs(det) < 1e-12:
            continue
        c = (a22 * b1 - a12 * b2) / det
        d = (a11 * b2 - np.conj(a12) * b1) / det
        c_mag.append(abs(c)); d_mag.append(abs(d))
        if abs(d) > 0:
            irr_list.append(10.0 * np.log10((abs(c) ** 2) / (abs(d) ** 2)))
    if not irr_list:
        return {"irr_db": float("inf"), "alpha_est": float("nan"),
                "beta_est": float("nan"), "n_rows": 0, "n_pairs": int(len(pairs))}
    return {
        "irr_db": float(np.median(irr_list)),
        "alpha_est": float(np.median(c_mag)),
        "beta_est": float(np.median(d_mag)),
        "n_rows": len(irr_list),
        "n_pairs": int(len(pairs)),
    }


# ---------------------------------------------------------------------------
# Matched-filter range bins, target contrast, and the interference factor
# ---------------------------------------------------------------------------

def matched_filter_profiles(rows: np.ndarray, beacon_time: np.ndarray) -> np.ndarray:
    """FFT-based matched-filter range profile per row (complex, unshifted).

    ``profile = IFFT(FFT(row) · conj(FFT(beacon)))`` — peak at the echo delay
    in samples (parabolic refinement is unnecessary for power metrics).
    """
    rows = np.atleast_2d(np.asarray(rows, dtype=np.complex128))
    b_spec = np.fft.fft(np.asarray(beacon_time, dtype=np.complex128))
    return np.fft.ifft(np.fft.fft(rows, axis=1) * np.conj(b_spec)[None, :], axis=1)


def target_bin_index(tau_s: float, n_fft: int, fs_hz: float) -> int:
    """Range-bin index of a bistatic delay (circular FFT bin)."""
    return int(round(float(tau_s) * float(fs_hz))) % int(n_fft)


def _sidebin_floor(profiles: np.ndarray, bin_idx: int, half_span: int = 32) -> float:
    """Median per-bin power of interference side-bins around the target bin."""
    n_fft = profiles.shape[1]
    offsets = np.concatenate([np.arange(-half_span, -2), np.arange(3, half_span + 1)])
    side = (bin_idx + offsets) % n_fft
    return float(np.median(np.mean(np.abs(profiles[:, side]) ** 2, axis=0)))


def target_contrast_db(profiles: np.ndarray, tau_s: float, n_fft: int, fs_hz: float) -> dict:
    """Target-vs-interference contrast at its own range bin (dB).

    ``SCR_bin = (P_bin − P_sidebins)/P_sidebins`` — the honest "can you see
    it" number for a weak target buried in clutter, independent of any key.
    """
    profiles = np.atleast_2d(np.asarray(profiles, dtype=np.complex128))
    b = target_bin_index(tau_s, n_fft, fs_hz)
    p_bin = float(np.mean(np.abs(profiles[:, b]) ** 2))
    p_side = _sidebin_floor(profiles, b)
    scr = 10.0 * np.log10(max(p_bin - p_side, 1e-30) / max(p_side, 1e-30))
    return {"bin": b, "p_bin": p_bin, "p_side": p_side, "scr_db": float(scr)}


def interference_factor_db(p_before: float, p_after: float) -> float:
    """IF_dB = 10·log10(P_before / P_after) — the plan's clutter-suppression law."""
    if p_before <= 0.0 or p_after <= 0.0:
        return float("inf") if p_after <= 0.0 < p_before else 0.0
    return float(10.0 * np.log10(p_before / p_after))
