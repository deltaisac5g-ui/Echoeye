"""S5 Level 2 — hardware impairments: IQ imbalance, CFO, SFO.

The three plan equations (S5 section of the master plan):

    IQ : r[n] = α·s[n] + β·s*[n]
           → in the spectrum every component at +f leaks a MIRROR at −f
             with relative power |β/α|²  (the image frequency).
    CFO: r[n] = s[n]·e^(j(2π·Δf·t_n + φ0))
           → t_n is the ABSOLUTE sample time (row stamp t_m + n/fs):
             the slow-time rows accumulate a rotating common phase
             2π·Δf·t_m (visible to S6), the fast-time sweep adds mild ICI.
    SFO: Δt_n ≈ ε·n/fs
           → the sampling-clock error accumulates a delay drift
             δ(t) = ε·t·fs SAMPLES (0.05 ppm → 6.144 samples/s here),
             applied as a per-row FRACTIONAL frequency-domain delay ramp
             (integer roll stays forbidden — the S4 handover rule).

CFO/SFO/IQ are CONFIG constants, never random (plan p.28: they may differ
between experiments, but each experiment is fixed and reproducible).
"""

from __future__ import annotations

import numpy as np


def expected_irr_db(alpha: float, beta: float) -> float:
    """IRR of r = α·s + β·s* — 10·log10(|α|²/|β|²), +∞ for β = 0."""
    a, b = abs(float(alpha)), abs(float(beta))
    if b == 0.0:
        return float("inf")
    return float(10.0 * np.log10((a / b) ** 2))


def apply_iq_imbalance(echo: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """r[n] = α·s[n] + β·s*[n] — the conjugate path creates the image band.

    β = 0 (balanced receiver) leaves the record UNTOUCHED — the acceptance
    test pins exactly that: no image frequency at the correct settings.
    """
    s = np.asarray(echo, dtype=np.complex128)
    return float(alpha) * s + float(beta) * np.conj(s)


def apply_cfo(
    echo: np.ndarray,
    t_sec: np.ndarray,
    delta_f_hz: float,
    fs_hz: float,
    phase0_rad: float = 0.0,
    chunk_rows: int = 1024,
) -> np.ndarray:
    """r[m, n] = s[m, n]·e^(j(2πΔf(t_m + n/fs) + φ0)) — chunked over rows."""
    out = np.array(echo, dtype=np.complex128, copy=True)
    t = np.asarray(t_sec, dtype=float)[: out.shape[0]]
    df, fs, phi0 = float(delta_f_hz), float(fs_hz), float(phase0_rad)
    n_fft = out.shape[1]
    fast_phase = 2.0 * np.pi * df * np.arange(n_fft, dtype=float) / fs   # within-row ICI term
    for r0 in range(0, out.shape[0], chunk_rows):
        r1 = min(r0 + chunk_rows, out.shape[0])
        row_phase = 2.0 * np.pi * df * t[r0:r1] + phi0                  # slow-time accumulation
        out[r0:r1] *= np.exp(1j * (row_phase[:, None] + fast_phase[None, :]))
    return out


def apply_sfo(
    echo: np.ndarray,
    t_sec: np.ndarray,
    eps: float,
    fs_hz: float,
    chunk_rows: int = 512,
) -> np.ndarray:
    """Per-row fractional delay ramp δ_m = ε·t_m·fs samples (freq domain).

    The within-row stretch ε·n (≤ 0.4 sample for |ε| ≤ 1e-4 · 4096) is
    neglected and the bound documented — the DOMINANT observable is the
    inter-row drift an estimator must see.
    """
    if float(eps) == 0.0:
        return np.array(echo, dtype=np.complex128, copy=True)
    out = np.array(echo, dtype=np.complex128, copy=True)
    t = np.asarray(t_sec, dtype=float)[: out.shape[0]]
    n_fft = out.shape[1]
    k = np.arange(n_fft, dtype=float)
    for r0 in range(0, out.shape[0], chunk_rows):
        r1 = min(r0 + chunk_rows, out.shape[0])
        spec = np.fft.fft(out[r0:r1], axis=1)
        delta_samples = float(eps) * t[r0:r1] * float(fs_hz)            # drift per row
        ramp = np.exp(-1j * 2.0 * np.pi * np.outer(delta_samples, k) / n_fft)
        out[r0:r1] = np.fft.ifft(spec * ramp, axis=1)
    return out


# ---------------------------------------------------------------------------
# Wire-side estimators (judge the applied effects from the record itself)
# ---------------------------------------------------------------------------

def estimate_cfo_hz(rows: np.ndarray, t_sec: np.ndarray, key_fd_hz: np.ndarray) -> float:
    """CFO from DIFFERENTIAL DC-pilot phase minus the KNOWN target Doppler.

    The DC subcarrier carries no delay ramp (e^0), so its phase evolves at
    fd + Δf. Instead of unwrapping an absolute phase (fragile: any
    decimation or drift breaks it), each CONSECUTIVE row pair gives a
    principal-valued increment

        Δφ_m = angle(R_dc[m+1]·conj(R_dc[m])) = 2π(fd+Δf)·dt  (mod 1 turn),

    exact whenever |fd+Δf| < 1/(2·dt) — the config's documented slow-time
    Nyquist constraint (fs_slow = 1 kHz → |fd+Δf| < 500 Hz). Subtracting the
    key fd at each pair midpoint removes the geometry term; the median over
    pairs is the CFO.

    ``rows`` must be a DENSE (consecutive) row block — a spread subset would
    alias the increments. key_fd_hz is the per-row Doppler key for the block.
    """
    rows = np.atleast_2d(np.asarray(rows, dtype=np.complex128))
    if rows.shape[0] < 3:
        raise ValueError("estimate_cfo_hz needs at least 3 consecutive rows")
    spec_dc = np.fft.fft(rows, axis=1)[:, 0]
    dphi = np.angle(spec_dc[1:] * np.conj(spec_dc[:-1]))
    t = np.asarray(t_sec, dtype=float)
    fd = np.asarray(key_fd_hz, dtype=float)
    dt = np.diff(t)
    f_total = dphi / (2.0 * np.pi * dt)                     # fd + Δf per pair
    fd_mid = 0.5 * (fd[:-1] + fd[1:])                       # geometry term per pair
    return float(np.median(f_total - fd_mid))


def _delay_samples_fft(row: np.ndarray, beacon_time: np.ndarray) -> float:
    """Sub-sample delay (samples) of one row via circular FFT correlation.

    The correlation peak is refined parabolically (same estimator family as
    S4's ``measure_delay_samples``) — integer-argmax resolution is too coarse
    for a 0.05 ppm SFO drift over short windows.
    """
    corr = np.abs(np.fft.ifft(np.fft.fft(row) * np.conj(np.fft.fft(beacon_time))))
    n = corr.size
    p = int(np.argmax(corr))
    y0, y1, y2 = corr[(p - 1) % n], corr[p], corr[(p + 1) % n]
    denom = y0 - 2.0 * y1 + y2
    delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-30 else 0.0
    return float(p + delta)


def _unwrap_delay(delay_samples: np.ndarray, n_fft: int) -> np.ndarray:
    """Unwrap a circular (mod n_fft) delay time-series into a line."""
    d = np.asarray(delay_samples, dtype=float).copy()
    half = n_fft / 2.0
    d[d > half] -= n_fft
    d[d < -half] += n_fft
    for i in range(1, d.size):
        while d[i] - d[i - 1] > half:
            d[i] -= n_fft
        while d[i] - d[i - 1] < -half:
            d[i] += n_fft
    return d


def estimate_sfo_ppm(
    rows: np.ndarray,
    t_sec: np.ndarray,
    beacon_time: np.ndarray,
    key_tau_s: np.ndarray,
    fs_hz: float,
    max_rows: int = 240,
) -> float:
    """ε̂ from the delay-drift slope: residual delay vs time, ÷ fs.

    Rows are sub-sampled evenly (deterministic) before correlating — enough
    slope resolution at a fraction of the cost.
    """
    rows = np.atleast_2d(np.asarray(rows, dtype=np.complex128))
    n_fft = rows.shape[1]
    pick = np.unique(np.linspace(0, rows.shape[0] - 1, min(max_rows, rows.shape[0])).astype(int))
    t = np.asarray(t_sec, dtype=float)[pick]
    tau = np.asarray(key_tau_s, dtype=float)[pick]
    d = np.array([_delay_samples_fft(rows[p], beacon_time) for p in pick])
    # key delay in samples, folded to the circular argmax branch
    tau_samples = np.mod(tau * float(fs_hz), n_fft)
    tau_samples = _unwrap_delay(tau_samples, n_fft)
    d = _unwrap_delay(d, n_fft)
    slope = np.polyfit(t - t[0], d - tau_samples, 1)[0]                # samples per second
    return float(slope / float(fs_hz) * 1e6)
