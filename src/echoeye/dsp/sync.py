"""S6 — DSP 1/2: receiver synchronization (SFO and CFO correction).

The S5 front end applied its impairments in a fixed order
(``realism/hardware.py``): IQ imbalance → CFO → SFO. S6 undoes the clock
errors with the EXACT inverse operations in REVERSE order (SFO⁻¹ → CFO⁻¹),
keyed on the per-row datasets the S5 writer stored for exactly this
purpose (HANDOVER_S5 §5 — "صحّح منهم قبل تقدير القناة"):

- ``sfo_drift_samples`` = δ_m = ε·t_m·fs → inverse frequency-domain ramp
  e^(+j2π·δ_m·k/N) per row (``apply_sfo`` used e^(−j...)); fractional ramps
  only — ``integer roll`` stays FORBIDDEN (the S4 handover rule).
- ``cfo_applied_hz``    = Δf per row     → r[m,n]·e^(−j2πΔf(t_m + n/fs)).
  ``phase0`` (0.3 rad in realism.yaml) is deliberately NOT a stored
  dataset: it is one CONSTANT common phase, invisible to every differential
  quantity downstream (Doppler slope, row-to-row phase, |Ĥ|). A wire-side
  receiver cannot know it — the estimator carries the residual as part of
  the channel's absolute phase, and NMSE is judged phase-aligned
  (``channel_est.nmse_aligned_db`` documents this nuisance explicitly).

Plan law (p.29, pinned by tests): CFO correction MUST precede any Doppler
derivation. The un-corrected slow-time phase rotates at fd + Δf, so the
Doppler read off the DC pilot is biased by exactly Δf — the tests measure
that bias before/after sync.

Correction quality is judged with the SAME wire-side estimators S5 used
(``estimate_cfo_hz`` / ``estimate_sfo_ppm``) — residuals before/after sync
give an apples-to-apples gate, never a self-congratulating one.
"""

from __future__ import annotations

import numpy as np


def correct_sfo(
    rows: np.ndarray,
    drift_samples: np.ndarray,
    chunk_rows: int = 512,
) -> np.ndarray:
    """Undo the S5 SFO impairment: inverse per-row fractional delay ramp.

    ``apply_sfo`` multiplied each row's spectrum by e^(−j2π·δ_m·k/N) with
    δ_m = ε·t_m·fs samples; this multiplies by the conjugate ramp
    e^(+j2π·δ_m·k/N). ``drift_samples`` is the record's stored
    ``sfo_drift_samples`` dataset (per row). A zero drift returns the
    record bit-identical (same convention as ``apply_sfo``).
    """
    out = np.array(rows, dtype=np.complex128, copy=True)
    delta = np.asarray(drift_samples, dtype=float)[: out.shape[0]]
    if delta.size != out.shape[0]:
        raise ValueError("drift_samples must carry one value per row")
    n_fft = out.shape[1]
    if float(np.max(np.abs(delta))) == 0.0:
        return out
    k = np.arange(n_fft, dtype=float)
    for r0 in range(0, out.shape[0], chunk_rows):
        r1 = min(r0 + chunk_rows, out.shape[0])
        spec = np.fft.fft(out[r0:r1], axis=1)
        ramp = np.exp(+1j * 2.0 * np.pi * np.outer(delta[r0:r1], k) / n_fft)
        out[r0:r1] = np.fft.ifft(spec * ramp, axis=1)
    return out


def correct_cfo(
    rows: np.ndarray,
    t_sec: np.ndarray,
    cfo_applied_hz: np.ndarray | float,
    fs_hz: float,
    phase0_rad: float = 0.0,
    chunk_rows: int = 1024,
) -> np.ndarray:
    """Undo the S5 CFO impairment: r[m,n]·e^(−j(2πΔf_m(t_m + n/fs) + φ̂0)).

    ``cfo_applied_hz`` is the record's stored per-row dataset (a constant
    per experiment, plan p.28 — accepted here as a vector or a scalar).
    ``phase0_rad`` defaults to 0: the record-level receiver does not know
    the config's φ0 (it is not a stored dataset) — pass it only for exact
    round-trip tests of the inverse math.
    """
    out = np.array(rows, dtype=np.complex128, copy=True)
    t = np.asarray(t_sec, dtype=float)[: out.shape[0]]
    df = np.asarray(cfo_applied_hz, dtype=float)
    if df.ndim == 0:
        df = np.full(out.shape[0], float(df))
    df = df[: out.shape[0]]
    if t.size != out.shape[0] or df.size != out.shape[0]:
        raise ValueError("t_sec and cfo_applied_hz must carry one value per row")
    fs, phi0 = float(fs_hz), float(phase0_rad)
    n_fft = out.shape[1]
    n_fast = np.arange(n_fft, dtype=float) / fs          # within-row sample time
    for r0 in range(0, out.shape[0], chunk_rows):
        r1 = min(r0 + chunk_rows, out.shape[0])
        slow_phase = 2.0 * np.pi * df[r0:r1] * t[r0:r1] + phi0          # (chunk,)
        fast_phase = 2.0 * np.pi * np.outer(df[r0:r1], n_fast)          # (chunk, n_fft)
        out[r0:r1] *= np.exp(-1j * (slow_phase[:, None] + fast_phase))
    return out


def sync_record(
    rows: np.ndarray,
    t_sec: np.ndarray,
    cfo_applied_hz: np.ndarray | float,
    sfo_drift_samples: np.ndarray,
    fs_hz: float,
    phase0_rad: float = 0.0,
) -> np.ndarray:
    """Full S6 sync pass: SFO⁻¹ → CFO⁻¹ (the reverse of S5's apply order).

    Impairments compose the way the front end applied them (IQ → CFO → SFO),
    so the inverse must peel them off back-to-front. The IQ imbalance (β) is
    NOT undone here — it is a front-end gain, not a clock error; its image
    term rides through channel estimation at |β/α|² ≈ −26 dB and is
    documented as an S6 limitation.
    """
    rows = correct_sfo(rows, sfo_drift_samples)
    return correct_cfo(rows, t_sec, cfo_applied_hz, fs_hz, phase0_rad)


def timing_delay_samples(
    rows: np.ndarray,
    beacon_time: np.ndarray,
) -> np.ndarray:
    """Timing per row — the plan's S6 equation (p.13): n̂₀ = argmax|Σ r·s*|.

    The matched-filter delay via circular FFT correlation, with parabolic
    peak refinement (the S4/S5 estimator family — integer-argmax resolution
    is far too coarse for sub-sample bistatic delays). ``beacon_time`` is
    the TIME-domain beacon (``ifft(ifftshift(grid))·√N`` — exactly what
    ``pipeline.py`` builds), NOT the grid. Returns the per-row fractional
    delay in SAMPLES on the circular branch [0, N); fold with
    ``channel_est`` conventions when comparing against a signed key.

    NOTE (record mapping): the S4 record rows are already beacon-aligned
    CP-less snapshots — the delay τ lives INSIDE each row as a circular
    shift, so this estimator IS the "Remove CP → FFT + timing" task of the
    plan for this dataset (CP removal is a documented no-op here).
    """
    rows = np.atleast_2d(np.asarray(rows, dtype=np.complex128))
    b_spec = np.conj(np.fft.fft(np.asarray(beacon_time, dtype=np.complex128)))
    corr = np.abs(np.fft.ifft(np.fft.fft(rows, axis=1) * b_spec[None, :], axis=1))
    n = corr.shape[1]
    peaks = np.argmax(corr, axis=1)
    out = np.empty(rows.shape[0], dtype=float)
    for m, p in enumerate(peaks):
        y0, y1, y2 = corr[m, (p - 1) % n], corr[m, p], corr[m, (p + 1) % n]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-30 else 0.0
        out[m] = float(p + delta)
    return out
