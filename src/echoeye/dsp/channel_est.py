"""S6 — DSP 2/2: pilot-based channel estimation Ĥ and the NMSE gate.

The SRS beacon (symbol 13, comb-2, 1632 pilots — the S3 contract) is the
only active symbol of the delivered waveform, and each echo row IS one
beacon-symbol channel snapshot (the S4 record mapping). Per row:

    R[m, p] = Ĥ[m, p]·X[p]        X = beacon grid at the pilot bins
    Ĥ[m, p] = R[m, p] / X[p]      (the LS pilot estimate — no averaging,
                                   every pilot carries its own snapshot)

The oracle channel against which NMSE is judged is rebuilt from the answer
key the record itself carries — the very numbers ``synth_echo_row``
consumed (the oracle philosophy: the estimator never reads them, the TEST
does):

    Ĥ_or[m, p] = α_m·e^(+j·φ_m)·e^(−j2π·f_p·τ_m),
    f_p = (bin_p − N/2)·Δf        (the fractional-delay ramp)

NMSE — the S6 acceptance metric (GUIDE map: "NMSE + Pfa مقاسة بتجارب"):

    NMSE_dB = 10·log10( Σ|Ĥ_est − Ĥ_ref|² / Σ|Ĥ_ref|² )

``nmse_aligned_db`` first fits ONE complex scalar c = ⟨est, ref⟩/‖ref‖² and
judges ‖est − c·ref‖ — this removes the UNKNOWABLE absolute phase/gain
nuisance (the CFO φ0 documented in ``sync.py``; a bistatic channel's
absolute phase is arbitrary on the wire anyway) while keeping every
per-bin shape error (the delay ramp, the Doppler-driven row rotation,
noise). The no-sync failure test pins WHY one scalar is the right amount:
a time-VARYING phase error cannot be absorbed by a constant.

Expected physics — the acceptance windows:
- L0 (parent SNR ≈ 19 dB)  → NMSE ≈ −19 dB → gate ≤ −15 dB
- L1 (SNR = L0 − NF ≈ 14 dB) → NMSE ≈ −14 dB → gate ≤ −10 dB
- L2 AFTER sync ≈ L1 (CFO/SFO rotate/delay; no power change) → ≤ −10 dB
  (plus the IQ image term at |β/α|² ≈ −26 dB — negligible)
- L2 WITHOUT sync: the slow-time rotation (−300 Hz → ≈ 0.3 turn/row)
  decorrelates the rows → NMSE ≈ 0 dB → fails the gate. That is the plan
  law "CFO before Doppler/everything" (p.29) enforced by measurement.
"""

from __future__ import annotations

import numpy as np


def demod_rows(rows: np.ndarray) -> np.ndarray:
    """OFDM demodulation of beacon-symbol rows → the centered spectrum.

    Matches ``waveform.ofdm_demodulate`` per-symbol convention:
    fftshift(FFT(row)/√N). The √N cancels in the R/X pilot ratio — it is
    kept so the output IS the resource grid's companion (same units).
    """
    rows = np.atleast_2d(np.asarray(rows, dtype=np.complex128))
    n_fft = rows.shape[1]
    return np.fft.fftshift(np.fft.fft(rows, axis=1) / np.sqrt(n_fft), axes=1)


def pilot_frequencies(pilot_bins: np.ndarray, n_fft: int, scs_khz: float) -> np.ndarray:
    """Physical subcarrier frequencies f_p = (bin − N/2)·Δf (centered grid)."""
    return (np.asarray(pilot_bins, dtype=float) - int(n_fft) / 2.0) * (float(scs_khz) * 1e3)


def estimate_channel_pilots(
    rows: np.ndarray,
    beacon_grid: np.ndarray,
    pilot_bins: np.ndarray,
) -> np.ndarray:
    """LS pilot channel estimate Ĥ[m, p] = R[m, p]/X[p] — (n_rows, n_pilots).

    ``beacon_grid`` is the centered beacon symbol (the S3 contract's
    ``srs_grid.npy[13]``); ``pilot_bins`` the SRS pilot subcarrier indices
    (``srs_pilot_positions.npy`` column 1). Zero-pilot bins are rejected up
    front (the beacon is unit-modulus on every pilot, but an empty grid
    must fail loudly, never divide by zero).
    """
    spec = demod_rows(rows)
    bins = np.asarray(pilot_bins, dtype=int)
    x = np.asarray(beacon_grid, dtype=np.complex128)[bins]
    if np.any(np.abs(x) == 0.0):
        raise ValueError("beacon grid is empty on a requested pilot bin")
    return spec[:, bins] / x[None, :]


def oracle_channel(
    tau_s: np.ndarray,
    alpha_mag: np.ndarray,
    alpha_phase_rad: np.ndarray,
    pilot_bins: np.ndarray,
    n_fft: int,
    scs_khz: float,
) -> np.ndarray:
    """Rebuild Ĥ from the answer key: α_m·e^(jφ_m)·e^(−j2π·f_p·τ_m).

    Exactly the ``synth_echo_row`` model, evaluated at the pilot bins —
    the same ramp the synthesizer applied, never an approximation of it.
    """
    f_p = pilot_frequencies(pilot_bins, n_fft, scs_khz)
    alpha = np.asarray(alpha_mag, dtype=float)[:, None] * np.exp(
        1j * np.asarray(alpha_phase_rad, dtype=float)[:, None])
    ramp = np.exp(-1j * 2.0 * np.pi * f_p[None, :]
                  * np.asarray(tau_s, dtype=float)[:, None])
    return alpha * ramp


def nmse_db(est: np.ndarray, ref: np.ndarray) -> float:
    """Raw NMSE: 10·log10(‖est − ref‖²/‖ref‖²) over ALL supplied elements."""
    est = np.asarray(est, dtype=np.complex128).ravel()
    ref = np.asarray(ref, dtype=np.complex128).ravel()
    if est.shape != ref.shape:
        raise ValueError("est and ref must have the same shape")
    p_ref = float(np.sum(np.abs(ref) ** 2))
    if p_ref <= 0.0:
        raise ValueError("reference channel is empty")
    p_err = float(np.sum(np.abs(est - ref) ** 2))
    if p_err == 0.0:
        return float("-inf")
    return float(10.0 * np.log10(p_err / p_ref))


def phase_align_gain(est: np.ndarray, ref: np.ndarray) -> complex:
    """The ONE complex scalar c minimizing ‖est − c·ref‖ (LS alignment).

    c = ⟨est, ref⟩/‖ref‖² with ⟨a, b⟩ = Σ conj(b)·a. Absorbs the constant
    common phase (CFO φ0) and any absolute gain — the nuisances a wire-side
    receiver cannot know — and nothing else.
    """
    est = np.asarray(est, dtype=np.complex128).ravel()
    ref = np.asarray(ref, dtype=np.complex128).ravel()
    if est.shape != ref.shape:
        raise ValueError("est and ref must have the same shape")
    p_ref = float(np.sum(np.abs(ref) ** 2))
    if p_ref <= 0.0:
        raise ValueError("reference channel is empty")
    return complex(np.sum(np.conj(ref) * est) / p_ref)


def nmse_aligned_db(est: np.ndarray, ref: np.ndarray) -> float:
    """Phase-aligned NMSE: error vs the LS-fit scalar, normalized by ‖ref‖².

    THE S6 gate metric. The error is taken against ``c·ref`` (the aligned
    reference) but the NORMALIZER stays the ORIGINAL ‖ref‖² — scaling the
    reference into the denominator would divide by |c|² and explode for
    decorrelated records (a real bug this function once carried: an
    un-corrected L2 read +64 dB instead of the physical ≈ +5 dB). Equal to
    the raw NMSE when the absolute phase is already right (L0/L1) —
    alignment can only remove a constant, never a per-row/per-bin error.
    """
    est = np.asarray(est, dtype=np.complex128).ravel()
    ref = np.asarray(ref, dtype=np.complex128).ravel()
    if est.shape != ref.shape:
        raise ValueError("est and ref must have the same shape")
    p_ref = float(np.sum(np.abs(ref) ** 2))
    if p_ref <= 0.0:
        raise ValueError("reference channel is empty")
    c = phase_align_gain(est, ref)
    p_err = float(np.sum(np.abs(est - c * ref) ** 2))
    if p_err == 0.0:
        return float("-inf")
    return float(10.0 * np.log10(p_err / p_ref))


def delay_from_phase_slope(Ĥ: np.ndarray, f_pilots: np.ndarray) -> np.ndarray:
    """Per-row delay τ̂ from the LS slope of the pilot phase vs frequency.

    The channel phase is −2π·f·τ (the fractional-delay ramp) plus a
    per-row constant. The RAW principal phase is a sawtooth (the ramp
    sweeps ±2π·49 MHz·τ ≈ ±46 rad at τ ≈ 0.15 µs) — unwrap along the
    FREQUENCY axis first: adjacent comb-2 pilots are 60 kHz apart, so the
    step 2π·60 kHz·τ ≪ π for every physical τ ≪ 8.3 µs and the unwrap is
    exact. The per-row constant is the unknown common phase — the slope is
    differential and never sees it.
    """
    Ĥ = np.atleast_2d(np.asarray(Ĥ, dtype=np.complex128))
    f = np.asarray(f_pilots, dtype=float)
    phase = np.unwrap(np.angle(Ĥ), axis=1)                # (n_rows, n_pilots)
    slope = np.polyfit(f, phase.T, 1)[0]                  # rad per Hz, per row
    return slope / (-2.0 * np.pi)                         # τ̂ (s) per row


def fit_channel_model(
    Ĥ: np.ndarray, f_pilots: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row parametric fit Ĥ ≈ α·e^(−j2πf·τ) — the gate-passing estimator.

    Two wire-side steps, no oracle inputs: τ̂ from the unwrapped phase
    slope (``delay_from_phase_slope`` — noise already averaged over the
    1632 pilots), then a coherent de-ramp average for α̂. WHY it exists:
    the plan's DoD gate is ``NMSE < 0.01 on L0`` (PLAN_COMPLETE p.5/p.13),
    while the snapshot LS estimate (the plan's baseline equation) has the
    hard physical floor NMSE = 1/SNR ≈ 0.0126 at the parent's 19 dB —
    MEASURED here at −19.00 dB, i.e. the gate is unreachable by ANY
    single-snapshot estimator. The channel's true structure is a single
    tap (the S4 synthesis law), so integrating the pilot noise coherently
    is legitimate estimation, not oracle leakage — and it needs no
    covariance, unlike the LMMSE alternative the plan discusses.

    Returns ``(alpha_hat, tau_hat_s)`` per row.
    """
    Ĥ = np.atleast_2d(np.asarray(Ĥ, dtype=np.complex128))
    f = np.asarray(f_pilots, dtype=float)
    tau = delay_from_phase_slope(Ĥ, f)
    deramp = Ĥ * np.exp(+1j * 2.0 * np.pi * f[None, :] * tau[:, None])
    alpha = deramp.mean(axis=1)
    return alpha, tau


def channel_estimate_model(
    rows: np.ndarray,
    beacon_grid: np.ndarray,
    pilot_bins: np.ndarray,
    n_fft: int,
    scs_khz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The parametric channel estimate Ĥ_model[k,l] = α̂_l·e^(−j2πf_k·τ̂_l).

    ``estimate_channel_pilots`` (the plan's LS baseline) →
    ``fit_channel_model`` → reconstruction at the pilot bins. Returns
    ``(Ĥ_model, alpha_hat, tau_hat_s)`` — Ĥ_model is (n_rows, n_pilots),
    the H(f, t) block E09 asks S6 to hand to S7.
    """
    Ĥ_ls = estimate_channel_pilots(rows, beacon_grid, pilot_bins)
    f = pilot_frequencies(pilot_bins, n_fft, scs_khz)
    alpha, tau = fit_channel_model(Ĥ_ls, f)
    Ĥ_model = alpha[:, None] * np.exp(-1j * 2.0 * np.pi * f[None, :] * tau[:, None])
    return Ĥ_model, alpha, tau


def doppler_from_phase(h: np.ndarray, t_sec: np.ndarray) -> float:
    """Slow-time Doppler (Hz) from the unwrapped phase slope of one pilot.

    At the DC pilot (f_p = 0, occupied by the comb-2 offset-0 beacon) the
    channel phase rate IS the Doppler: d/dt(−2π·fc·τ) = 2π·f_D by the
    synthesis law. Valid on a DENSE consecutive window where
    |f_D + Δf_uncorrected| < fs_slow/2 = 500 Hz — the documented slow-time
    Nyquist constraint (unwrap is exact inside it). Before CFO correction
    the slope reads f_D + Δf — the exact bias the plan law p.29 forbids.
    """
    h = np.asarray(h, dtype=np.complex128).ravel()
    t = np.asarray(t_sec, dtype=float).ravel()
    if h.size != t.size or h.size < 3:
        raise ValueError("doppler_from_phase needs ≥3 dense (h, t) pairs")
    phase = np.unwrap(np.angle(h))
    slope = np.polyfit(t - t[0], phase, 1)[0]             # rad per second
    return float(slope / (2.0 * np.pi))
