"""S5 Level 3 — clutter: ground reflections & urban buildings, plus suppression.

Clutter model (bistatic, delay-domain, on the same fractional-delay law as
the S4 target echo) — two components:

    discrete patches : strong point scatterers ("buildings"): Rayleigh
                amplitudes, delays in [delay_min, delay_max]; static (fD=0)
                or slow movers (fD in ±[moving_doppler_hz]).
    continuum   : ONE weak waveform-shaped echo per range bin across the
                whole clutter band — the ground-reflection pedestal. This
                is what actually hides a weak target: every continuum cell
                gets the SAME matched-filter gain as the target, so the MF
                output shows a flat pedestal across the band (white noise
                cannot — the MF coherent gain beats it by ~50 dB).
                fD drawn in ±doppler_width_hz (vegetation/wave spread).

Power budget: P_clutter = 10^(SCR_db/10)·P_target, split
(1 − diffuse_fraction) discrete / diffuse_fraction continuum.

The clutter band [delay_min_us, delay_max_us] MUST cover the target's
bistatic delay bin — that overlap is the acceptance behavior "weak targets
disappear when clutter is stronger" (plan S5). Delay bins live on the
BISTATIC map — ``cτ/2`` stays forbidden.

Suppression = Doppler-domain notch on the slow-time axis: FFT over rows per
range bin, zero |f_slow| ≤ notch_hz, inverse FFT. Every clutter component
sits inside the notch (|fD| ≤ width < notch); the target's Doppler is far
outside and survives. The interference factor is the plan law:
IF_dB = 10·log10(P_before/P_after) at the target bin.

Determinism: patches are drawn from ``default_rng(seed)`` once; the same
scene seed reproduces the same clutter bit-for-bit.
"""

from __future__ import annotations

import numpy as np


def _unit_power(patches: list[dict]) -> list[dict]:
    """Normalize a patch list to unit total power, in place."""
    total = float(sum(p["amp"] ** 2 for p in patches))
    if total > 0:
        for p in patches:
            p["amp"] /= np.sqrt(total)
    return patches


def generate_clutter(spec: dict, seed: int, fs_hz: float) -> tuple[list[dict], list[dict]]:
    """Draw the deterministic clutter from the S5 config block.

    Returns ``(discrete, continuum)`` — two patch lists, each normalized to
    unit total power; the pipeline scales them with their power shares.
    """
    rng = np.random.default_rng(int(seed))
    n_static = int(spec["n_static"])
    n_moving = int(spec["n_moving"])
    shape = str(spec.get("amplitude_shape", "rayleigh"))
    lo_us = float(spec["delay_min_us"])
    hi_us = float(spec["delay_max_us"])
    fd_lo, fd_hi = float(spec["moving_doppler_hz"][0]), float(spec["moving_doppler_hz"][1])
    width = float(spec["doppler_width_hz"])

    def _amps(n: int) -> np.ndarray:
        if shape == "rayleigh":
            return rng.rayleigh(scale=1.0, size=n)
        return rng.uniform(0.5, 1.5, size=n)

    # ---- discrete strong scatterers -------------------------------------
    delays_us = rng.uniform(lo_us, hi_us, n_static + n_moving)
    amps = _amps(n_static + n_moving)
    phases = rng.uniform(-np.pi, np.pi, n_static + n_moving)
    fd_moving = rng.uniform(fd_lo, fd_hi, n_moving)

    discrete: list[dict] = []
    for i in range(n_static):
        discrete.append({"tau_s": delays_us[i] * 1e-6, "amp": float(amps[i]),
                         "phase": float(phases[i]), "fd_hz": 0.0, "kind": "static"})
    for i in range(n_moving):
        discrete.append({"tau_s": delays_us[n_static + i] * 1e-6,
                         "amp": float(amps[n_static + i]),
                         "phase": float(phases[n_static + i]),
                         "fd_hz": float(fd_moving[i]), "kind": "moving"})
    _unit_power(discrete)

    # ---- continuum: one weak waveform-shaped echo per range bin ---------
    b_lo = int(np.ceil(lo_us * 1e-6 * fs_hz))
    b_hi = int(np.floor(hi_us * 1e-6 * fs_hz))
    if b_hi < b_lo:
        raise ValueError("clutter delay band is empty at this sample rate")
    amps_c = _amps(b_hi - b_lo + 1)
    phases_c = rng.uniform(-np.pi, np.pi, b_hi - b_lo + 1)
    fd_c = rng.uniform(-width, width, b_hi - b_lo + 1)

    continuum: list[dict] = []
    for j, b in enumerate(range(b_lo, b_hi + 1)):
        continuum.append({"tau_s": (b + 0.5) / fs_hz, "amp": float(amps_c[j]),
                          "phase": float(phases_c[j]), "fd_hz": float(fd_c[j]),
                          "kind": "continuum"})
    _unit_power(continuum)

    return discrete, continuum


def clutter_power_for_target(p_target_power: float, scr_db: float) -> float:
    """P_clutter = 10^(SCR/10) · P_target — the config's strength knob."""
    return float(p_target_power) * 10.0 ** (float(scr_db) / 10.0)


def synth_clutter_rows(
    clutter: list[dict],
    beacon_grid: np.ndarray,
    t_sec: np.ndarray,
    scs_khz: float,
    total_power: float,
    fs_hz: float | None = None,
    chunk_rows: int = 512,
) -> np.ndarray:
    """Superpose clutter patches onto the beacon — same law as the echo.

    A patch at delay τ with Doppler fD contributes, in the centered
    frequency domain, X(f)·e^(−j2π(f+fD)·τ)·e^(+j2πfD·t_m) → the time-domain
    echo sits at sample τ·fs and its carrier phase advances at fD. Each
    patch is built ONCE (delay + static Doppler phase), then rotated per row
    by its slow-time phase — cheap and exact.

    ``total_power`` scales the whole patch set to the configured strength.
    """
    n_fft = beacon_grid.shape[0]
    delta_f = float(scs_khz) * 1e3
    f_k = (np.arange(n_fft) - n_fft / 2.0) * delta_f
    fs = float(fs_hz) if fs_hz is not None else n_fft * delta_f  # beacon-OFDM rate
    n_time = int(np.asarray(t_sec).size)

    scale = np.sqrt(total_power)
    base = np.zeros((len(clutter), n_fft), dtype=np.complex128)
    fd = np.zeros(len(clutter), dtype=float)
    for i, p in enumerate(clutter):
        tau = float(p["tau_s"])
        fdp = float(p["fd_hz"])
        base[i] = (np.fft.ifft(np.fft.ifftshift(
            beacon_grid * np.exp(-1j * 2.0 * np.pi * (f_k + fdp) * tau)
        )) * np.sqrt(n_fft) * float(p["amp"]) * np.exp(1j * float(p["phase"])))
        fd[i] = fdp

    out = np.empty((n_time, n_fft), dtype=np.complex128)
    t = np.asarray(t_sec, dtype=float)
    for r0 in range(0, n_time, chunk_rows):
        r1 = min(r0 + chunk_rows, n_time)
        slow = np.exp(1j * 2.0 * np.pi * np.outer(fd, t[r0:r1]))     # (n_patches, chunk)
        out[r0:r1] = (slow.T @ base) * scale
    return out


def suppress_clutter(rows: np.ndarray, notch_hz: float, dt_sec: float) -> np.ndarray:
    """Slow-time Doppler notch: zero the |f_slow| ≤ notch_hz bins per range bin.

    A rectangular notch on the slow-time DFT axis (per range bin). The notch
    is symmetric — receiver-stationary clutter has zero Doppler, and the
    continuum spread stays inside it; the moving target's Doppler is far
    outside (choose the IF window where |fd_target| is large — the classic
    blind-speed caveat, documented in the pipeline).
    """
    x = np.asarray(rows, dtype=np.complex128)
    f_slow = np.fft.fftfreq(x.shape[0], d=float(dt_sec))
    keep = np.abs(f_slow) > float(notch_hz)
    spec = np.fft.fft(x, axis=0)
    spec[~keep, :] = 0.0
    return np.fft.ifft(spec, axis=0)
