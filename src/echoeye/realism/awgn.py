"""S5 Level 1 — thermal noise from the receiver Noise Figure.

The S4 record already carries channel noise calibrated to the scene SNR
(``link.make_noise``). Level 1 adds what the RECEIVER adds on top: a noise
figure NF means the front-end degrades SNR by exactly NF dB, i.e. it injects

    P_extra = (F − 1) · P_noise_existing ,   F = 10^(NF/10)

so the post-Level-1 pilot SNR must read ≈ scene SNR − NF. The absolute
thermal floor is reported for the link budget as well (plan S4 equation):

    N_dBm ≈ −174 + 10·log10(B) + NF        (B = 100 MHz, NF = 5 → −89 dBm)

Determinism: the noise stream is drawn from ``default_rng(seed)`` in fixed
row-chunks, so the same scene seed reproduces the same file bit-for-bit.
"""

from __future__ import annotations

import numpy as np

K_BOLTZMANN = 1.380649e-23                     # J/K (SI fixed)
T0_KELVIN = 290.0                              # IEEE noise-reference temperature
DBM_HZ_AT_T0 = 10.0 * np.log10(K_BOLTZMANN * T0_KELVIN * 1e3)   # ≈ −173.98 dBm/Hz


def thermal_floor_dbm(bandwidth_hz: float, noise_figure_db: float,
                      temperature_k: float = T0_KELVIN) -> float:
    """N_dBm = 10·log10(k·T·B·1000) + NF — the report-material floor."""
    floor_dbm = 10.0 * np.log10(K_BOLTZMANN * float(temperature_k) * float(bandwidth_hz) * 1e3)
    return float(floor_dbm + float(noise_figure_db))


def measure_noise_power(rows: np.ndarray, empty_inband: np.ndarray) -> float:
    """Per-bin noise power probed on the in-band empty subcarriers (centered FFT).

    Comb-2 leaves every odd in-band subcarrier noise-only — a free thermal
    floor probe needing no extra capture. Median over rows keeps outliers
    (target leakage at band edges) out. Units: FFT-bin power (E|X[k]|²);
    the per-SAMPLE variance is this value divided by n_fft (white noise).
    """
    rows = np.atleast_2d(np.asarray(rows, dtype=np.complex128))
    spec = np.fft.fftshift(np.fft.fft(rows, axis=1), axes=1)
    per_row = np.mean(np.abs(spec[:, empty_inband]) ** 2, axis=1)
    return float(np.median(per_row))


def add_thermal_noise(
    echo: np.ndarray,
    noise_power_bin: float,
    noise_figure_db: float,
    seed: int,
    chunk_rows: int = 1024,
) -> np.ndarray:
    """Return echo + (F−1)·P_noise AWGN — chunked so RAM stays bounded.

    ``F − 1`` is the standard two-stage cascade: with the existing noise
    normalized to 1× kTB, the receiver contributes the excess (F−1)·kTB.
    ``noise_power_bin`` is the per-BIN probe from ``measure_noise_power``;
    the time-domain variance per sample is (F−1)·P_bin/n_fft (white noise
    spreads its power evenly across the unnormalized FFT bins).
    """
    out = np.array(echo, dtype=np.complex128, copy=True)
    factor = 10.0 ** (float(noise_figure_db) / 10.0) - 1.0
    if factor <= 0.0 or noise_power_bin <= 0.0:
        return out
    var_per_sample = factor * float(noise_power_bin) / out.shape[1]
    rng = np.random.default_rng(int(seed))
    n_rows = out.shape[0]
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        shape = (r1 - r0, out.shape[1])
        out[r0:r1] += (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) \
            * np.sqrt(var_per_sample / 2.0)
    return out
