"""S9 — Micro-Doppler / STFT (SIM-05).

Clean-room implementation for EchoEye (no code copied from any prototype).

Physics locked in the contracts:
- slow-time grid: fs_slow = 1000 Hz (dt = 1 ms)  → Doppler Nyquist ±500 Hz
- f_BPF = N_blades × RPM / 60 (read from scene.yaml targets[0].rotor)
  = 2 × 6000 / 60 = 200 Hz — harmonics 1× (200) and 2× (400) are inside the
  ±500 Hz window; 3× (600) aliases (documented design constraint).
- official target Doppler: +182.5 Hz (median of the S4/S6 answer key)

STFT convention: Hann window, nperseg/overlap in SAMPLES of the slow-time
grid, S = |STFT|² per frame, t = window CENTER (scipy convention). The
resolution trade-off (Δf = fs/nperseg vs window duration) applies equally to
every comparison — same params, same block, or the ablation is not fair.
"""

from __future__ import annotations

import numpy as np

# Constants pinned to the contracts (scene.yaml / nr_config.yaml derived).
FS_SLOW = 1000.0          # Hz — slow-time sampling rate (dt = 1 ms, S2 contract)
F_BPF = 200.0             # Hz — N_blades(2) × RPM(6000) / 60 (scene.yaml rotor)
WINDOW = "hann"


def _window(name: str | None, n: int) -> np.ndarray:
    if name is None or name == "none":
        return np.ones(n)
    if name == "hann":
        return np.hanning(n)
    raise ValueError(f"unsupported window {name!r} (use 'hann' or 'none')")


def spectrogram(
    x: np.ndarray,
    fs_slow: float = FS_SLOW,
    nperseg: int = 256,
    overlap: int = 128,
    window: str | None = WINDOW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """STFT power spectrogram S = |STFT|² of the complex slow-time series.

    Returns (f_axis Hz, t_axis s, S) with S shape (n_freq, n_frames).
    Hann window (default), frames advance by (nperseg - overlap) samples,
    t = center of each window (scipy convention).
    """
    x = np.asarray(x, dtype=np.complex128)
    if overlap < 0:
        raise ValueError("overlap must be >= 0 (negative overlap creates silent gaps)")
    if overlap >= nperseg:
        raise ValueError("overlap must be smaller than nperseg")
    step = nperseg - overlap
    if len(x) < nperseg:
        raise ValueError(f"signal shorter than nperseg ({len(x)} < {nperseg})")

    win = _window(window, nperseg)
    n_frames = 1 + (len(x) - nperseg) // step
    S = np.empty((nperseg, n_frames), dtype=float)
    for i in range(n_frames):
        seg = x[i * step: i * step + nperseg] * win
        S[:, i] = np.abs(np.fft.fftshift(np.fft.fft(seg))) ** 2

    f = np.fft.fftshift(np.fft.fftfreq(nperseg, d=1.0 / fs_slow))
    t = (np.arange(n_frames) * step + nperseg / 2) / fs_slow
    return f, t, S


def _normalize(S: np.ndarray) -> np.ndarray:
    """Time-averaged, normalized spectrum (sums to 1) — the feature basis."""
    p = S.mean(axis=1)
    total = p.sum()
    if total <= 0:
        raise ValueError("empty spectrum")
    return p / total


def spectral_centroid(f: np.ndarray, S: np.ndarray) -> float:
    """Weighted mean frequency (the 'balance point' of the energy)."""
    p = _normalize(S)
    return float(np.sum(f * p))


def spectral_bandwidth(f: np.ndarray, S: np.ndarray) -> float:
    """Spread around the centroid (std-dev of the normalized spectrum)."""
    p = _normalize(S)
    c = np.sum(f * p)
    return float(np.sqrt(np.sum((f - c) ** 2 * p)))


def spectral_entropy(S: np.ndarray) -> float:
    """Normalized entropy of the averaged spectrum (0 = structured, 1 = chaos)."""
    p = _normalize(S)
    p = p[p > 0]
    e = float(-np.sum(p * np.log(p)) / np.log(len(p)))
    return e


def synth_rotor(
    f_doppler_hz: float,
    f_bpf_hz: float = F_BPF,
    fs_slow: float = FS_SLOW,
    n_samples: int = 2000,
    harmonics: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """Phase 1 toy rotor: carrier fD + sidebands at fD ± k·f_BPF.

    Phase 2 uses the physical blade-scatterer model in
    ``echoeye.microdoppler.rotor``. This function is kept only for the
    Phase 1 regression/ablation and must not be described as physical.

    Sideband amplitude decays as 0.5/k (BPF lines weaker than the carrier —
    the physics that keeps the carrier dominant in argmax); additive noise
    seeded from the contract seed. Used for the rotor/no-rotor ablation.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs_slow
    sig = np.exp(2j * np.pi * f_doppler_hz * t)
    for k in range(1, harmonics + 1):
        amp = 0.5 / k
        for side in (+1.0, -1.0):
            f_sb = f_doppler_hz + side * k * f_bpf_hz
            if abs(f_sb) <= fs_slow / 2:      # inside the ±500 Hz window
                sig = sig + amp * np.exp(2j * np.pi * f_sb * t)
    sig += (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)) * 0.05
    return sig / np.sqrt(np.mean(np.abs(sig) ** 2))


def synth_no_rotor(
    f_doppler_hz: float,
    fs_slow: float = FS_SLOW,
    n_samples: int = 2000,
    seed: int = 42,
) -> np.ndarray:
    """Synthetic baseline: carrier at fD only (same noise, no sidebands)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs_slow
    sig = np.exp(2j * np.pi * f_doppler_hz * t)
    sig += (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)) * 0.05
    return sig / np.sqrt(np.mean(np.abs(sig) ** 2))
