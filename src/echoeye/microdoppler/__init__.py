"""S9 — Micro-Doppler / STFT package (SIM-05).

Scope (plan): STFT/spectrogram of the slow-time echo, the three plan
features (centroid / bandwidth / entropy), the synthetic rotor/no-rotor
ablation pair, and the AI evidence contract (features.parquet +
spectrograms/*.npy).

Governing rules:
- f_BPF reads from scene.yaml (targets[0].rotor) — never hard-coded.
- Doppler Nyquist ±500 Hz (fs_slow = 1000 Hz) — 3× f_BPF aliases; documented.
- Domain gap note ships with every artifact (synthetic 5G NR ≠ KTH 77GHz FMCW).
- Truth/labels come from independent sources — never from this package output.
"""

from echoeye.microdoppler.features import (
    DOMAIN_GAP_NOTE,
    build_features,
    write_features_parquet,
)
from echoeye.microdoppler.rotor import (
    RotorConfig,
    RotorScatterers,
    blade_pass_frequency_hz,
    blade_positions,
    config_from_scene,
    max_micro_doppler_hz,
    rotor_scatterers,
    scatterer_positions,
    scatterer_row,
    tip_velocity_mps,
)
from echoeye.microdoppler.stft import (
    F_BPF,
    FS_SLOW,
    spectrogram,
    spectral_bandwidth,
    spectral_centroid,
    spectral_entropy,
    synth_no_rotor,
    synth_rotor,
)

__all__ = (
    "DOMAIN_GAP_NOTE",
    "F_BPF",
    "FS_SLOW",
    "RotorConfig",
    "RotorScatterers",
    "blade_pass_frequency_hz",
    "blade_positions",
    "build_features",
    "config_from_scene",
    "max_micro_doppler_hz",
    "rotor_scatterers",
    "scatterer_positions",
    "scatterer_row",
    "spectral_bandwidth",
    "spectral_centroid",
    "spectral_entropy",
    "spectrogram",
    "synth_no_rotor",
    "synth_rotor",
    "tip_velocity_mps",
    "write_features_parquet",
)
