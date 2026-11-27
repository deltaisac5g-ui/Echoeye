"""S9 — features + AI evidence contract (SIM-05 deliverable).

build_features() extracts the three plan features (centroid / bandwidth /
entropy) plus the contract fields, saves the spectrogram .npy, and returns
the row. write_features_parquet() writes the contract file via pyarrow.

Domain gap (mandatory note, ships with every artifact): the synthetic
5G-NR rotor signature is NOT equivalent to real micro-UAV datasets
(e.g., KTH — 77 GHz FMCW). Same physics, different radar — documented
on every result, never claimed equivalent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from echoeye.microdoppler.stft import (
    F_BPF,
    FS_SLOW,
    spectral_bandwidth,
    spectral_centroid,
    spectral_entropy,
)

DOMAIN_GAP_NOTE = (
    "Domain gap: features are computed from a synthetic 5G-NR rotor model "
    "(fc 3.75 GHz, fs_slow 1000 Hz, f_BPF from scene.yaml). Real micro-UAV "
    "datasets (e.g., KTH) use 77 GHz FMCW — same physics, different radar. "
    "Never claim equivalence; KTH training is post-simulation-gate only."
)

SOURCE_DATASET = "synthetic_5g_nr"

# Explicit label groups — never substring matching. The Phase 1 demo used
# `"rotor" in label`, which also matches "no_rotor" and silently put the
# baseline in the training split.
SYNTHETIC_LABELS = frozenset({"rotor", "no_rotor"})


def split_for_label(label: str) -> str:
    """Train/test split for the S9 evidence rows (explicit label groups)."""
    return "train" if label in SYNTHETIC_LABELS else "test"


def recording_for_label(label: str) -> str:
    """Recording provenance: synthetic rows are not `iq_L2`."""
    return "synth" if label in SYNTHETIC_LABELS else "iq_L2"


def build_features(
    S: np.ndarray,
    f_axis: np.ndarray,
    sample_id: str,
    recording_id: str,
    label: str,
    split: str,
    out_dir: str | Path,
    nperseg: int = 256,
    overlap: int = 128,
    fc_hz: float = 3.75e9,
    flight_id: str = "S-0001",
    quality: str = "OK",
    fs_slow: float = FS_SLOW,
    f_bpf_hz: float = F_BPF,
    rotor_blades: int | None = None,
    rotor_rpm: float | None = None,
    blade_radius_m: float | None = None,
    pitch_deg: float | None = None,
    window: str = "hann",
) -> dict:
    """Extract features, save the spectrogram .npy, and return the contract row.

    Phase 2 adds the actual ``fs_slow`` (never a hard-coded constant), the
    rotor BPF, the blade radius/pitch, and the STFT window so the AI track can
    reconstruct how every number was produced.
    """
    out = Path(out_dir)
    spec_dir = out / "spectrograms"
    spec_dir.mkdir(parents=True, exist_ok=True)

    centroid = spectral_centroid(f_axis, S)
    bandwidth = spectral_bandwidth(f_axis, S)
    entropy = spectral_entropy(S)

    spec_name = f"spec_{sample_id}.npy"
    np.save(spec_dir / spec_name, S.astype(np.float32))

    return {
        "sample_id": sample_id,
        "source_dataset": SOURCE_DATASET,
        "recording_id": recording_id,
        "flight_id": flight_id,
        "radar_type": SOURCE_DATASET,
        "fc_hz": float(fc_hz),
        "nperseg": int(nperseg),
        "overlap": int(overlap),
        "fs_slow": float(fs_slow),
        "f_bpf_hz": float(f_bpf_hz),
        "rotor_blades": None if rotor_blades is None else int(rotor_blades),
        "rotor_rpm": None if rotor_rpm is None else float(rotor_rpm),
        "blade_radius_m": None if blade_radius_m is None else float(blade_radius_m),
        "pitch_deg": None if pitch_deg is None else float(pitch_deg),
        "window": str(window),
        "feature_path": f"spectrograms/{spec_name}",
        "label": label,
        "quality": quality,
        "split": split,
        "centroid_hz": round(centroid, 3),
        "bandwidth_hz": round(bandwidth, 3),
        "entropy": round(entropy, 4),
        "domain_gap_note": DOMAIN_GAP_NOTE,
    }


def write_features_parquet(rows: list[dict], path: str | Path) -> Path:
    """Write the AI evidence contract file (pyarrow-backed parquet)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("no feature rows — refusing to write an empty contract file")
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return path
