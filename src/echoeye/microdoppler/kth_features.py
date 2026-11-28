"""Phase 3 — KTH 77 GHz FMCW Doppler features (S9 / E07).

Each KTH segment is 5 range cells x 256 azimuth samples (15 ms). We Hann
taper the azimuth axis, FFT it, fftshift, and treat 10*log10(|X|^2) as the
Doppler power spectrum. Features are computed on the linear power spectrum
with the same three definitions used by the synthetic S9 contract (centroid,
bandwidth, entropy) plus peak/noise/SNR/flatness descriptors.

Scientific guardrails:
- The primary range cell is the centre cell (index 2) because the published
  segments are centred on the target. A max-power-cell variant is computed
  for the sensitivity analysis only.
- The cadence between segments is ~10 Hz and non-uniform. A stack of segment
  spectra is a *segment-sequence spectrogram*, not a continuous STFT.
- All outputs are MEASURED, PRE-GATE, and carry the 77 GHz vs 5G domain gap.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from echoeye.datasets import kth
from echoeye.microdoppler.stft import (
    spectral_bandwidth,
    spectral_centroid,
    spectral_entropy,
)

KTH_WINDOW = "hann"
KTH_NPERSEG = kth.KTH_AZIMUTH_SAMPLES  # 256
CENTER_RANGE_CELL = 2
DATA_STATUS = "MEASURED"
GATE_STATUS = "PRE_GATE_OWNER_DECISION"
OFFICIAL_E07_SIGNOFF = False
SCHEMA_VERSION = 1

CENTER_FEATURES = [
    "center_doppler_centroid_hz",
    "center_doppler_bandwidth_hz",
    "center_doppler_entropy",
    "center_peak_doppler_hz",
    "center_peak_power_db",
    "center_noise_floor_db",
    "center_snr_db",
    "center_spectral_flatness",
]
MAXPOWER_FEATURES = [name.replace("center_", "maxpower_", 1) for name in CENTER_FEATURES]

METADATA_COLUMNS = [
    "sample_id",
    "source_dataset",
    "radar_type",
    "data_status",
    "gate_status",
    "official_e07_signoff",
    "label",
    "target_class",
    "model",
    "split",
    "edge",
    "row",
    "segment_index",
    "range_m",
    "time_s",
    "fc_hz",
    "bandwidth_hz",
    "range_resolution_m",
    "prf_hz",
    "fs_slow_hz",
    "segment_duration_s",
    "window",
    "nperseg",
    "center_range_cell",
    "maxpower_range_cell",
    "spectrum_row",
    "domain_gap_note",
]

FEATURE_COLUMNS = METADATA_COLUMNS + CENTER_FEATURES + MAXPOWER_FEATURES

COLUMN_UNITS: dict[str, str] = {
    "range_m": "m",
    "time_s": "s",
    "fc_hz": "Hz",
    "bandwidth_hz": "Hz (radar FMCW bandwidth)",
    "range_resolution_m": "m",
    "prf_hz": "Hz",
    "fs_slow_hz": "Hz (256 azimuth samples / 15 ms)",
    "segment_duration_s": "s",
    "center_doppler_centroid_hz": "Hz",
    "center_doppler_bandwidth_hz": "Hz",
    "center_doppler_entropy": "dimensionless (0..1)",
    "center_peak_doppler_hz": "Hz",
    "center_peak_power_db": "dB",
    "center_noise_floor_db": "dB (median)",
    "center_snr_db": "dB (peak - median)",
    "center_spectral_flatness": "dimensionless (0..1)",
}


def _latest_doppler_axis() -> np.ndarray:
    return np.fft.fftshift(np.fft.fftfreq(KTH_NPERSEG, d=1.0 / kth.KTH_FS_SLOW_HZ))


def doppler_power_db(segment: np.ndarray, window: str = KTH_WINDOW) -> np.ndarray:
    """Doppler power (dB) for all five range cells, shape (5, 256)."""
    rd = kth.range_doppler(segment, range_center_m=0.0, window=window)
    power = np.asarray(rd.power_db, dtype=float)
    if power.shape != (kth.KTH_RANGE_CELLS, kth.KTH_AZIMUTH_SAMPLES):
        raise ValueError(f"unexpected range-Doppler shape {power.shape}")
    return power


def select_range_cell(power_db: np.ndarray, policy: str = "center") -> int:
    """Return the range-cell index for a policy.

    ``center`` — the published centre cell (index 2), the primary analysis.
    ``max_power`` — the cell with the largest total Doppler power, used only
    as a sensitivity analysis.
    """
    power_db = np.asarray(power_db)
    if power_db.shape != (kth.KTH_RANGE_CELLS, kth.KTH_AZIMUTH_SAMPLES):
        raise ValueError(f"expected (5, 256) power map, got {power_db.shape}")
    if policy == "center":
        return CENTER_RANGE_CELL
    if policy == "max_power":
        linear = np.power(10.0, power_db / 10.0)
        return int(np.argmax(np.sum(linear, axis=1)))
    raise ValueError(f"unsupported range-cell policy {policy!r}")


def _spectrum_features(
    power_db: np.ndarray,
    doppler_hz: np.ndarray,
    prefix: str,
    range_cell: int,
) -> dict[str, float]:
    power_db = np.asarray(power_db, dtype=float).ravel()
    if power_db.size != doppler_hz.size:
        raise ValueError(f"power/axis length mismatch: {power_db.size} vs {doppler_hz.size}")
    if not np.all(np.isfinite(power_db)):
        raise ValueError("non-finite Doppler spectrum")
    linear = np.power(10.0, power_db / 10.0)
    linear = np.maximum(linear, np.finfo(float).tiny)

    centroid = spectral_centroid(doppler_hz, linear[:, None])
    bandwidth = spectral_bandwidth(doppler_hz, linear[:, None])
    entropy = spectral_entropy(linear[:, None])
    peak_index = int(np.argmax(power_db))
    peak_power_db = float(power_db[peak_index])
    noise_floor_db = float(np.median(power_db))
    flatness = float(np.exp(np.mean(np.log(linear))) / np.mean(linear))

    return {
        f"{prefix}_doppler_centroid_hz": round(centroid, 3),
        f"{prefix}_doppler_bandwidth_hz": round(bandwidth, 3),
        f"{prefix}_doppler_entropy": round(entropy, 6),
        f"{prefix}_peak_doppler_hz": round(float(doppler_hz[peak_index]), 3),
        f"{prefix}_peak_power_db": round(peak_power_db, 3),
        f"{prefix}_noise_floor_db": round(noise_floor_db, 3),
        f"{prefix}_snr_db": round(peak_power_db - noise_floor_db, 3),
        f"{prefix}_spectral_flatness": round(flatness, 8),
        f"{prefix}_range_cell": int(range_cell),
    }


def segment_features(
    segment: np.ndarray,
    *,
    window: str = KTH_WINDOW,
) -> dict[str, float]:
    """Features for one segment under the centre and max-power policies."""
    power_db = doppler_power_db(segment, window=window)
    doppler_hz = _latest_doppler_axis()

    center_cell = CENTER_RANGE_CELL
    max_cell = select_range_cell(power_db, "max_power")

    features: dict[str, float] = {}
    features.update(
        _spectrum_features(power_db[center_cell], doppler_hz, prefix="center", range_cell=center_cell)
    )
    features.update(
        _spectrum_features(power_db[max_cell], doppler_hz, prefix="maxpower", range_cell=max_cell)
    )
    features["center_range_cell"] = int(center_cell)
    features["maxpower_range_cell"] = int(max_cell)
    return features


def _count_segments(arr: np.ndarray) -> int:
    total = 0
    for row_index, row in enumerate(arr):
        _label, segments, *_rest = kth._parse_row(row, row_index)
        total += int(segments.shape[1])
    return total


def canonical_features_hash(df: pd.DataFrame) -> str:
    """Stable hash of sample ids + numeric features (parquet metadata free)."""
    numeric = df[CENTER_FEATURES + MAXPOWER_FEATURES].to_numpy(dtype=np.float64)
    h = hashlib.sha256()
    for sample_id in df["sample_id"].astype(str):
        h.update(sample_id.encode("utf-8"))
        h.update(b"\0")
    h.update(np.ascontiguousarray(np.round(numeric, 6)).tobytes())
    return h.hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def extract_features(
    source: str | Path | np.ndarray,
    out_dir: str | Path,
    *,
    window: str = KTH_WINDOW,
    max_rows: int | None = None,
    progress_every: int = 20_000,
) -> dict[str, Any]:
    """Extract per-segment features, spectra, and the AI evidence contract.

    Writes under ``out_dir``:
      - ``spectra_center.npy`` — (N, 256) float32 centre-cell power (dB)
      - ``spectra_index.parquet`` — one row per spectrum, sample order
      - ``kth_features.parquet`` — the feature contract
      - ``feature_contract.json`` — schema, units, counts, hashes
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spectra_dir = out / "spectra"
    spectra_dir.mkdir(parents=True, exist_ok=True)

    arr = kth.as_cell_matrix(source)
    if max_rows is not None:
        arr = arr[:max_rows]
    n_total = _count_segments(arr)
    if n_total == 0:
        raise ValueError("no KTH segments found — refusing to write an empty contract")

    spectra_path = spectra_dir / "spectra_center.npy"
    spectra = np.lib.format.open_memmap(
        spectra_path, mode="w+", dtype=np.float32, shape=(n_total, KTH_NPERSEG)
    )

    doppler_hz = _latest_doppler_axis()
    feature_rows: list[dict[str, Any]] = []
    index_rows: list[dict[str, Any]] = []
    cursor = 0

    for row_index, row in enumerate(arr):
        label, segments, range_m, time_s, split_codes, edges = kth._parse_row(row, row_index)
        target_class, model = kth.KTH_LABELS[label]
        for segment_index in range(segments.shape[1]):
            segment = segments[:, segment_index].reshape(
                kth.KTH_RANGE_CELLS, kth.KTH_AZIMUTH_SAMPLES
            )
            power_db = doppler_power_db(segment, window=window)
            center_cell = CENTER_RANGE_CELL
            max_cell = select_range_cell(power_db, "max_power")
            center_features = _spectrum_features(
                power_db[center_cell], doppler_hz, "center", center_cell
            )
            max_features = _spectrum_features(
                power_db[max_cell], doppler_hz, "maxpower", max_cell
            )

            spectra[cursor] = power_db[center_cell].astype(np.float32)
            sample_id = f"KTH-r{row_index:03d}-s{segment_index:05d}"
            split = kth.KTH_SPLITS[int(split_codes[segment_index])]
            feature_rows.append(
                {
                    "sample_id": sample_id,
                    "source_dataset": kth.KTH_SOURCE,
                    "radar_type": kth.KTH_RADAR_TYPE,
                    "data_status": DATA_STATUS,
                    "gate_status": GATE_STATUS,
                    "official_e07_signoff": OFFICIAL_E07_SIGNOFF,
                    "label": label,
                    "target_class": target_class,
                    "model": model,
                    "split": split,
                    "edge": bool(edges[segment_index]),
                    "row": row_index,
                    "segment_index": segment_index,
                    "range_m": round(float(range_m[segment_index]), 3),
                    "time_s": round(float(time_s[segment_index]), 6),
                    "fc_hz": kth.KTH_FC_HZ,
                    "bandwidth_hz": kth.KTH_BANDWIDTH_HZ,
                    "range_resolution_m": kth.KTH_RANGE_RESOLUTION_M,
                    "prf_hz": kth.KTH_PRF_HZ,
                    "fs_slow_hz": round(kth.KTH_FS_SLOW_HZ, 3),
                    "segment_duration_s": kth.KTH_SEGMENT_DURATION_S,
                    "window": window,
                    "nperseg": KTH_NPERSEG,
                    "spectrum_row": cursor,
                    "domain_gap_note": kth.KTH_DOMAIN_GAP_NOTE,
                    **center_features,
                    **max_features,
                }
            )
            index_rows.append(
                {
                    "spectrum_row": cursor,
                    "sample_id": sample_id,
                    "row": row_index,
                    "segment_index": segment_index,
                    "label": label,
                    "target_class": target_class,
                    "split": split,
                    "edge": bool(edges[segment_index]),
                    "range_m": round(float(range_m[segment_index]), 3),
                    "time_s": round(float(time_s[segment_index]), 6),
                    "center_range_cell": center_cell,
                    "maxpower_range_cell": max_cell,
                }
            )
            cursor += 1
            if progress_every and cursor % progress_every == 0:
                print(f"  features: {cursor:,}/{n_total:,} segments")

    if cursor != n_total:
        raise RuntimeError(f"processed {cursor} segments, expected {n_total}")
    spectra.flush()
    del spectra

    features = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
    index = pd.DataFrame(index_rows)
    features_path = out / "kth_features.parquet"
    index_path = spectra_dir / "spectra_index.parquet"
    features.to_parquet(features_path, index=False)
    index.to_parquet(index_path, index=False)

    contract = {
        "schema_version": SCHEMA_VERSION,
        "source_dataset": kth.KTH_SOURCE,
        "radar_type": kth.KTH_RADAR_TYPE,
        "data_status": DATA_STATUS,
        "gate_status": GATE_STATUS,
        "official_e07_signoff": OFFICIAL_E07_SIGNOFF,
        "domain_gap_note": kth.KTH_DOMAIN_GAP_NOTE,
        "processing": {
            "window": window,
            "nperseg": KTH_NPERSEG,
            "fs_slow_hz": round(kth.KTH_FS_SLOW_HZ, 3),
            "frequency_resolution_hz": round(kth.KTH_FS_SLOW_HZ / KTH_NPERSEG, 3),
            "center_range_cell": CENTER_RANGE_CELL,
            "maxpower_range_cell": "argmax of total Doppler power (sensitivity only)",
            "segment_sequence_note": (
                "Segment spectra are ~100 ms apart and non-uniform; a stack is a "
                "segment-sequence spectrogram, not a continuous STFT."
            ),
        },
        "counts": {"rows": int(len(arr)), "segments": int(n_total)},
        "columns": {name: COLUMN_UNITS.get(name, "") for name in FEATURE_COLUMNS},
        "hashes": {
            "features_sha256": canonical_features_hash(features),
            "spectra_sha256": sha256_file(spectra_path),
            "features_parquet_sha256": sha256_file(features_path),
            "spectra_index_sha256": sha256_file(index_path),
        },
    }
    contract_path = out / "feature_contract.json"
    contract_path.write_text(
        __import__("json").dumps(contract, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "features": features_path,
        "index": index_path,
        "spectra": spectra_path,
        "contract": contract_path,
        "n_segments": n_total,
        "features_sha256": contract["hashes"]["features_sha256"],
    }
