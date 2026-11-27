"""S8 integration helpers: S7 RangeDopplerMap -> CFAR -> detections.parquet."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd

from echoeye.detection.cfar import run_cfar

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"


def detections_frame(rd_map, result, capture_id: str = "unknown") -> pd.DataFrame:
    """Convert CFAR cells to physical measurement-space candidates."""
    rows, cols = np.nonzero(result.detections)
    doppler = np.asarray(rd_map.doppler_hz)[rows]
    ranges = np.asarray(rd_map.range_m)[cols]
    velocity = doppler * (299_792_458.0 / float(rd_map.fc_hz)) / 2.0
    return pd.DataFrame({
        "detection_id": np.arange(rows.size, dtype=np.int64),
        "capture_id": str(capture_id),
        "range_bin": cols.astype(np.int32),
        "doppler_bin": rows.astype(np.int32),
        "range_m": ranges.astype(float),
        "doppler_hz": doppler.astype(float),
        "radial_velocity_mps": velocity.astype(float),
        "power_linear": np.abs(np.asarray(rd_map.map)[rows, cols]) ** 2,
        "threshold_linear": np.asarray(result.threshold)[rows, cols],
        "cfar_method": result.method,
    })


def run_s8(rd_map, output_dir: str | Path | None = None, method: str = "ca",
           pfa: float = 1e-4, training: tuple[int, int] = (8, 8),
           guard: tuple[int, int] = (2, 2), capture_id: str = "unknown") -> dict:
    """Detect on an S7 RangeDopplerMap and write detections + audit report."""
    out = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    power = np.abs(np.asarray(rd_map.map)) ** 2
    result = run_cfar(power, method=method, pfa=pfa,
                      training=training, guard=guard)
    frame = detections_frame(rd_map, result, capture_id=capture_id)
    parquet_path = out / "detections.parquet"
    # Parquet is the S8 handover contract; do not silently substitute CSV.
    frame.to_parquet(parquet_path, index=False)
    report = {
        "stage": "S8-CFAR",
        "capture_id": str(capture_id),
        "method": result.method,
        "design_pfa": float(pfa),
        "training_half_width_doppler_range": list(training),
        "guard_half_width_doppler_range": list(guard),
        "map_shape": list(power.shape),
        "valid_cells": int(np.count_nonzero(result.valid_cells)),
        "detection_count": int(np.count_nonzero(result.detections)),
        "detections_file": parquet_path.name,
        "range_unit": "m",
        "doppler_unit": "Hz",
        "velocity_unit": "m/s",
        "status": "detections-generated; empirical-Pfa-and-Pd-require-ground-truth-or-no-target-data",
    }
    (out / "s8_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


__all__ = ("detections_frame", "run_s8", "DEFAULT_OUTPUT_DIR")
