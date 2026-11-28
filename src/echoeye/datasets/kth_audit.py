"""Phase 3 — KTH dataset audit (S9 / E07).

One pass over the published 130x6 cell matrix, producing the evidence a
reviewer needs before any model is trained:

- counts (rows, segments, segments per row)
- label and target-class support, per split
- edge-flag counts, range/time statistics, non-finite samples
- **split leakage**: a measurement row whose segments land in more than one
  split. Segments from one recording are correlated; if the official split
  mixes them, the official held-out score is optimistic and a grouped-by-row
  sensitivity analysis is mandatory.

The data is MEASURED (KTH 77 GHz FMCW), not the synthetic 5G-NR chain.
Everything written here carries that status and the domain-gap note.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from echoeye.datasets import kth

AUDIT_SCHEMA_VERSION = 1
DATA_STATUS = "MEASURED"
GATE_STATUS = "PRE_GATE_OWNER_DECISION"
OFFICIAL_E07_SIGNOFF = False


def md5sum(path: str | Path, chunk: int = 1 << 20) -> str:
    """Streaming MD5 for multi-GB inputs."""
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": None, "max": None, "mean": None, "median": None}
    arr = np.asarray(values, dtype=float)
    return {
        "min": round(float(arr.min()), 6),
        "max": round(float(arr.max()), 6),
        "mean": round(float(arr.mean()), 6),
        "median": round(float(np.median(arr)), 6),
    }


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(np.asarray(values, dtype=float), q)), 6)


def audit_kth(
    source: str | Path | np.ndarray,
    *,
    max_rows: int | None = None,
    compute_md5: bool = True,
) -> dict[str, Any]:
    """Audit the cell matrix and return a JSON-serialisable report.

    ``source`` may be a path or an in-memory Nx6 object array (tests).
    ``max_rows`` limits the row scan; the real E07 run uses all rows.
    """
    globals_log: list[tuple[str, str]] = []
    file_info: dict[str, Any] = {}
    if isinstance(source, (str, Path)):
        path = Path(source)
        arr = kth.load_kth(path, globals_log=globals_log)
        header, _ = kth.read_npy_header(path)
        file_info = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "md5": md5sum(path) if compute_md5 else None,
            "npy_header": {
                "descr": header.get("descr"),
                "shape": list(header.get("shape", [])),
                "fortran_order": header.get("fortran_order"),
            },
        }
    else:
        arr = kth.as_cell_matrix(source)

    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"expected an Nx6 cell matrix, got {arr.shape}")
    rows = arr[:max_rows] if max_rows is not None else arr

    labels_by_segment: Counter[str] = Counter()
    labels_by_row: Counter[str] = Counter()
    classes_by_segment: Counter[str] = Counter()
    classes_by_row: Counter[str] = Counter()
    splits_by_segment: Counter[str] = Counter()
    rows_by_split: Counter[str] = Counter()
    label_by_split: dict[str, Counter[str]] = {}
    class_by_split: dict[str, Counter[str]] = {}
    edge_by_split: Counter[str] = Counter()
    ranges: list[float] = []
    time_steps: list[float] = []
    time_spans: list[float] = []
    segment_counts: list[int] = []
    segment_shapes: Counter[str] = Counter()
    rows_spanning: list[int] = []
    non_finite_segments = 0
    edge_segments = 0

    for row_index, row in enumerate(rows):
        label, segments, range_m, time_s, split_codes, edges = kth._parse_row(row, row_index)
        target_class, _model = kth.KTH_LABELS[label]
        n = segments.shape[1]
        segment_counts.append(n)
        segment_shapes[f"{segments.shape[0]}x{n if n else 0}"] += 1
        labels_by_segment[label] += n
        labels_by_row[label] += 1
        classes_by_segment[target_class] += n
        classes_by_row[target_class] += 1
        ranges.extend(np.asarray(range_m, dtype=float).ravel().tolist())

        if n > 1:
            diffs = np.diff(np.asarray(time_s, dtype=float).ravel())
            time_steps.extend(diffs.tolist())
            time_spans.append(float(np.max(time_s) - np.min(time_s)) if n else 0.0)

        split_names = [kth.KTH_SPLITS[int(code)] for code in split_codes]
        for name, count in Counter(split_names).items():
            splits_by_segment[name] += count
            label_by_split.setdefault(name, Counter())[label] += count
            class_by_split.setdefault(name, Counter())[target_class] += count
        for code, name in kth.KTH_SPLITS.items():
            edge_by_split[name] += int(np.sum(edges[split_codes == code]))

        unique_splits = sorted(set(split_names))
        if len(unique_splits) == 1:
            rows_by_split[unique_splits[0]] += 1
        else:
            rows_by_split["mixed"] += 1
            rows_spanning.append(row_index)

        edge_segments += int(np.sum(edges))
        finite_columns = np.isfinite(segments).all(axis=0)
        non_finite_segments += int(np.sum(~finite_columns))

    total_segments = sum(segment_counts)
    warnings: list[str] = []
    if rows_spanning:
        warnings.append(
            f"split leakage: {len(rows_spanning)} measurement row(s) contribute "
            "segments to more than one split; report the grouped-by-row sensitivity"
        )
    if edge_segments:
        warnings.append(
            f"{edge_segments} segment(s) flagged edge=1 (truncated azimuth); "
            "exclude from the primary evaluation and report an included sensitivity"
        )
    if classes_by_segment.get("corner_reflector", 0):
        warnings.append(
            "corner-reflector rows present; excluded from the 3-class drone/bird/human task"
        )
    if non_finite_segments:
        warnings.append(f"{non_finite_segments} segment(s) contain non-finite samples")
    for name, count in classes_by_segment.items():
        if count < 100:
            warnings.append(f"low class support: {name} has {count} segments")

    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "source_dataset": kth.KTH_SOURCE,
        "radar_type": kth.KTH_RADAR_TYPE,
        "data_status": DATA_STATUS,
        "gate_status": GATE_STATUS,
        "official_e07_signoff": OFFICIAL_E07_SIGNOFF,
        "domain_gap_note": kth.KTH_DOMAIN_GAP_NOTE,
        "file": file_info,
        "rows": int(len(rows)),
        "segments": int(total_segments),
        "segments_per_row": {
            "min": int(min(segment_counts)) if segment_counts else 0,
            "max": int(max(segment_counts)) if segment_counts else 0,
            "mean": round(float(np.mean(segment_counts)), 3) if segment_counts else 0.0,
            "empty_rows": int(sum(1 for n in segment_counts if n == 0)),
        },
        "segment_matrix_shapes": dict(segment_shapes),
        "labels": {
            "by_segment": dict(labels_by_segment.most_common()),
            "by_row": dict(labels_by_row.most_common()),
        },
        "target_classes": {
            "by_segment": dict(classes_by_segment.most_common()),
            "by_row": dict(classes_by_row.most_common()),
        },
        "splits": {
            "by_segment": dict(sorted(splits_by_segment.items())),
            "rows_by_split": dict(sorted(rows_by_split.items())),
            "label_by_split": {
                split: dict(sorted(counter.items())) for split, counter in sorted(label_by_split.items())
            },
            "class_by_split": {
                split: dict(sorted(counter.items())) for split, counter in sorted(class_by_split.items())
            },
            "edge_by_split": dict(sorted(edge_by_split.items())),
            "rows_spanning_multiple_splits": len(rows_spanning),
            "row_ids_spanning_multiple_splits": rows_spanning,
        },
        "leakage_detected": bool(rows_spanning),
        "split_policy": {
            "primary": "official_column_5",
            "sensitivity": "grouped_by_measurement_row",
            "sensitivity_required": bool(rows_spanning),
        },
        "edge": {"segments": edge_segments, "by_split": dict(sorted(edge_by_split.items()))},
        "range_m": _stats(ranges),
        "time_s": {
            "step_median": _percentile(time_steps, 50),
            "step_p95": _percentile(time_steps, 95),
            "step_max": max(time_steps) if time_steps else None,
            "span_min": round(min(time_spans), 6) if time_spans else None,
            "span_max": round(max(time_spans), 6) if time_spans else None,
        },
        "non_finite_segments": non_finite_segments,
        "pickle_globals_resolved": sorted({f"{module}.{name}" for module, name in globals_log}),
        "warnings": warnings,
    }


def write_audit_bundle(
    source: str | Path | np.ndarray,
    out_dir: str | Path,
    *,
    max_rows: int | None = None,
) -> dict[str, Path]:
    """Write ``audit.json`` and ``kth_manifest.parquet`` under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    audit = audit_kth(source, max_rows=max_rows)
    audit_path = out / "audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    manifest = kth.build_manifest(source)
    manifest["data_status"] = DATA_STATUS
    manifest["gate_status"] = GATE_STATUS
    manifest_path = out / "kth_manifest.parquet"
    manifest.to_parquet(manifest_path, index=False)

    return {"audit": audit_path, "manifest": manifest_path}
