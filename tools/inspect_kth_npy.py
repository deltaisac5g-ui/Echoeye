"""Safe inspector for the KTH 77 GHz FMCW .npy object array.

The record stores a 130x6 object-dtype cell matrix, so numpy saved it as a
pickle. Loading it with ``allow_pickle=True`` would execute whatever opcodes
the file contains. The loader lives in ``echoeye.datasets.kth`` and resolves
only numpy's array reconstruction API through a whitelist.

Downloaded data is untrusted. Run this from outside the data directory and
pass the file path as an argument:

    python -I tools/inspect_kth_npy.py data/raw/KTH_77GHz_FMCW/<file>.npy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from echoeye.datasets.kth import read_npy_header, restricted_load_object_npy


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def inspect(path: Path, max_rows: int | None = None) -> dict:
    header, _ = read_npy_header(path)
    globals_log: list[tuple[str, str]] = []
    arr = restricted_load_object_npy(path, globals_log)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"expected a 130x6 cell matrix, got {arr.shape}")

    rows = arr if max_rows is None else arr[:max_rows]
    labels: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    segment_counts: list[int] = []
    segment_lengths: Counter[int] = Counter()
    ranges: list[float] = []
    time_steps: list[float] = []
    edge_segments = 0
    time_spans: list[float] = []
    non_finite_segments = 0

    for row in rows:
        label, segments, range_m, t_sec, split, edge = row
        # the published record stores the label as a one-element array and
        # the side columns as (N, 1) — normalise exactly like kth._parse_row
        if isinstance(label, np.ndarray):
            if label.size != 1:
                raise ValueError(f"row label must be a single string, got shape {label.shape}")
            label = label.ravel()[0]
        label = str(label).strip()
        labels[label] += int(np.shape(segments)[1])
        segment_counts.append(int(np.shape(segments)[1]))
        segment_lengths[int(np.shape(segments)[0])] += 1

        ranges.extend(np.asarray(range_m, dtype=float).ravel().tolist())
        t = np.asarray(t_sec, dtype=float).ravel()
        if t.size > 1:
            time_steps.extend(np.diff(t).tolist())
        time_spans.append(float(t[-1] - t[0]) if t.size else 0.0)

        split_arr = np.asarray(split).ravel()
        for value in np.unique(split_arr):
            splits[str(int(value))] += int(np.sum(split_arr == value))
        edge_segments += int(np.sum(np.asarray(edge).ravel() != 0))
        if not np.all(np.isfinite(np.asarray(segments))):
            non_finite_segments += 1

    total_segments = sum(segment_counts)
    steps = np.asarray(time_steps, dtype=float)
    return {
        "file": str(path),
        "file_size_bytes": path.stat().st_size,
        "md5": md5sum(path),
        "npy_header": {
            "descr": header.get("descr"),
            "shape": list(header.get("shape", [])),
            "fortran_order": header.get("fortran_order"),
        },
        "rows_inspected": int(len(rows)),
        "total_segments": total_segments,
        "segments_per_row": {
            "min": int(np.min(segment_counts)),
            "max": int(np.max(segment_counts)),
            "mean": round(float(np.mean(segment_counts)), 2),
        },
        "segment_matrix_rows": {str(k): v for k, v in sorted(segment_lengths.items())},
        "labels_by_segment": dict(labels.most_common()),
        "splits_by_segment": dict(sorted(splits.items())),
        "range_m": {
            "min": round(float(np.min(ranges)), 3),
            "max": round(float(np.max(ranges)), 3),
            "mean": round(float(np.mean(ranges)), 3),
        },
        "time_step_s": {
            "median": round(float(np.median(steps)), 4),
            "max": round(float(np.max(steps)), 4),
            "p95": round(float(np.percentile(steps, 95)), 4),
        },
        "time_span_s": {
            "min": round(float(np.min(time_spans)), 2),
            "max": round(float(np.max(time_spans)), 2),
        },
        "edge_segments": edge_segments,
        "rows_with_non_finite_samples": non_finite_segments,
        "pickle_globals_resolved": sorted({f"{m}.{n}" for m, n in globals_log}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npy", type=Path)
    parser.add_argument("--json", type=Path, help="write the summary to this JSON file")
    parser.add_argument("--max-rows", type=int, default=None, help="inspect only the first N rows")
    args = parser.parse_args(argv)

    summary = inspect(args.npy, max_rows=args.max_rows)
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
