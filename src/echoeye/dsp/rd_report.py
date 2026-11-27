"""S7 — the quality report: the S7→S8 handover artifact (plan p.28 line).

The plan's handover row: «S7 → S8: خريطة Range–Doppler (مصفوفة + محاور
أمتار/هرتز)». The MAP itself is the deliverable (a numpy array, not a file —
the data-contract chain stays ``iq.h5 → detections.parquet``, S8 reads the
RD map directly through the API); this report pins the MEASURED quality
numbers S8 inherits, so S8 inherits gates, not hopes:

- the peak location vs the S6 oracle (τ and fd_hz) — the acceptance gate
  "target peak inside the correct bin ±1",
- the two-target separation (when applicable) vs the BW law,
- the CPI sweep smearing table (50 / 100 / 200 ms — the plan's documented
  trade-off),
- the axis sanity check (metres and hertz, not bins — rescue guide R2).

Written deterministically (seed from the record, no wall clock) to
``data/processed/s7_metrics.json`` — mirroring ``s6_metrics.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"
TOOL_VERSION = "echoeye-s7-rd-1.0"


def write_s7_metrics(summary: dict, output_dir: str | Path | None = None) -> Path:
    """Write the S7 quality report next to the S6 metrics (S8's baseline).

    ``summary`` is the dict the demo/QC run builds; required keys are
    enforced loudly (a report without the plan's gates is worse than none —
    the S6 precedent, kept verbatim).
    """
    required = ("stage", "scenario_id", "mode", "seed", "gates", "peak",
                "axes", "cpi_sweep")
    missing = [k for k in required if k not in summary]
    if missing:
        raise ValueError(f"S7 quality report missing required keys: {missing}")
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "s7_metrics.json"
    body = {"tool_version": TOOL_VERSION, **summary}
    out_path.write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    return out_path


__all__ = ("write_s7_metrics", "DEFAULT_OUTPUT_DIR", "TOOL_VERSION")
