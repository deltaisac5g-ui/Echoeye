"""S6 — the quality report: the S6→S7 handover artifact (plan p.28 line).

The plan's handover row: «S6 → S7: Ĥ[k,l] (تقدير القناة) + NMSE + تقرير
جودة». The Ĥ[f,t] block itself is recomputed by S7 from the record through
``channel_estimate_model`` (it is not a contract FILE — the data-contract
chain stays iq.h5 → detections.parquet, S8); the report pins the MEASURED
quality numbers those functions achieve, so S7 inherits gates, not hopes:

- the sync residuals (CFO/SFO, S5's own estimators) and the plan-p.29
  Doppler bias before/after correction,
- the NMSE table (snapshot LS vs parametric fit, per realism level) with
  the plan's DoD gate ``NMSE < 0.01 on L0`` (PLAN_COMPLETE p.5/p.13),
- the timing precision and the τ̂ delay-domain precision.

Written deterministically (seed from the record, no wall clock) to
``data/processed/s6_metrics.json`` — mirroring ``s5_metrics.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"
TOOL_VERSION = "echoeye-s6-dsp-1.0"


def write_s6_metrics(summary: dict, output_dir: str | Path | None = None) -> Path:
    """Write the S6 quality report next to the S5 metrics (S7's baseline).

    ``summary`` is the dict the demo/QC run builds; required keys are
    enforced loudly (a report without the plan's gates is worse than none).
    """
    required = ("stage", "scenario_id", "mode", "seed", "gates", "nmse")
    missing = [k for k in required if k not in summary]
    if missing:
        raise ValueError(f"S6 quality report missing required keys: {missing}")
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "s6_metrics.json"
    body = {"tool_version": TOOL_VERSION, **summary}
    out_path.write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    return out_path
