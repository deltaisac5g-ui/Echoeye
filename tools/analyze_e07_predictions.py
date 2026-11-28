"""Per-class cluster-bootstrap intervals from the archived E07 predictions.

Training writes one prediction parquet per headline model. This tool reads
those files (never the raw dataset) and writes ``per_class_ci.json`` so the
report can quote an interval for every class — especially the 11-row human
class. No model is retrained.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from echoeye.microdoppler import kth_classify as kc  # noqa: E402

FILES = {
    "official_three_rf_full": ("predictions_official_three_rf_full.parquet", kc.CLASS_ORDER),
    "grouped_three_rf_full": ("predictions_grouped_three_rf_full.parquet", kc.CLASS_ORDER),
    "official_binary_rf_full": ("predictions_official_binary_rf_full.parquet", kc.BINARY_ORDER),
    "grouped_three_svm_full": ("predictions_grouped_three_svm_full.parquet", kc.CLASS_ORDER),
}

DOMAIN_GAP = (
    "Domain gap: KTH is a 77 GHz FMCW monostatic radar; EchoEye is a 3.75 GHz "
    "passive bistatic 5G-NR radar. Same physics, different radar — never claim "
    "equivalence."
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, default=ROOT / "experiments/E07")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/E07/per_class_ci.json")
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    output: dict[str, object] = {
        "data_status": "MEASURED",
        "gate_status": "PRE_GATE_OWNER_DECISION",
        "official_e07_signoff": False,
        "domain_gap_note": DOMAIN_GAP,
        "ci": {},
    }
    for key, (filename, classes) in FILES.items():
        path = args.predictions_dir / filename
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        output["ci"][key] = kc.per_class_bootstrap_ci(
            frame["row"].to_numpy(),
            frame["target_class"].to_numpy(),
            frame["y_pred"].to_numpy(),
            classes,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
        print(f"[ci] {key}: {list(output['ci'][key])}")

    args.out.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
