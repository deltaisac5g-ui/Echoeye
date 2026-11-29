"""Verify a Phase 3 manifest: recompute every recorded SHA-256 on disk.

The manifest stores logical names (config, raw, audit, ...) → SHA-256, so a
name→path map is needed to actually check the files. This tool owns that map
for E07 (KTH) and E07b (St Andrews) and prints PASS/FAIL per entry.

Usage:
    python tools/verify_manifest.py --experiment E07
    python tools/verify_manifest.py --experiment E07b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _maps(exp: str) -> tuple[dict[str, Path], dict[str, Path]]:
    if exp == "E07":
        inputs = {
            "config": ROOT / "experiments/E07/config.yaml",
            "raw": ROOT / "data/raw/KTH_77GHz_FMCW/data_SAAB_SIRS_77GHz_FMCW.npy",
            "audit": ROOT / "data/processed/kth/audit.json",
            "manifest": ROOT / "data/processed/kth/kth_manifest.parquet",
            "features": ROOT / "data/processed/kth/kth_features.parquet",
            "spectra_index": ROOT / "data/processed/kth/spectra/spectra_index.parquet",
            "spectra": ROOT / "data/processed/kth/spectra/spectra_center.npy",
        }
        outputs = {
            "metrics": ROOT / "experiments/E07/metrics.json",
            "limitations": ROOT / "experiments/E07/limitations.md",
            "model_card": ROOT / "experiments/E07/model_card.md",
            "readme": ROOT / "experiments/E07/README.md",
            "per_class_ci.json": ROOT / "experiments/E07/per_class_ci.json",
            "grouped_three_svm_full.json": ROOT / "experiments/E07/grouped_three_svm_full.json",
        }
    else:  # E07b
        inputs = {
            "config": ROOT / "experiments/E07b/config.yaml",
            "features": ROOT / "data/processed/st_andrews/st_andrews_features.parquet",
            "contract": ROOT / "data/processed/st_andrews/st_andrews_contract.json",
            "labels_train": ROOT / "data/raw/st_andrews/extracted/drone_project/train_4cls.csv",
            "labels_eval": ROOT / "data/raw/st_andrews/extracted/drone_project/eval_4cls.csv",
        }
        outputs = {
            "metrics": ROOT / "experiments/E07b/metrics.json",
            "limitations": ROOT / "experiments/E07b/limitations.md",
            "model_card": ROOT / "experiments/E07b/model_card.md",
            "readme": ROOT / "experiments/E07b/README.md",
            "per_class_ci.json": ROOT / "experiments/E07b/per_class_ci.json",
            "grouped_three_svm_full.json": ROOT / "experiments/E07b/grouped_three_svm_full.json",
        }
    out_dir = ROOT / "experiments" / exp
    outputs["manifest"] = out_dir / "manifest.json"
    for f in sorted((out_dir / "figures").glob("*.png")):
        outputs[f"figure_{f.stem}"] = f
    for f in sorted(out_dir.glob("predictions_*.parquet")):
        outputs[f"predictions_{f.stem}"] = f
    return inputs, outputs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment", choices=["E07", "E07b"], default="E07")
    args = ap.parse_args(argv)

    manifest_path = ROOT / "experiments" / args.experiment / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inputs, outputs = _maps(args.experiment)

    failures = []
    print(f"manifest: {manifest_path}")
    for group, table in (("input", inputs), ("output", outputs)):
        for name, path in sorted(table.items()):
            recorded = manifest.get(group, {}).get(name)
            if recorded is None:
                print(f"  SKIP {group}: {name} (not recorded)")
                continue
            if not path.is_file():
                failures.append(f"{group}/{name}: missing {path}")
                print(f"  FAIL {group}: {name} — file missing")
                continue
            actual = sha256(path)
            if actual != recorded:
                failures.append(f"{group}/{name}: hash mismatch")
                print(f"  FAIL {group}: {name} — hash mismatch")
            else:
                print(f"  ok   {group}: {name}")

    print()
    if failures:
        print(f"RESULT: {len(failures)} FAILURE(S)")
        for f in failures:
            print(" -", f)
        return 1
    print(f"RESULT: all recorded hashes match ({len(inputs)} inputs + {len(outputs)} outputs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
