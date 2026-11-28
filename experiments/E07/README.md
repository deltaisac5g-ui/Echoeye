# E07 — KTH 77 GHz FMCW micro-Doppler classification

**Status:** MEASURED · **PRE-GATE** (official E07 sign-off pending S10) · SYNTHETIC
chain untouched.

## Headline
- Official segment-level macro-F1 (RF, full features):
  **0.950**
  (95% CI 0.922–
  0.966).
- Grouped-by-row (leakage-controlled) macro-F1:
  **0.908**
  (95% CI 0.774–
  0.977).
- Binary drone-vs-bird macro-F1:
  **0.951**.

> The official split is segment-level: all 130 measurement rows contribute segments
> to more than one split. The grouped-by-row number is the one to quote.

## Reproduce
```bash
python tools/download_kth.py --dest data/raw/KTH_77GHz_FMCW
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage all
python -m pytest tests/ -q
```

## Files
- `metrics.json` — every model, split, metric, CI, calibration table, ablation.
- `figures/` — class support, features, example spectra, segment sequences,
  confusion matrices, reliability, per-class F1, model comparison, ablations.
- `predictions_*.parquet` — held-out predictions for the headline models.
- `limitations.md`, `model_card.md`, `manifest.json`.

## Domain gap
77 GHz FMCW monostatic mechanically scanned ≠ 3.75 GHz passive bistatic 5G-NR.
Same micro-Doppler physics, different radar — never claim equivalence.
