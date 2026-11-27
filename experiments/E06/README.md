# E06 — Phase 2 rotor micro-Doppler

**Source: SYNTHETIC** (5G-NR simulator; not measured data).

```bash
python tools/run_e06_rotor.py --config experiments/E06/config.yaml
```

Artifacts:
- `scene_rotor.yaml` — the exact scene used for the rotor record (`enabled: true`)
- `metrics.json` — ablation + RPM/pitch/radius sweeps
- `figures/` — spectrogram ablation, BW sweeps, modulation vs RPM
- `manifest.json` — sha256 of inputs, outputs, and code
- `run_log.json` — wall-clock runtime (excluded from the manifest)
- `limitations.md` — aliasing, RCS split, noise model, scope
- `phase1_snapshot/` — the Phase 1 toy-rotor E06 evidence

Data: `data/processed/rotor/` (`iq_rotor.h5`, `iq_L1..L3.h5`, `s5_metrics.json`,
`features_rotor.parquet`, `spectrograms/`).
