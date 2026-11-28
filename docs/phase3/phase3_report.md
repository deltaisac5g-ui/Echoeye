---
title: "S9 — Micro-Doppler and STFT Unit"
subtitle: "Phase 3 Report — Measured KTH Data and E07"
author: "Mariam Mahmoud Elboray"
date: "28 November 2026"
revision: "5070d6b"
---

# Executive Summary

Phase 3 moves S9 from synthetic echoes to a **real, measured radar dataset**. The
unit now ingests the KTH drone/bird/human record (77 GHz FMCW, 130 measurement
rows, 75,868 scan segments), extracts centre-cell Doppler features, and runs
experiment **E07**: drone/bird/human classification with classical baselines,
probability calibration, cluster-bootstrap confidence intervals, and an explicit
split-leakage audit.

The audit found the single most important fact in this phase: **all 130
measurement rows contribute segments to more than one official split**. The
published split is segment-level, so the official held-out score is optimistic.
The report therefore carries two numbers, always together:

- **Official segment-level macro-F1 (random forest, full features): 0.950**
  (95% CI 0.922–0.966).
- **Grouped-by-row macro-F1 (leakage-controlled): 0.908**
  (95% CI 0.774–0.977).

The grouped number is the one to quote for generalisation. The binary
drone-vs-bird task reaches **0.951** official macro-F1.

Every output is labelled **MEASURED** and **PRE-GATE**: the project-wide E07
sign-off remains pending until S10 closes the simulation gate. The synthetic S9
chain, `features.parquet`, and E06 are untouched.

# 1. Role and Context

S9 owns the micro-Doppler / STFT unit. Phase 1 delivered the synthetic
centroid/bandwidth/entropy contract and the rotor ablation (E06). Phase 2
replaced the toy rotor with a physical blade-scatterer model. Phase 3, defined
in `PLAN_COMPLETE.md` and the Phase 2–5 plan, is the measured-data step:

- **Dataset:** KTH Drone/Bird/Human, 77 GHz FMCW, 75,868 segments.
- **Experiment:** E07, held-out classification with macro-F1, confusion matrix,
  and calibration.
- **Rule:** the domain gap (77 GHz FMCW vs 3.75 GHz 5G-NR) is printed on every
  result; measured outputs are never mixed with synthetic ones.

# 2. Data Provenance and Security

The record is Zenodo 5896641 (CC BY 4.0, Karlsson 2022). The downloaded file is
1,555,196,683 bytes with MD5 `01d66ba7b1ccc04477a9e69b2813f251`; the audit
recomputed the hash and matched it. The `.npy` is an object array saved with
pickle, so the project never calls `numpy.load(allow_pickle=True)`. A
whitelist-restricted unpickler resolves only the numpy reconstruction API.
The audit recorded exactly these globals:

`numpy.core.multiarray._reconstruct, numpy.dtype, numpy.ndarray`

No third-party processing code was executed. The KTH file is treated as
untrusted input; the inspector is run in isolated mode (`python -I`).

# 3. Dataset Audit

| Quantity | Value |
|---|---|
| Measurement rows | 130 |
| Segments | 75,868 |
| Segments per row | 7–4190 (mean 583.6) |
| Segment matrix | 1280 $\times$ N (5 range cells $\times$ 256 azimuth) |
| Dataset | KTH Drone/Bird/Human (77 GHz FMCW) |
| Range | 5.66–194.34 m (median 34.91) |
| Segment cadence | median 0.100 s ; p95 0.103 s ; max 43.397 s |
| Edge segments | 67 |
| Non-finite segments | 0 |
| Pickle globals resolved | numpy.core.multiarray._reconstruct, numpy.dtype, numpy.ndarray |

| Class | Segments | Rows | Official test segments |
|---|---|---|---|
| drone | 58,768 | 44 | 5,999 |
| bird | 7,792 | 56 | 997 |
| human | 6,028 | 11 | 1,000 |
| corner reflector (excluded) | 3,280 | 19 | — |

## 3.1 The leakage finding

| Split | Train seg. | Val seg. | Test seg. | Train rows | Val rows | Test rows |
|---|---|---|---|---|---|---|
| official | 56,537 | 7,988 | 7,996 | 111 | 108 | 111 |
| grouped | 43,182 | 17,379 | 11,960 | 67 | 22 | 22 |

The official split assigns **segments**, not measurement rows. Every row
contributes segments to more than one split; the audit reports
**130 of 130** rows
spanning splits. Segments from one recording are correlated, so the official
test set shares recording identity with training data.

The consequence is stated rather than hidden:

> The official score is an optimistic reference. The grouped-by-row score is the
> leakage-controlled estimate and is the primary number for generalisation.

The grouped split assigns every segment of a measurement row to exactly one
side (60/20/20, stratified by class, seed 42). It is computed
deterministically from the row ids.

## 3.2 Edge and corner-reflector handling

Of 75,868 segments, **67** carry `edge=1` (truncated
azimuth). They are excluded from the primary evaluation and included in one
ablation. The **3,280**
corner-reflector segments are excluded from the drone/bird/human task.

# 4. Method

## 4.1 Doppler processing

Each segment is 5 range cells $\times$ 256 azimuth samples over 15 ms. The azimuth axis
is Hann-tapered, FFT'd, and fftshift'd; the power spectrum is
10*log10(|X|^2). With 256 samples over 15 ms:

- slow-time sampling rate **17066.667 Hz**,
- Doppler resolution **66.667 Hz**,
- unambiguous Doppler **+/-8533.3 Hz**.

The **centre range cell (index 2)** is primary because the published segments
are centred on the target. A max-power-cell variant is a sensitivity analysis
only.

## 4.2 Features

The AI evidence contract keeps the three S9 definitions (centroid, bandwidth,
entropy) and adds five descriptors: peak Doppler, peak power, noise floor, SNR,
and spectral flatness. Every row carries `data_status=MEASURED`,
`gate_status=PRE_GATE_OWNER_DECISION`, `official_e07_signoff=false`, the source,
units, and the domain-gap note. Features are stored in
`data/processed/kth/kth_features.parquet`; the centre-cell spectra are a
single memory-mapped array, not 75,868 small files.

## 4.3 Splits, models, and protocol

- **Primary:** the published segment-level split.
- **Sensitivity:** grouped-by-row, 60/20/20, stratified, seed 42.
- **Models:** dummy, logistic regression, random forest, RBF-SVM; all
  class-weighted where applicable.
- **Protocol:** hyper-parameters tuned on train with grouped CV, selected on
  validation, refit on train+val, **test touched once**. A guard refuses any fit
  that overlaps test sample ids (and, for grouped, test rows).
- **Uncertainty:** 95% percentile intervals from a cluster bootstrap over
  measurement rows (not segments).
- **Levels:** segment-level and measurement-level (mean probability per row).

# 5. Results

## 5.1 Headline model comparison (official, 3-class)

| Model | Macro-F1 | 95% CI | Measurement-level F1 | ECE |
|---|---|---|---|---|
| dummy | 0.286 | 0.261–0.306 | 0.189 | 0.250 |
| logreg | 0.880 | 0.805–0.924 | 0.969 | 0.014 |
| rf | 0.950 | 0.922–0.966 | 0.929 | 0.012 |
| svm | 0.952 | 0.918–0.973 | 1.000 | 0.003 |

The random forest with the full feature set is the headline model. The SVM's
point estimate is marginally higher at segment level (0.952 vs 0.950) and its
measurement-level result is perfect on the 111 held-out rows; the two intervals
overlap. Under the grouped-by-row split the two are statistically tied
(RF 0.908, SVM 0.906), so the choice is not a claim of SVM superiority. RF is
the headline because it is calibrated (grouped ECE 0.006 vs 0.011), interpretable,
and fast enough for the CPU-only budget; SVM is kept as the margin baseline.

## 5.2 Per-class behaviour (RF, full features)

| Class | Official F1 | Official 95% CI | Support | Grouped F1 | Grouped 95% CI | Support |
|---|---|---|---|---|---|---|
| drone | 0.981 | 0.971–0.990 | 5,999 | 0.972 | 0.932–0.996 | 9,738 |
| bird | 0.910 | 0.834–0.950 | 997 | 0.793 | 0.470–0.970 | 1,137 |
| human | 0.960 | 0.940–0.970 | 1,000 | 0.958 | 0.751–0.973 | 1,085 |

Human has only 11 measurement rows in the whole dataset, and the grouped test
contains 22 rows in total. The per-class intervals are correspondingly wide:
the grouped bird interval spans 0.470–0.970, and the grouped human interval
0.751–0.973. No single-class F1 is quoted without its interval.

## 5.3 Grouped-by-row model comparison

| Model | Macro-F1 | 95% CI | Measurement-level F1 | ECE |
|---|---|---|---|---|
| rf (headline) | 0.908 | 0.774–0.977 | 0.967 | 0.006 |
| svm | 0.906 | 0.725–0.975 | 0.967 | 0.011 |

The grouped split is the leakage-controlled comparison: the official ranking
does not survive it. Report the grouped table when the question is
generalisation to unseen recordings.

## 5.4 Binary drone vs bird

| Evaluation | Macro-F1 | 95% CI | Measurement-level F1 | Support |
|---|---|---|---|---|
| Drone vs bird, official | 0.951 | 0.912–0.973 | 0.920 | 6,996 |
| Drone vs bird, grouped | 0.886 | 0.721–0.987 | 0.950 | 10,875 |

The binary task is the project's core discrimination; it is reported separately
because the 3-class macro-F1 is dominated by the drone majority.

## 5.5 Confusion matrices

![Official segment-level confusion matrix (RF, full features). The official
split leaks measurement rows; see the grouped matrix
next.](figures_phase3/fig_confusion_official.png)

![Grouped-by-row confusion matrix (RF, full features). This is the
leakage-controlled estimate.](figures_phase3/fig_confusion_grouped.png)

# 6. Calibration

| Evaluation | Macro-F1 | 95% CI | Meas.-level F1 | Log loss | Brier | ECE |
|---|---|---|---|---|---|---|
| Official (segment-level) | 0.950 | 0.922–0.966 | 0.929 | 0.084 | 0.046 | 0.012 |
| Grouped by row | 0.908 | 0.774–0.977 | 0.967 | 0.165 | 0.072 | 0.006 |

![Top-label reliability, official RF. The dashed line is perfect
calibration.](figures_phase3/fig_reliability.png)

Calibration is reported, not asserted: ECE uses 10 equal-width bins, the bin
counts are in `metrics.json`, and the Brier score is multiclass. The grouped
ECE is the relevant calibration estimate when recordings are unseen; the
official ECE inherits the split optimism.

```{=latex}
\newpage
```

# 7. Ablations and Sensitivity

| Variant | Macro-F1 | 95% CI | Measurement-level F1 |
|---|---|---|---|
| canonical 3 features | 0.813 | 0.787–0.832 | 0.798 |
| full centre-cell features | 0.950 | 0.922–0.966 | 0.929 |
| max-power cell, 3 features | 0.814 | 0.784–0.836 | 0.841 |
| full + max-power features | 0.950 | 0.921–0.966 | 0.929 |
| full + edge segments | 0.951 | 0.924–0.965 | 0.929 |

![RF ablations on the official split: feature set, range-cell policy, and edge
handling.](figures_phase3/fig_ablation.png)

![Feature distributions by class (centre cell, edge
excluded).](figures_phase3/fig_feature_distributions.png)

The canonical three features are the minimum honest contract; the full set adds
peak/noise/SNR/flatness. The max-power-cell variant tests the centre-cell
assumption; the edge-included variant tests the 67 excluded segments.

```{=latex}
\newpage
```

# 8. Limitations and Domain Gap

1. **Split leakage.** The official split is segment-level; all 130 rows span
   splits. The grouped-by-row result is the defensible number.
2. **Class imbalance.** Drone 58,768 ;
   bird 7,792 ;
   human 6,028 segments.
3. **Cadence.** Segments are ~100 ms apart and non-uniform (p95
   0.103 s, max gap 43.397 s).
   A stack of spectra is a segment-sequence spectrogram, **not** a continuous
   STFT.
4. **Range cell.** The centre cell is primary; targets near a cell edge are a
   documented sensitivity, not a second primary result.
5. **Domain gap (mandatory).** KTH is an active monostatic 77 GHz FMCW radar;
   EchoEye is a passive bistatic 3.75 GHz 5G-NR radar. Same physics, different
   radar. These numbers do not prove 5G-NR performance and do not localise a
   target.
6. **PRE-GATE.** `official_e07_signoff=false`; the project gate is S10.
7. **Scope.** Classical baselines only; no CNN/PyTorch in this phase.

# 9. Reproducibility

```bash
python tools/download_kth.py --dest data/raw/KTH_77GHz_FMCW
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage audit
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage features
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage train
python -m pytest tests/ -q
```

`manifest.json` records SHA-256 for every input and output; `metrics.json`
records the config hash, git commit, and environment. The full feature hash is
`3816d3b2e0e6181d...` and the centre-cell spectra hash
is `8843536cf0367823...`.

| Component | Version |
|---|---|
| python | 3.11.9 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| pandas | 3.1.1 |
| scikit_learn | 1.9.1 |
| matplotlib | 3.11.2 |
| platform | Windows-10-10.0.26300-SP0 |

# 10. AI Handoff Contract

The AI track receives:

- `data/processed/kth/kth_features.parquet` — one row per segment, 43 columns,
  with units, source, split, edge flag, range/time, and the mandatory domain-gap
  note.
- `data/processed/kth/spectra/spectra_center.npy` + `spectra_index.parquet` —
  centre-cell Doppler spectra, memory-mapped, row-indexed.
- `experiments/E07/metrics.json` — every model, split, CI, calibration table,
  and ablation.
- `experiments/E07/predictions_*.parquet` — held-out predictions for the
  headline models.

Any downstream model card must carry `MEASURED`, `PRE_GATE`, the KTH citation,
and the domain-gap note. KTH must not be described as a 5G-NR result.

# 11. Conclusion and Next Steps

S9 Phase 3 is complete at the role level: the measured dataset is verified,
audited, featured, classified, calibrated, and documented, with the leakage
finding and the grouped sensitivity analysis made explicit. The next steps are:

1. **S10 closes the simulation gate** then flip `official_e07_signoff` and run the
   official E07 sign-off.
2. **Tier 2 external validation:** St Andrews / MathWorks drone-bird subset,
   only after the KTH pipeline is green.
3. **AI track:** CNN/deep models on the same spectra and contract, with the
   grouped split preserved.

# Appendix A — Evidence and Commands

## A.1 Audit extract

- Rows: 130 ; segments: 75,868
- Splits (segments): train 57,868 ; val 9,000 ; test 9,000
- Rows spanning splits: 130
- Edge segments: 67
- Range: 5.660–194.340 m
- Pickle globals: numpy.core.multiarray._reconstruct, numpy.dtype, numpy.ndarray

## A.2 Environment

| Component | Version |
|---|---|
| python | 3.11.9 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| pandas | 3.1.1 |
| scikit_learn | 1.9.1 |
| matplotlib | 3.11.2 |
| platform | Windows-10-10.0.26300-SP0 |

## A.3 Selected hashes

| Artifact | SHA-256 |
|---|---|
| config | `2fa3f9de4d8e23f1...` |
| raw | `e3caa44ae92a5656...` |
| audit | `67acc3dc76a3e4a0...` |
| manifest | `cc4b3b78eda0b721...` |
| features | `3816d3b2e0e6181d...` |
| spectra_index | `7491a89e93b58915...` |
| spectra | `8843536cf0367823...` |
| metrics | `76848237ca96c814...` |
| limitations | `fc7fe26991948409...` |
| model_card | `a6921392daa0c7fb...` |
| readme | `e1542068126f5c3b...` |
| figure_fig_ablation | `15787653e4520bb0...` |
| figure_fig_class_distribution | `c5ae9eb98f672323...` |
| figure_fig_confusion_grouped | `4e675e6fa63a0aee...` |
| figure_fig_confusion_official | `96e996dc51cce50c...` |
| figure_fig_example_segment_sequence | `4d35f88985355b25...` |
| figure_fig_example_spectra | `663125cf0d960432...` |
| figure_fig_feature_distributions | `64caed0aa50f9316...` |
| figure_fig_model_comparison | `855401d5d3cf5f5e...` |
| figure_fig_per_class_f1 | `739ef28edfd34748...` |
| figure_fig_reliability | `4bd76cb49b3214e8...` |
| predictions_predictions_grouped_three_rf_full | `5354558516b9526f...` |
| predictions_predictions_grouped_three_svm_full | `a7fcb7983ec01043...` |
| predictions_predictions_official_binary_rf_full | `bac9c189844f3cdb...` |
| predictions_predictions_official_three_rf_full | `2fb21b3f98815f48...` |
| per_class_ci.json | `474dc625f2e6dab5...` |
| grouped_three_svm_full.json | `bb63728219f8ac3a...` |

## A.4 Figures

![KTH class support by official split.](figures_phase3/fig_class_distribution.png)

![Example centre-cell Doppler spectra.](figures_phase3/fig_example_spectra.png)

![Segment-sequence spectrogram stacks; the cadence is non-uniform, so this is
not a continuous STFT.](figures_phase3/fig_example_segment_sequence.png)

![Model comparison with 95% cluster-bootstrap intervals.](figures_phase3/fig_model_comparison.png)

![Per-class F1, official vs grouped.](figures_phase3/fig_per_class_f1.png)

# Appendix B — File Inventory

| Path | Purpose |
|---|---|
| `data/raw/KTH_77GHz_FMCW/data_SAAB_SIRS_77GHz_FMCW.npy` | Raw KTH record (not in git) |
| `data/processed/kth/audit.json` | Full audit, leakage finding, warnings |
| `data/processed/kth/kth_manifest.parquet` | Per-segment metadata, 75,868 rows |
| `data/processed/kth/kth_features.parquet` | AI evidence contract, 43 columns |
| `data/processed/kth/spectra/spectra_center.npy` | Centre-cell spectra (memmap) |
| `experiments/E07/config.yaml` | Reproducible configuration |
| `experiments/E07/metrics.json` | All results, CIs, calibration, ablations |
| `experiments/E07/figures/` | Report figures |
| `experiments/E07/model_card.md` | Intended use, out-of-scope, limitations |
| `experiments/E07/limitations.md` | Split, cadence, class, domain-gap caveats |
| `experiments/E07/manifest.json` | SHA-256 inputs/outputs, environment, commit |
| `tools/download_kth.py` | Resumable download + MD5 verification |
| `tools/run_e07_kth.py` | audit / features / train stages |

*Prepared by Mariam Mahmoud Elboray ; EchoEye ; S9 Micro-Doppler & STFT Unit ;
Phase 3 ; MEASURED, PRE-GATE.*
