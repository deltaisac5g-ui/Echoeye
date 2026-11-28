# Model card — E07 KTH micro-Doppler classifier (MEASURED, PRE-GATE)

## Model
- **Headline model:** random forest (300 trees, balanced subsample), full centre-cell
  Doppler feature set (8 features).
- **Secondary baselines:** dummy, logistic regression, RBF-SVM with Platt scaling.
- **Hyper-parameters (headline):** `{"clf__max_depth": 20}`.
- **Trained on:** KTH 77 GHz FMCW segments, official train split, refit after
  train+val selection. Test split was touched once.

## Intended use
- Research baseline for drone/bird/human micro-Doppler classification on the KTH
  dataset; a bridge to the AI track's measured-data work.
- Appropriate for comparing feature sets, classifiers, calibration, and split
  policies under a documented protocol.

## Out of scope
- **No 5G-NR claim.** 77 GHz FMCW monostatic ≠ 3.75 GHz passive bistatic OFDM.
- No localisation, tracking, deployment, safety-critical, or real-time claim.
- No fine-grained drone-model identification claim (D1–D6 support is descriptive).
- No CNN/deep-learning claim in this phase.

## Training data
- 130 measurement rows · 75,868 segments ·
  drone 58,768 ·
  bird 7,792 ·
  human 6,028.
- Corner reflector excluded from the 3-class task; edge segments excluded from the
  primary evaluation.

## Evaluation
- Official segment-level macro-F1: **0.950**
  (95% CI 0.922–
  0.966).
- Grouped-by-row macro-F1: **0.908**
  (95% CI 0.774–
  0.977).
- Measurement-level macro-F1: official
  0.929 ·
  grouped 0.967.
- Calibration: ECE official 0.012 ·
  grouped 0.006; Brier and reliability tables
  are in `metrics.json`.

## Calibration
- Random forest probabilities are leaf frequencies; logistic regression is softmax;
  SVM uses Platt scaling (libsvm internal CV). Reliability tables and bin counts are
  shipped in `metrics.json`; do not describe the model as calibrated without them.

## Limitations
- Every measurement row spans >1 official split; the official number is optimistic.
  Quote the grouped-by-row result for generalisation.
- Human support is 11 rows; intervals are wide.
- Segment-sequence cadence is ~10 Hz and non-uniform; not a continuous STFT.
- **Domain gap** (77 GHz FMCW vs 3.75 GHz passive 5G-NR) is mandatory on every reuse.
- **PRE-GATE:** `official_e07_signoff=false` until S10 closes the simulation gate.

## Licence / citation
- Data: CC BY 4.0, A. Karlsson, Zenodo 5896641, 2022 IEEE Radar Conference.
- Code: this repository's licence.
