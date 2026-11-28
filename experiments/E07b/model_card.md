# Model card — E07b St Andrews external validation (MEASURED, PRE-GATE)

## Model
- **Headline:** random forest (300 trees, balanced subsample) on 8 image-derived
  Doppler features (`8 columns used: {'clf__max_depth': None}`).
- **Baselines:** dummy, logistic regression, RBF-SVM.

## Intended use
- External check that the S9 micro-Doppler feature concept transfers to a second
  measured radar programme (three FMCW bands) without any retraining on KTH.

## Out of scope
- No 5G-NR claim (24/94/207 GHz FMCW ≠ 3.75 GHz passive bistatic).
- No localisation / deployment / real-time claim. No drone-type claim.

## Training data
- Image-derived features from 4,639 published spectrograms
  (official split: 4,184 train / 455 eval, trial-disjoint).

## Evaluation
- Official macro-F1: **0.844**
  (0.672–0.981) · ECE 0.070.
- Grouped re-split macro-F1: **0.684**
  (0.528–0.898) · ECE 0.131.

## Limitations
- Image-derived features (colour-map inversion approximation) — not raw IQ.
- **PRE-GATE:** `official_signoff=false` until S10.
- **Domain gap** mandatory on every reuse. Data: CC BY 4.0, cite the St Andrews /
  MathWorks project (Zenodo 18553708).
