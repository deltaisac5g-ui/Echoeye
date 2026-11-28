# E07b limitations — St Andrews/MathWorks external validation (MEASURED, PRE-GATE)

## 1) Feature modality
- The published subset ships **spectrogram images**, not raw IQ. Features here are
  **image-derived**: jet colourmap inverted to a dB matrix (clim [-60, -10]), then the
  S9 three features on the time-averaged velocity profile.
- Colour inversion is an approximation (empirical LUT, mean match distance
  14.35); pixels clamped at the clim floor carry no exact dB.

## 2) Splits
- The authors' official split is **trial-disjoint** (verified: 273 train / 24 eval trials,
  zero shared) — so it is already leakage-controlled, unlike the KTH published split.
- Our grouped-by-trial re-split (60/20/20, stratified, seed 42) is the
  sensitivity that uses more of the data; both are reported.

## 3) Domain gap (mandatory)
- Active monostatic FMCW at 24/94/207 GHz (Blunderbuss/T220/Theseus) ≠ 3.75 GHz
  passive bistatic 5G-NR. No equivalence, no 5G claim, no localisation claim.

## 4) Scope
- Classical baselines only (dummy/logreg/RF/SVM). The authors' deep models are the
  published upper reference (their four-class accuracies ~91–99% with CNNs).
- **PRE-GATE:** `official_signoff=false` until S10 closes the project gate.

## 5) Class structure
- Four-class = drone / bird / clutter / noise (image-balanced by the authors:
  {'clutter': 1183, 'drone': 1170, 'noise': 1158, 'bird': 1128}).
- The binary drone-vs-rest task is derived from the same rows — no extra images.
