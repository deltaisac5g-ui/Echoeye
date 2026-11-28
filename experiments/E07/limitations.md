# E07 limitations — KTH 77 GHz FMCW (MEASURED, PRE-GATE)

## 1) Split leakage is the headline caveat
- **130 of 130 measurement rows**
  contribute segments to more than one official split. The official segment-level
  split is therefore optimistic: segments from the same recording appear in train
  and test.
- Official macro-F1: **0.950**. Grouped-by-row macro-F1: **0.908**.
  The grouped number is the leakage-controlled estimate and is the one to quote for
  generalisation. Both are reported, never the official number alone.

## 2) Time cadence
- 256 azimuth samples span 15 ms, so fs_slow = **17066.667 Hz** and the
  Doppler resolution is **66.667 Hz**.
- Scan segments are ~100 ms apart on average (median
  0.1 s, p95 0.10319 s, max gap
  43.397 s). A stack of segment spectra is a
  **segment-sequence spectrogram**, not a continuous STFT.

## 3) Range cell
- The published segments are centred on the target; the primary analysis uses the
  centre cell (index 2). The max-power-cell variant is a sensitivity analysis, not
  a second primary result.

## 4) Edge and corner-reflector samples
- **67 segments** carry edge=1 (truncated azimuth). They are
  excluded from the primary evaluation; the edge-included ablation is reported.
- **3,280 corner-reflector
  segments** are excluded from the drone/bird/human task.

## 5) Class imbalance
- Drone: 58,768 segments ·
  bird: 7,792 ·
  human: 6,028.
- Human has only 11 measurement rows, so its grouped-by-row CIs are wide. Do not
  quote a single human F1 without the interval.

## 6) Domain gap (mandatory, never remove)
- KTH is an **active monostatic 77 GHz FMCW** radar with a mechanically scanned
  antenna. EchoEye is a **passive bistatic 3.75 GHz 5G-NR** radar. Same physics,
  different radar. These numbers do **not** prove performance on 5G-NR, do not
  localise a target, and are not a deployment claim.

## 7) Scope guards
- Classical baselines only (dummy, logistic regression, random forest, RBF-SVM);
  no CNN/PyTorch in this phase.
- **PRE-GATE:** the project-wide simulation gate (S10) is not closed, so
  `official_e07_signoff` is **false**. This is a role-level Phase 3 baseline.
- Licences: KTH data is CC BY 4.0; cite Karlsson (2022) and Zenodo 5896641.
