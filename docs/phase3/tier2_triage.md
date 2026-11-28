# Tier 2 triage — St Andrews / MathWorks (E07b external validation)

**Date:** 2026-11-28 · **Role:** S9 · **Status:** triage passed → GO · **Branch:** `phase3/s9-st-andrews`
**Gate:** PRE-GATE (same as E07 — `official_signoff=false` until S10 closes the project gate)

## 1) What the dataset is (from the authors' own code — read, never executed)

Source: Zenodo **18553708** (CC BY 4.0) — University of St Andrews / MathWorks
"Radar Drone Classification Project".

Three **real FMCW radar bands**, recorded simultaneously over the same trials:

| Band | Radar | fc (from λ) | chirp period | range bins | range res |
|---|---|---:|---:|---:|---:|
| 24 GHz | Blunderbuss | λ=12.5 mm | **200 µs** (5 kHz slow-time) | 512 | 0.6 m |
| 94 GHz | T220 | λ=3.2 mm | **77.269 µs** (≈12.94 kHz) | 1024 | 0.2 m |
| 207 GHz | Theseus | λ=1.4 mm | **67.58 µs** (≈14.80 kHz) | 4096 | 0.075 m |

**Modality correction (after archive inventory, 2026-11-28):** the 5.7 GB
`MathWorks-project-dataset.7z` does **not** contain raw `.dat` IQ — it contains
the project's **processed micro-Doppler spectrogram images**:
`drone_project/data/<24|94|207>GHz/<drone|bird|clutter|noise|non-drone>/interval_0.25_wd_256/<trial>/<i>.png`
(51,032 real images, 512×512, jet colourmap of the dB TF matrix, clim
`[-60, -10] dB`, velocity axis `v = −f·λ/2`), plus label CSVs
(`all_label_binary.csv` 51,032 rows, `train_4cls.csv` 4,184 / `eval_4cls.csv` 455,
train/eval **trial-disjoint**: 273 vs 24 trials, zero shared trials) and a
`simulation/` folder. Their raw-processing chain (uint16 → range FFT →
slow-time Gauss-256 STFT) is read from their MATLAB code as **documentation
only, never executed**.

Labels (CSVs shipped in their repo, `matlab_data_processing/labels/`):

| CSV | rows | columns |
|---|---:|---|
| `gen_micro_doppler_24GHz.csv` (drone) | 58 | filename · range_start m · range_end m · pattern (hover/rotate) |
| `gen_micro_doppler_94GHz.csv` (drone) | 56 | same |
| `gen_micro_doppler_207GHz.csv` (+supp) | 44+13 | same |
| `24GHz_bird.csv` / `94GHz_bird.csv` / `207GHz_bird.csv` | 64/58/60 | filename · range_start m · range_end m |
| `cluster24/94/207GHz.csv` | 6/3/3 | filename · range m · duration ("40s") |
| `noise24/94/207GHz.csv` | 8/3/5 | filename · range m · duration |

Their task set (from `constant.py`): **binary drone/non-drone · 5-drone-type · four-class
`drone / bird / clutter / noise`** — directly matches the EchoEye drone-vs-bird mission.

## 2) Match assessment vs S9 Phase 3 (E07/KTH)

| Criterion | KTH | St Andrews/MathWorks |
|---|---|---|
| Real radar, real flights | ✅ 77 GHz FMCW | ✅ 24/94/207 GHz FMCW, field trials |
| micro-Doppler spectrogram chain | ✅ per 15 ms segment | ✅ per 0.25 s window (their own pipeline) |
| Classes usable by EchoEye | drone/bird/human | drone/bird/clutter/noise |
| Raw IQ available | ✅ (via object array) | ✅ raw `.dat` uint16 streams |
| Labels independent of us | ✅ published splits | ✅ published CSVs |
| License | CC BY 4.0 | CC BY 4.0 |
| Domain gap vs EchoEye 5G | 77 GHz vs 3.75 GHz | 24/94/207 GHz vs 3.75 GHz (wider, same argument) |

**Verdict: MATCH → build E07b "external validation" with the same pipeline shape as E07.**

## 3) Decision matrix (weighted, from the Tier-1 review — max 180)

Criteria: micro-Doppler relevance 5 · class fitness 4 · feasibility 4 · license 3 · complementarity 2

| Option | Score | Decision |
|---|---:|---|
| **MathWorks subset (this one)** | **162** | **GO — Tier 2 now** |
| St Andrews raw tars (39 GB) | 141 | fallback — only if subset lacks a band/class |
| TSMS-Drone (Figshare) | 116 | Tier 3 — sample only |
| Radar-acoustic (SciDB 36809) | — | **NOT NOW**: 1.61 GB, AWGN-injected signals, no documented class structure, single-author minimal metadata |
| DroneRFc-MM (SciDB j00173.00094) | — | **NOT NOW for S9**: 70.42 GB multimodal (PTZ/fisheye cams, USRP RF 2.45 GHz, LiDAR, Arbe Phoenix 77–81 GHz **point-cloud**, mic array), 6 DJI drones only — **no birds, no micro-Doppler spectrograms** → relevant to S8/S10 detection/tracking, not S9 classification |
| MMA-UAV (IEEE DataPort) | 50 | excluded — subscription + no radar micro-Doppler |

## 4) Requirements (PRD-lite, requirements-engineer)

**FR**
1. Download `MathWorks-project-dataset.7z` (5.7 GB, MD5 `db33dc1a6acc51feecd5bae45b050496`), verify hash, extract with the published password (published openly by the authors in their README).
2. Safe read-only handling: the authors' MATLAB code is **read as documentation, never executed**.
3. Feature source = their published spectrogram PNGs (512×512, jet colourmap, clim `[-60, -10] dB`): invert the colour map to a dB matrix (empirical LUT calibrated from the images themselves), time-average to a velocity profile, then compute the S9 three features (+ peak/noise/SNR/flatness) on the velocity axis — **image-derived features, honestly labelled as such**.
4. Labels from the authors' CSVs (`train_4cls.csv` 4,184 / `eval_4cls.csv` 455, four-class `drone/bird/clutter/noise`, columns `filename · drone_1_else_0 · drone_model · radar_freq · four_cls`); binary drone-vs-rest derived from the same rows (no extra processing).
5. Contract per row: `source_dataset=st_andrews_mathworks` · band (24/94/207 GHz) · trial · `data_status=MEASURED` · `gate_status=PRE_GATE_OWNER_DECISION` · `official_signoff=false` · `domain_gap_note` (24/94/207 GHz FMCW ≠ 3.75 GHz passive bistatic 5G-NR).
6. Splits: **primary = their official trial-disjoint train/eval** (273/24 trials, verified zero shared trials) · **secondary = our grouped-by-trial 60/20/20** over the union (E07 rule applied from day one).
7. E07b artifacts: config + metrics + figures + limitations + model card + manifest + predictions, all under `experiments/E07b/`.

**NFR**
- CPU-only, no new project dependencies (NumPy/SciPy/pandas/sklearn already in requirements).
- Same models/protocol as E07 (dummy/logreg/RF/SVM, tune→select→refit→test-once, cluster bootstrap by trial).
- Deterministic: fixed seeds; hashes for every artifact.
- Raw `.dat` files never committed to git.

**Edge cases**
- Unknown band suffix in a `.dat` name → reject · range window wider than bins → clip+warn ·
  empty window after filtering → refuse · password-protected archive that fails to open → stop with the published password documented ·
  class with <3 trials → grouped split refuses (E07 rule).

## 5) Out of scope

- The authors' CNNs / MATLAB execution · the 24.5 GB `MathWorks-Subset.tar.xz` · the 39 GB raw tars ·
  DroneRFc-MM / Radar-acoustic / TSMS / MMA-UAV (documented above).

## 6) E07b results (RF, four-class, image-derived features)

| Evaluation | Macro-F1 | 95% CI | Meas.-level F1 | ECE |
|---|---:|---|---:|---:|
| **Official trial-disjoint split** (4,184 train / 455 eval) | **0.844** | 0.672–0.981 | 0.815 | 0.070 |
| **Grouped-by-trial re-split** (60/20/20 over 297 trials) | **0.684** | 0.528–0.898 | 0.809 | 0.131 |

- Baselines (official): dummy 0.102 · logreg 0.654 · SVM 0.829 · RF **0.844**.
- Binary drone-vs-rest (RF): **0.914** official [0.802–0.985] · **0.891** grouped [0.822–0.941].
- Per-class official F1: drone 0.766 · bird **0.951** · clutter 0.659 · noise **1.000**.
- The authors' deep models (CNNs on the same images) published ~91–99% four-class
  accuracy — our classical 8-feature vector is the honest lower reference, and the
  value is the external check, not a leaderboard.

**Reading:** the S9 feature concept (centroid/bandwidth/entropy family) transfers to a
second measured radar programme with zero retraining: near-perfect noise separation,
strong bird recognition, and drone-vs-rest ≈ 0.9 — while four-class discrimination of
clutter is the hard part, exactly where the wide CI warns us to stop claiming.

Artifacts: `experiments/E07b/` (config · metrics · 6 figures · limitations · model card ·
manifest · predictions) · contract: `data/processed/st_andrews/st_andrews_features.parquet`.
