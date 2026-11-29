<p align="center">
  <img src="experiments/E06/figures/fig_spectrogram_ablation.png" width="760" alt="EchoEye — rotor vs no-rotor micro-Doppler spectrogram"/>
</p>

<h1 align="center">🏹 EchoEye</h1>

<p align="center">
  <b>Passive bistatic 5G‑NR radar — detect, classify & govern drone decisions</b><br/>
  رادار سلبي ثنائي بستاتيكي على 5G NR — كشف وتصنيف الطائرات المسيّرة وحوكمة القرار<br/>
  <i>Python 3.11 · CPU only · no MATLAB</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/tests-352%20passing-brightgreen" alt="352 tests passing"/>
  <img src="https://img.shields.io/badge/Python-3.11-blue" alt="Python 3.11"/>
  <img src="https://img.shields.io/badge/CPU--only-yes-lightgrey" alt="CPU only"/>
  <img src="https://img.shields.io/badge/status-PRE--GATE-orange" alt="PRE-GATE"/>
  <img src="https://img.shields.io/badge/stages-S1%E2%80%93S9-informational" alt="S1–S9"/>
</p>

---

## 📡 What is EchoEye?

<div dir="rtl">

**EchoEye** نموذج بحثي لرادار **سلبي ثنائي (Passive Bistatic ISAC)**: برج الـ5G هو المُرسِل غير المتعاون، وإحنا المستقبل السلبي. المشروع بيبني السلسلة كاملة — من الـwaveform والهندسة البستاتيكية، للـDSP والكشف، لتصنيف الـmicro‑Doppler وحوكمة القرار — بالكامل بـPython وعلى الـCPU، بدون MATLAB.

ده **الكود النهائي المستقل (S1 → S9)**. كل رقم منشور هنا متحقق آليًا من ملفات `metrics.json`، والتحقق الكامل بيتم بأمر واحد: `python tools/verify_battery.py` (68 فحص). التوثيق الرسمي لكل دور في ملفات `HANDOVER_*.md`.

</div>

```text
S1 Config ──► S2 Trajectory ──► S3 5G-NR OFDM ──► S4 Bistatic Channel ──► S5 Realism L0–L3
   ──► S6 Sync & Channel Estimation ──► S7 Range–Doppler ──► S8 CFAR
   ──► S9 Micro-Doppler (STFT → physical rotor → KTH / St Andrews)
   ──► S10 Tracking/Dashboard · S11 Trust          (next)
```

## 🖼 Evidence at a glance

<p align="center">
  <img src="s9_microdoppler_features.png" width="760" alt="S9 micro-Doppler features"/>
</p>

<table align="center">
  <tr>
    <td align="center"><img src="experiments/E06/figures/fig_bw_vs_rpm.png" width="360"/><br/><sub><b>E06</b> — bandwidth vs RPM: the f<sub>BPF</sub> law, measured</sub></td>
    <td align="center"><img src="experiments/E07/figures/fig_confusion_grouped.png" width="360"/><br/><sub><b>E07</b> — KTH confusion matrix (grouped-by-row)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="experiments/E07/figures/fig_reliability.png" width="360"/><br/><sub><b>E07</b> — reliability / calibration</sub></td>
    <td align="center"><img src="data/processed/s7_rd_map.png" width="360"/><br/><sub><b>S7</b> — range–Doppler map (metres × hertz)</sub></td>
  </tr>
</table>

## ✅ Stage status

| Stage | Deliverable | Tests |
|---|---|---:|
| **S1** Config | `scene.yaml` contract + strict validation | 16 |
| **S2** Trajectory | 6 deterministic 3‑D tracks (ΔL geometry) | 27 |
| **S3** Waveform | 5G‑NR OFDM + SRS beacon (loopback EVM 3.4e‑16) | 21 |
| **S4** Channel | Bistatic geometry · delay/Doppler · fractional‑delay echo | 79 |
| **S5** Realism | AWGN → IQ/CFO/SFO → clutter (L0–L3 ladder) | 20 |
| **S6** DSP | Sync + channel estimation (NMSE < 0.01) | 34 |
| **S7** Range–Doppler | RD map in metres/Hz + CPI smearing | 24 |
| **S8** CFAR | CA/OS‑CFAR · Pd/Pfa · Monte‑Carlo | 9 |
| **S9 Phase 1** | STFT + micro‑Doppler features + AI evidence contract | 16 |
| **S9 Phase 2** | Physical rotor model over the real S4 echo (E06) | 31 |
| **S9 Phase 3** | KTH/E07 + Tier 2 St Andrews/E07b + adversarial bug‑hunt | 75 |
| **Total** | | **352** |

## 📊 Key results

### S9 · Phase 2 — rotor ablation (SYNTHETIC, E06)

| Metric (main L2, 10 s) | Rotor | No rotor |
|---|---:|---:|
| Spectral bandwidth | **207.63 Hz** | 134.87 Hz |
| Entropy | 0.911 | 0.849 |
| f<sub>BPF</sub> measured / theory | **199.4 / 200 Hz** | — |
| Tip micro‑Doppler | 1886 Hz — Nyquist ±500 Hz → aliasing documented | — |

### S9 · Phase 3 — KTH drone/bird/human (MEASURED, PRE‑GATE, E07)

| Evaluation (RF, full features) | Macro‑F1 | 95% CI | ECE |
|---|---:|---|---:|
| Official segment‑level split | 0.950 | 0.922–0.966 | 0.012 |
| **Grouped‑by‑row (leakage‑controlled)** | **0.908** | 0.774–0.977 | **0.006** |
| Binary drone vs bird | 0.951 / 0.886 | official / grouped | — |

> **Key finding:** all **130/130** measurement rows contribute segments to more than one official split — the published split is segment‑level, so the official score is optimistic. **Grouped‑by‑row is the generalisation number to quote.**

### S9 · Tier 2 — St Andrews / MathWorks external validation (MEASURED, PRE‑GATE, E07b)

4,639 published spectrogram images · 297 trials · 24 / 94 / 207 GHz FMCW · drone/bird/clutter/noise · features **image‑derived** (declared).

| Evaluation (RF four‑class) | Macro‑F1 | 95% CI |
|---|---:|---|
| Official trial‑disjoint split | **0.844** | 0.672–0.981 |
| Grouped‑by‑trial re‑split | **0.684** | 0.528–0.898 |
| Binary drone‑vs‑rest | 0.914 / 0.891 | official / grouped |

## 🚀 Quick start

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate                    # Windows
pip install -r requirements.txt

# Large IQ records are not committed (deterministic, same seed → same bytes)
run_all.bat                               # generates iq.h5 + L1–L3 ladder, then runs the suite

# Acceptance suite
python -m pytest tests/ -q                # 352 passed

# Independent handover verification — every hash + every quoted number
python tools/verify_battery.py            # 68/68 PASS
```

<details>
<summary><b>KTH / E07 full re‑run (1.5 GB raw, MD5‑verified)</b></summary>

```bash
python tools/download_kth.py --dest data/raw/KTH_77GHz_FMCW
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage all
python tools/analyze_e07_predictions.py
python tools/build_e07_report.py
```

</details>

<details>
<summary><b>Rotor experiment E06 (SYNTHETIC, ~90 s)</b></summary>

```bash
python tools/run_e06_rotor.py --config experiments/E06/config.yaml
python tools/run_e06_rotor.py --config experiments/E06/config.yaml --skip-main   # reuse the record
```

</details>

## 🗂 Repository map

| Path | Purpose |
|---|---|
| `src/echoeye/` | Library: `motion/ nr/ channel/ dsp/ realism/ detection/ microdoppler/ datasets/` |
| `configs/` | `scene.yaml` (single source of numbers) · `nr_config.yaml` · `realism.yaml` |
| `data/processed/` | Ground truth, trajectories, contracts, tracked evidence (big IQ files regenerated) |
| `experiments/` | E06 · E07 · E07b — config + metrics + figures + manifest |
| `tests/` | 352 acceptance tests, 20 files |
| `tools/` | Generators, live demos, `verify_battery.py` |
| `docs/phase3/` | Phase‑3 Markdown report + Tier‑2 triage |

## 📚 Documentation

| Document | Content |
|---|---|
| [`GUIDE.md`](GUIDE.md) | Daily guide (Arabic) |
| [`AGENTS.md`](AGENTS.md) | Governing rules for any contributor |
| [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) | Open adjudication items + documented limitations |
| [`HANDOVER_S9.md`](HANDOVER_S9.md) | **S9 official handover** (Phase 1 → 3, all numbers) |
| `HANDOVER_S3.md` … `HANDOVER_S8.md` | Per‑stage handovers |
| [`docs/phase3/phase3_report.md`](docs/phase3/phase3_report.md) | Phase‑3 report source (built PDF/DOCX distributed separately) |
| [`docs/phase3/tier2_triage.md`](docs/phase3/tier2_triage.md) | Why each of the 7 external datasets was accepted/rejected |
| [`experiments/E06/README.md`](experiments/E06/README.md) | E06 record |
| [`experiments/E07/README.md`](experiments/E07/README.md) | E07 record |
| [`experiments/E07b/README.md`](experiments/E07b/README.md) | E07b record |

## ⚠️ Limits & governance

- **Domain gap (declared in every row):** synthetic 3.75 GHz passive bistatic ≠ KTH 77 GHz FMCW monostatic ≠ St Andrews 24/94/207 GHz image‑derived. Same micro‑Doppler physics, different radar — never claimed equivalent.
- **PRE‑GATE:** `official_e07_signoff = false` until S10 closes the simulation→AI gate. Classical baselines only — no CNN/PyTorch yet.
- **Aliasing:** tip micro‑Doppler ≈ ±1.89 kHz vs Nyquist ±500 Hz (`fs_slow = 1 kHz`) — a documented design constraint, not a model error.
- **Detection ≠ classification:** CFAR outputs measurement‑space candidates; typing is S9's job.
- **No `c·τ/2`:** all ranges derive from the bistatic path difference `ΔL = |Tx→T| + |T→Rx| − |Tx→Rx|` (enforced by an automated rejection gate).

---

<p align="center">
  <sub><b>Echo Hunters</b> · November 2026 · every published number is verified by <code>tools/verify_battery.py</code></sub>
</p>
