# 🏹 EchoEye — المشروع النهائي (Final Project)

> **EchoEye is a passive bistatic radar: the 5G tower is the illuminator, we are the passive receiver.**

نموذج بحثي: رادار **سلبي ثنائي الاتجاه (Passive Bistatic ISAC)** بيحول أبراج 5G NR لشبكة استشعار
ترصد الطائرات المسيّرة — كشف، تصنيف، وحوكمة قرار. Python فقط، بدون MATLAB، على الـCPU.

⚠️ **ده الكود النهائي المستقل** — بيتبنى من الصفر جوه المجلد ده بالكامل.
المرجع الوحيد للمعايير والعقود هو `PLAN_COMPLETE.md`.

## التشغيل السريع

```bash
py -3.11 -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt
python -m pytest tests/ -v        # اختبارات القبول — كلها خضرا = المشروع سليم (351 حاليًا)
```

## الحالة الحالية (Phase 0 → 3)

| الدور | الملف | الحالة |
|---|---|---|
| S1 Config | `src/echoeye/config.py` + `configs/scene.yaml` | ✅ تحميل + تحقق عقد + فخ الترقيم العلمي مقفول باختبار · عقد rotor: `radius_m` / `pitch_deg` / `enabled` — **16 اختبار** |
| S2 Trajectory | `src/echoeye/motion/trajectory.py` + `data/processed/trajectory_*.parquet` + `tools/SIM_Kinematics_fixed.ipynb` | ✅ 6 مسارات + oracle + pytest أخضر — **27 اختبار** |
| S3 Waveform | `src/echoeye/nr/waveform.py` (ملف واحد) + `configs/nr_config.yaml` + `data/processed/tx_samples.npy` + `srs_*.npy` | ✅ OFDM loopback EVM 3.36e-16 + SRS beacon (272 RB, comb-2, سيمبل 13) — **21 اختبار** |
| S4 Channel (M1–M6 كاملة) | `src/echoeye/channel/` (geometry · doppler · link · echo_gt · synthesis · rejection) + `data/processed/echo_gt_*.parquet` + `iq.h5` + `apps/review_s4.py` | ✅ هندسة بستاتيكية + دوبلر اتجاهي + ميزانية رابط + تركيب صدى بتأخير كسري + **بوابة رفض** (cτ/2 و2v/λ مرفوضان آلياً) — **79 اختبار** |
| S5 Realism (L1→L3) | `src/echoeye/realism/` (awgn · hardware · clutter · metrics · pipeline · writer) + `configs/realism.yaml` + `data/processed/iq_{L1,L2,L3}.h5` + `s5_metrics.json` | ✅ سلّم الواقعية: ضوضاء حرارية + IQ/CFO/SFO (IRR 26dB مقاس) + clutter يخفي الهدف والـMTI يرجعه — **20 اختبار** |
| S6 DSP (Sync & Ĥ) | `src/echoeye/dsp/` (sync · channel_est · record · report) + `tests/test_s6_dsp.py` + `tools/demo_s6_dsp.py` + `s6_metrics.json` | ✅ NMSE<0.01 على L0 بالمقدّر البارامتري + timing matched-filter + مزامنة SFO⁻¹→CFO⁻¹ — **34 اختبار** |
| S7 Range–Doppler | `src/echoeye/dsp/range_doppler.py` + `tools/demo_s7_range_doppler.py` + `s7_metrics.json` + `s7_rd_map.png` | ✅ خريطة RD بمحاور متر/هرتز + CPI smearing + قانون ص29 — **24 اختبار** |
| S8 CFAR | `src/echoeye/detection/` + `tools/demo_s8_cfar.py` + `tools/run_s8_iq.py` | ✅ CA/OS-CFAR + Pd/Pfa مقاسة + Monte-Carlo — **9 اختبار** |
| S9 Phase 1 Micro-Doppler | `src/echoeye/microdoppler/stft.py` + `features.py` + `data/processed/features.parquet` | ✅ STFT + centroid/bandwidth/entropy + AI evidence contract + domain gap — **16 اختبار** |
| **S9 Phase 2 Rotor (E06)** | `src/echoeye/microdoppler/rotor.py` + `channel/synthesis.py` + `tools/run_e06_rotor.py` + `experiments/E06/` | ✅ **نموذج مراوح فيزيائي مدمج** في صدى S4 (افتراضيًا OFF) + `iq_rotor.h5` + S5 L1–L3 في `data/processed/rotor/` + E06 موسعة: **BW 207.63 vs 134.87 Hz (1.54×)** · **f_BPF مقاس 199.4 vs 200 theoretical** · RPM/pitch/radius sweeps · aliasing موثق — **23 + 8 اختبار** |
| **S9 Phase 3 KTH/E07 (MEASURED, PRE-GATE)** | `src/echoeye/datasets/kth_audit.py` + `microdoppler/kth_features.py` + `kth_classify.py` + `tools/run_e07_kth.py` + `experiments/E07/` + `data/processed/kth/` | ✅ KTH **130 صف / 75,868 سيجمنت** · audit كامل + **split leakage 130/130** · **official macro-F1 0.950 / grouped-by-row 0.908** · ECE 0.012/0.006 · تقرير Phase 3 كامل — **38 اختبار** |
| **الإجمالي: 351 اختبار قبول خضرا** (شامل Tier 2 St Andrews +10 · bug-hunt +11) | **⚠️ تشغيل:** `iq.h5` (~329MB) مش شامل في الـZIP — ولّده بـ`run_all.bat` أو `python src/echoeye/channel/synthesis.py const_v` ثم `python src/echoeye/realism/pipeline.py` · **KTH raw (1.5GB) مش في git** — نزّله بـ`python tools/download_kth.py` · **تحقق التسليم:** `python tools/verify_battery.py` يعيد التحقق من كل الهاشات والأرقام المقتبسة | |
| S10 Tracking/Dashboard · S11 Trust | — | 🔜 |

## S9 Phase 2 — Rotor Model (E06)

```bash
# rotor record + S5 levels + E06 artifacts (SYNTHETIC)
python tools/run_e06_rotor.py --config experiments/E06/config.yaml

# reuse an existing rotor record (analysis/figures only)
python tools/run_e06_rotor.py --config experiments/E06/config.yaml --skip-main
```

**الفكرة:** Phase 1 كان `synth_rotor` toy (حامل + sidebands). Phase 2 يستبدله بـ**scatterers فيزيائية لكل شفرة**:
`τ_i` من المسار البستاتيكي الدقيق، `α_i` من ميزانية الرابط، والدوبلر intrinsic من تغيّر التأخير — مفيش `cτ/2`.

**أرقام E06 (SYNTHETIC):**

| القياس | rotor | no-rotor | الفرق |
|---|---:|---:|---:|
| Spectral bandwidth | **207.63 Hz** | 134.87 Hz | **1.54×** |
| Entropy | 0.9108 | 0.8488 | +0.062 |
| f_BPF measured (main L2) | **199.4 Hz** | — | theory 200 Hz |
| v_tip / f_μD,max | 75.4 m/s / **1886 Hz** | — | Nyquist ±500 Hz → aliasing |

**القيود الموثقة:** aliasing عند `fs_slow=1000 Hz` · RCS ثابت مقسوم على الشفرات + body منفصل · الضوضاء محسوبة من body فقط لعدالة الـablation · sweeps على L0 (2s) والـmain على L2 (10s) · single-target `const_v` فقط.


## S9 Phase 3 — KTH / E07 (MEASURED, PRE-GATE)

```bash
# 1) raw KTH (1.5GB, مش في git) + MD5 verification
python tools/download_kth.py --dest data/raw/KTH_77GHz_FMCW

# 2) audit + features + E07 (كامل)
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage all

# 3) per-class CIs + تقرير Phase 3
python tools/analyze_e07_predictions.py
python tools/build_e07_report.py
```

**الفكرة:** KTH Drone/Bird/Human — 77 GHz FMCW · 130 صف · 75,868 سيجمنت. S9 يستخرج
centre-cell Doppler features (centroid/bandwidth/entropy + peak/noise/SNR/flatness) ويشغّل
E07 بكلاسيكال baselines (dummy/logreg/RF/SVM) مع calibration وcluster-bootstrap CIs.

> **أهم اكتشاف:** كل الـ130 صف بيوزّعوا segments على أكتر من official split — الـofficial split
> segment-level وليس recording-level. لذلك الرقم الرسمي متفائل، والـgrouped-by-row هو رقم
> الـgeneralisation اللي يتقال.

| التقييم (RF, full) | Macro-F1 | 95% CI | ECE |
|---|---:|---|---:|
| Official (segment-level) | 0.950 | 0.922–0.966 | 0.012 |
| **Grouped-by-row (leakage-controlled)** | **0.908** | 0.774–0.977 | 0.006 |
| Binary drone vs bird (official) | 0.951 | 0.912–0.973 | — |

**القيود:** 77 GHz FMCW monostatic ≠ 3.75 GHz passive bistatic 5G-NR (domain gap في كل صف) ·
PRE-GATE (`official_e07_signoff=false` لحد S10) · human 11 rows فقط · cadence ~10Hz غير منتظم ·
مفيش CNN/PyTorch في Phase 3 · التقرير المبني (PDF/DOCX) والرسومات **بيتوزعوا منفصلين** عن الحزمة (المصدر النصي: [`docs/phase3/phase3_report.md`](docs/phase3/phase3_report.md)).

### Tier 2 — St Andrews / MathWorks external validation (E07b)

تحقق خارجي على برنامج رادار تاني خالص: **24/94/207 GHz FMCW** — مهمة **drone/bird/clutter/noise**
من **صور spectrograms منشورة** (51,032 صورة؛ image-derived features معلنة — الـraw `.dat` مش جوه الـsubset).

| التقييم (RF four-class) | Macro-F1 | 95% CI |
|---|---:|---|
| Official split بتاعهم (trial-disjoint) | **0.844** | 0.672–0.981 |
| Grouped-by-trial re-split | **0.684** | 0.528–0.898 |
| Binary drone-vs-rest (RF) | **0.914 / 0.891** | official / grouped |

التقييم الكامل للـ7 روابط (ليه كل واحدة اتقبلت/اترفضت): [`docs/phase3/tier2_triage.md`](docs/phase3/tier2_triage.md).
الأدلة: `experiments/E07b/` + `data/processed/st_andrews/`. الفرع: `phase3/s9-st-andrews`.


## هيكل المجلدات

| المجلد | الغرض |
|---|---|
| `configs/` | سيناريوهات `scene.yaml` (كل تجربة بملف واحد موحد بـseed ثابت) |
| `src/echoeye/` | الكود: `motion/` `nr/` `channel/` `dsp/` `microdoppler/` `datasets/` `detection/` `realism/` — (`track/` و`security/` هما S10/S11، لسه) |
| `data/` | `raw/` (غير قابل للتعديل) · `processed/` · `manifests/` شاغرة — الـmanifests الفعلية جوه `experiments/*/manifest.json` |
| `experiments/` | تجارب E01–E11 (config + metrics + figures + manifest) |
| `results/` | مخرجات كل تجربة |
| `apps/` | الداشبورد (S10) |
| `tools/` | سكربتات التشغيل والمراجعة |
| `tests/` | اختبارات القبول لكل مرحلة |

📖 **دليل البداية الكامل: [GUIDE.md](GUIDE.md)** · 🐞 **المشاكل المعروفة وبنود القرار: [KNOWN_ISSUES.md](KNOWN_ISSUES.md)**


## S8 — CFAR Detection & Metrics

S8 now provides 2-D CA-CFAR and OS-CFAR, physical measurement-space
detection candidates, explicit Pd/Pfa metric helpers, automated tests,
and a reproducible 1,000-trial Monte-Carlo demo. See `HANDOVER_S8.md`
for the S7 interface, commands, validation and limitations.

## S8 real-IQ validation and Visual Studio Code

- Open this folder in Visual Studio Code; workspace tasks are defined in `.vscode/tasks.json`.
- The uploaded `iq_L1.h5`, `iq_L2.h5`, and `iq_L3.h5` records are included under `data/processed/`.
- Run the S8 unit tests: `python -m pytest tests/test_s8_cfar.py -v`.
- Run the real-IQ S8 evaluation: `python tools/run_s8_iq.py --level L2 --method os`.
- Evaluate cluttered L3 separately: `python tools/run_s8_iq.py --level L3 --method os`.
- Measured results and limitations: `results/s8/` (`real_iq_L2_os_report.json` — 6/6 blocks detected · `real_iq_L3_os_report.json` — **0/6 blocks**: the L3 target was not detected in the tested oracle gate, documented limitation) + `HANDOVER_S8.md` for the contract. A dedicated no-target capture is still missing, so a real noise-only Pfa on real IQ remains unmeasured (Monte-Carlo Pfa 0.0116 vs design 0.01 is the measured proxy).
