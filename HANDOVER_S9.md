# 📦 تسليم S9 — Micro-Doppler / STFT + عقد أدلة الـAI (SIM-05)

**المُراجع والمُدمج:** صاحبة دور S1 (بالتنسيق مع مراجعة خارجية) · **التاريخ:** 2026-11-21
**الحالة:** مقبول بعد إتمام هذا التوثيق — الشغل الأصلي لصاحبة دور S9 (تنظيف نظيف Clean-room، بدون نسخ من أي prototype — موثق في رأس الموديول)

> ملاحظة أمانة: هذا الملف أُنشئ لإكمال توثيق التسليم (كان النقص الوحيد في المراجعة النهائية) — المحتوى مأخوذ من الكود والاختبارات المتحقق منها بالأرقام، وباعتماد صاحبة دور S1.
>
> **تحديث Phase 2 (2026-11-27):** تم تسليم **نموذج المراوح الفيزيائي (Track C)** + E06 موسعة + 292 اختبار. التفاصيل الكاملة في **القسم 7** أدناه.
>
> **تحديث Phase 3 (2026-11-28):** تم تسليم **KTH / E07 (MEASURED, PRE-GATE)** — 330 اختبار. التفاصيل الكاملة في **القسم 8** أدناه.

---

## 1) اللي اتسلّم فعليًا

| الملف | بيعمل إيه | ليه محتاجاه |
|---|---|---|
| `src/echoeye/microdoppler/stft.py` | STFT (Hann، t=مركز النافذة) + الخصائص الثلاث (centroid/bandwidth/entropy) + مولّد البصمة الصناعية (rotor/no-rotor) | قلب S9 |
| `src/echoeye/microdoppler/features.py` | `build_features()` يستخرج الخصائص ويحفظ الـnpy ويرجع صف العقد · `write_features_parquet()` يكتب عقد أدلة الـAI (pyarrow) | تسليم الـAI |
| `src/echoeye/microdoppler/__init__.py` | بوابة الحزمة + القواعد الحاكمة الموثقة | — |
| `tests/test_s9_microdoppler.py` | **13 اختبار قبول** (منهم اختبارين يرفضان مدخلات فاسدة) | إثبات الصحة |
| `tools/demo_s9_microdoppler.py` | تشغيل كامل يكتب artifacts تجربة **E06** | العرض |
| `data/processed/features.parquet` | **3 صفوف × 23 عمود** (Phase 2 أضاف `f_bpf_hz` + rotor params + `window`) — عقد أدلة الـAI (rotor / no_rotor / real-L2) | مدخل تراك AI |
| `data/processed/spectrograms/*.npy` | الصور الثلاثة (float32) — مطابقة لـ`feature_path` في العقد | — |

## 2) التحقق (شرط القبول)

```bash
# إجراء التوليد الموثق أولًا (S4 → S5) — HANDOVER_S5 §7
python src/echoeye/channel/synthesis.py const_v
python src/echoeye/realism/pipeline.py
python -m pytest tests/ -q        # Phase 1: المتوقع 237 passed (Phase 2: 292)
```
**النتيجة الفعلية (Phase 1): 237 passed** (10 S1 + 27 S2 + 21 S3 + 79 S4 + 20 S5 + 34 S6 + 24 S7 + 9 S8 + 13 S9) — من checkout نظيف بعد التوليد.
**Phase 2:** 292 passed (نفس الـ237 + 15 KTH + 23 Rotor + 8 Integration + 6 S1 + 3 S9).
**Phase 3:** 330 passed (292 + 10 KTH audit + 10 KTH features + 18 KTH classify).
**عرض حي:** `python tools/demo_s9_microdoppler.py` → يطبع *"S9 ready — ablation green, AI contract written, domain gap shipped"* ويكتب `experiments/E06/`.

## 3) الأرقام المتفق عليها (الريفرنس: scene.yaml — متلمسش)

| الرقم | scene.yaml (الريفرنس) | S9 | الحالة |
|---|---|---|---|
| fs_slow | مشتق (S2 contract: dt=1ms) | **1000 Hz** | ✅ |
| rotor (targets[0].rotor) | blades=2 · rpm=6000 | **f_BPF = 2×6000/60 = 200 Hz** | ✅ مشتق من scene — ممنوع hard-code |
| fc_hz | 3.75e+09 | 3.75e+09 | ✅ |
| Doppler الرسمي للهدف | — | **+182.5 Hz** (median من مفتاح إجابات S4/S6) | ✅ متطابق مع التحقق الفيزيائي المستقل (±184 متوقع) |

## 4) قرارات مقفولة لازم الفريق يعرفها

1. **نافذة التحليل:** `nperseg=256 / overlap=128` على شبكة fs_slow=1000Hz → دقة ترددية **3.9Hz** ونافذة زمنية **256ms** — المقايضة موثقة وتنطبق على **كل مقارنة** (مفيش ablation عادل بمعاملات مختلفة — مقفول بالمنطق وباختبار).
2. **Nyquist الدوپلر ±500Hz:** توافقيات f_BPF: 1× (200) و2× (400) جوه النافذة، **3× (600) تعمل aliasing** — قيد تصميمي موثق، وسبب اختيار nperseg=256 مع fs_slow=1000.
3. **f_BPF يُقرأ من scene.yaml (targets[0].rotor) — ممنوع hard-code** — ومقفول باختبار `test_rpm_scaling_moves_f_bpf_proportionally` (RPM 6000→3000 يحرك الضفة 200→100Hz — بوابة الخطة).
4. **`domain_gap_note` حقل إلزامي في كل صف** — نصه الرسمي ثابت في `DOMAIN_GAP_NOTE` ومقفول باختبار `test_domain_gap_note_is_mandatory`: *"synthetic 5G-NR ≠ KTH 77GHz FMCW — never claim equivalence; KTH training is post-simulation-gate only"*.
5. **التسميات من مصدر مستقل:** `label`/`truth` تأتي من مصادر مستقلة — **ممنوع** الحزمة دي تولّد تسميات لنفسها (SEC principle).
6. **حماية المدخلات:** overlap سالب أو ≥ nperseg يرفض · ملف features فاضي يرفض (مقفول باختبارين).
7. **العقد الثلاثي للعرض:** rotor-synth / no-rotor-synth (ablation) / real-L2 (من `iq_L2.h5` الفعلي — تكامل end-to-end مع السلسلة).
8. **نتائج الـablation الرسمية:** BW = **138.75Hz (rotor) ضد 23.95Hz (no-rotor) = 5.8×** · entropy **0.343 ضد 0.167** · centroid النغمة النقية ±5Hz (بوابة الخطة).

## 5) طلبات من الفريق

- **تراك AI (بعد البوابة):** يقرأ `features.parquet` + `spectrograms/*.npy` — العقد جاهز، و`domain_gap_note` لازم ينتقل لأي model card ناتجة.
- **S4/S5:** أي تغيير في slow-time أو fs_slow لازم يتعلن — لأنه يكسر مقارنة الـablation (قاعدة: نفس المعاملات أو المقارنة غير عادلة).
- **الجميع:** أي تعديل مستقبلي على الحزمة يتكتب كاختبار + تحديث هذا الملف.

## 6) اللي خارج النطاق (مؤجل — بعد بوابة الـAI)

- تدريب فعلي على KTH (77GHz FMCW) — تراك AI مع ذكر domain gap في كل نتيجة
- wing-model للطيور (الطير حاليًا يُمثَّل بالبلك فقط في الـablation)
- CNN/تدريب شبكات — يبدأ بـbaseline (SVM/RF) زي ما الخطة محددة
- نافذة تفاعلية للمقايضة (sliders) — نperseg/overlap حاليًا ثابتة في العقد

---

*مصادقة: 13 اختبار S9 PASSED · 237/237 إجمالي · عقد الأدلة متحقق منه مستقلًا · Domain gap إلزامي مقفول باختبار — Echo Hunters · نوفمبر 2026*

---

## 7) تحديث Phase 2 — نموذج المراوح الفيزيائي (Track C)

**التاريخ:** 2026-11-27 · **الفرع:** `phase2/s9-rotor` · **الحالة:** ✅ مسلَّم — 292/292 اختبار

### 7.1 الفكرة
Phase 1 كان `synth_rotor` toy (حامل + sidebands على ورق). Phase 2 استبدله بـ**scatterers فيزيائية لكل شفرة** فوق صدى S4 الحقيقي:

- `τ_i` = المسار البستاتيكي الدقيق `(|P+d_i−Tx| + |Rx−(P+d_i)| − |Tx−Rx|)/c` — **مفيش `cτ/2`**.
- `α_i = √σ_i/(rt_i·rr_i)·e^(−j2πfcτ_i)` — نفس ميزانية الرابط.
- الدوبلر intrinsic من تغيّر التأخير مع الزمن؛ مفيش إضافة Doppler منفصلة.
- المتغيرات: `blades` · `rpm` · `radius_m` · `pitch_deg` · rotor axis/yaw · عدد scatterers لكل شفرة.

### 7.2 اللي اتسلّم

| الملف | بيعمل إيه |
|---|---|
| `src/echoeye/microdoppler/rotor.py` | النموذج الفيزيائي + `RotorConfig` + `tip_velocity_mps` + `max_micro_doppler_hz` + `blade_pass_frequency_hz` + `config_from_scene` |
| `src/echoeye/channel/synthesis.py` | `echo_grid` + `synth_echo_multi_row` + `write_iq_h5(rotor=True)` → `iq_rotor.h5` منفصل؛ المسار الافتراضي bit-identical |
| `src/echoeye/realism/writer.py` | نقل `rotor_*` attrs + `sha256_scene` من الـparent عبر S5 |
| `src/echoeye/microdoppler/features.py` | `fs_slow` الفعلي + `f_bpf_hz` + rotor params + `window`؛ إصلاح split/recording |
| `tests/test_s9_rotor.py` | 23 اختبار فيزياء (v_tip / f_max / RPM / radius / pitch / bistatic delay / determinism) |
| `tests/test_s9_rotor_integration.py` | 8 اختبارات دمج (rotor record / noise fairness / S5 provenance / guards) |
| `tools/run_e06_rotor.py` | مولّد E06 الكامل: main L2 + RPM/pitch/radius sweeps + figures + metrics + manifest |
| `experiments/E06/` | `config.yaml` + `scene_rotor.yaml` (الـscene الفعلي، `enabled: true`) + `metrics.json` + `figures/` + `limitations.md` + `manifest.json` + `phase1_snapshot/` |

### 7.3 الأرقام المقاسة (SYNTHETIC)

**Main A — L2، 10 ثواني، نفس الـseed:**

| القياس | rotor | no-rotor | الفرق |
|---|---:|---:|---:|
| Spectral bandwidth | **207.63 Hz** | 134.87 Hz | **1.54×** |
| Entropy | 0.9108 | 0.8488 | +0.062 |
| Centroid | +0.026 Hz | −0.252 Hz | — |
| f_BPF measured | **199.36 Hz** | None (لا خط) | theory 200 Hz |
| v_tip / f_μD,max | 75.398 m/s / **1886.26 Hz** | — | Nyquist ±500 Hz → aliasing |

**RPM sweep (L0، 2s) — f_BPF theory vs measured / BW:**

| RPM | f_BPF theory | f_BPF measured | BW |
|---:|---:|---:|---:|
| 3000 | 100.0 | **99.73** | 150.44 Hz |
| 4500 | 150.0 | **149.72** | 219.17 Hz |
| 6000 | 200.0 | **199.52** | 267.28 Hz |
| 7500 | 250.0 | **250.18** | 256.18 Hz |

**Pitch sweep (6000 RPM):** BW = 267.28 / 266.16 / 259.63 / **209.83** Hz عند 0/15/30/45°.
**Radius sweep (6000 RPM):** BW = 183.99 / 276.12 / 267.28 / 247.12 Hz عند 0.06/0.09/0.12/0.15 m.

> **ملاحظة علمية:** BW مش monotonic مع RPM/radius بسبب **aliasing** عند `fs_slow=1000 Hz` — الرقم الفيزيائي ±1.89 kHz أكبر من Nyquist. ده موثق في `experiments/E06/limitations.md`، ومش "خطأ" في النموذج.

### 7.4 تغييرات العقود

- `RotorSpec`: `radius_m` (default 0.12، >0) · `pitch_deg` (0–90) · `enabled` (default false) · `blades` 1–8.
- `configs/scene.yaml`: `radius_m: 0.12` · `pitch_deg: 0.0` · `enabled: false`.
- `features.parquet`: بقى **23 عمود** — زاد `f_bpf_hz`, `rotor_blades`, `rotor_rpm`, `blade_radius_m`, `pitch_deg`, `window`, و`fs_slow` بقى القيمة الفعلية.
- إصلاح bug: `split` و`recording_id` بقوا من `split_for_label`/`recording_for_label` (مش substring `"rotor" in "no_rotor"`).

### 7.5 قرارات مقفولة

1. **Rotor OFF افتراضيًا** — `iq.h5` و`features.parquet` الأصليين متغيروش.
2. **`iq_rotor.h5` منفصل** + مستويات S5 في `data/processed/rotor/` — صفر regression.
3. **الضوضاء من body فقط** في مسار الـrotor، عشان الـablation يستخدم نفس noise realisation/level.
4. **E06 main على L2 (10s)** و**sweeps على L0 (2s)** — لعزل تأثير البارامتر عن impairments.
5. **Single-target `const_v` فقط**؛ أي multi-target rotor يترفض بـ`NotImplementedError`.

### 7.6 إعادة التوليد

```bash
# rotor record + S5 ladder + E06 (كامل، ~90s)
python tools/run_e06_rotor.py --config experiments/E06/config.yaml

# إعادة التحليل/الرسومات فقط (reuse iq_rotor/L2)
python tools/run_e06_rotor.py --config experiments/E06/config.yaml --skip-main

# الاختبارات
python -m pytest tests/ -q          # 292 passed
```

### 7.7 القيود (إلزامية في أي عرض)

- **Aliasing:** f_μD,max ≈ ±1.89 kHz مقابل Nyquist ±500 Hz — التوافقيات العليا وطرف الشفرة يعملوا aliasing.
- **RCS:** `rcs_sqm` ثابت (0.05 m²) ومقسوم على الشفرات، والـbody محتفظ بالـRCS الكامل — مش ميزانية RCS معايرة.
- **النموذج:** point scatterers عند طرف الشفرة؛ مفيش blade flex / aeroelasticity / body shadowing.
- **النطاق:** مفيش Sionna/PX4/KTH/measured data — كله SYNTHETIC.
- **Domain gap:** KTH (77 GHz FMCW) لسه Phase 3 / E07؛ التدريب الرسمي بعد بوابة Simulation. baseline PRE-GATE موثق في §8.

### 7.8 الاختبارات (292)

`16 S1 + 27 S2 + 21 S3 + 79 S4 + 20 S5 + 34 S6 + 24 S7 + 9 S8 + 16 S9 + 15 KTH + 23 Rotor + 8 Integration = 292`

### 7.9 الجاي

- **S10** Tracking/Dashboard، ثم **S11** Trust.
- **Phase 3 / E07:** KTH مع فريق AI بعد البوابة.
- **Phase 2 tracks أخرى:** Sionna RT (S4+S5) وPX4 (S2) — مسارات مستقلة، مش جزء من Track C.

**توقيع:** S9 Phase 2 مسلَّم — 292/292 · E06 كاملة · كل مخرج SYNTHETIC · domain gap في كل صف.

---

## 8) تحديث Phase 3 — KTH / E07 (MEASURED, PRE-GATE)

**التاريخ:** 2026-11-28 · **الفرع:** `phase3/s9-kth` · **الحالة:** ✅ دور S9 في Phase 3 مكتمل (PRE-GATE) — **330/330 اختبار**

### 8.1 اللي اتسلّم

| الملف | بيعمل إيه |
|---|---|
| `src/echoeye/datasets/kth_audit.py` | audit كامل: counts/labels/splits/edge/range/time + **split-leakage detection** |
| `src/echoeye/microdoppler/kth_features.py` | Doppler features (centre + max-power) + spectra memmap + AI evidence contract |
| `src/echoeye/microdoppler/kth_classify.py` | splits/models/calibration/cluster-bootstrap CIs/ablations + guards |
| `tools/download_kth.py` | تحميل resumable + MD5 verification |
| `tools/run_e07_kth.py` | مراحل `audit / features / train / report` |
| `tools/analyze_e07_predictions.py` | per-class cluster-bootstrap CIs من الـpredictions |
| `tools/build_e07_report.py` | يبني تقرير Phase 3 من `metrics.json` (MD) |
| `experiments/E07/` | config + metrics + 10 figures + limitations + model_card + manifest + predictions |
| `data/processed/kth/` | audit + manifest + kth_features.parquet (75,868×43) + spectra memmap + contract |
| `tests/test_s9_kth_audit.py` · `test_s9_kth_features.py` · `test_s9_kth_classify.py` | **38 اختبار جديد** |
| `docs/phase3/phase3_report.md` | المصدر النصي لتقرير Phase 3 — **الـPDF/.docx المبنيين والـfigures بيوزعوا منفصلين** (قرار صاحبة المشروع 2026-11-29، مش جزء من الحزمة) |

### 8.2 الداتا والأمان

- **KTH Drone/Bird/Human** — Zenodo 5896641 · **1,555,196,683 bytes** · MD5 `01d66ba7b1ccc04477a9e69b2813f251` (متطابق).
- الملف `.npy` object array/pickle → لودر whitelist-restricted فقط. الـglobals اللي اتحلت: `numpy.core.multiarray._reconstruct`, `numpy.dtype`, `numpy.ndarray` — مفيش أي كود تالت اتنفذ.
- **130 صف · 75,868 سيجمنت** · drone 58,768 · bird 7,792 · human 6,028 · CR 3,280 (مستبعد) · edge 67.
- fs_slow = 17,066.667 Hz · Δf = 66.667 Hz · cadence median 0.1 s (غير منتظم؛ p95 0.103 s، max gap 43.397 s).

### 8.3 أهم اكتشاف: split leakage

> **كل الـ130 صف بيوزّعوا segments على أكتر من split.** الـofficial split (column 5) segment-level، مش recording-level. ده يخلي رقم الـofficial متفائل.

- Official split: train 57,868 / val 9,000 / test 9,000 سيجمنت — بس كل صف موجود في أكتر من split.
- Grouped-by-row: 60/20/20 بالـrow، stratified by class، seed 42 → 67/22/22 صف.
- **القاعدة:** الـgrouped-by-row هو رقم الـgeneralisation اللي يتقال؛ الـofficial يتقرير كمرجع متفائل فقط.

### 8.4 الأرقام (RF, full features)

| التقييم | Macro-F1 | 95% CI | Measurement-level F1 | ECE |
|---|---:|---|---:|---:|
| Official segment-level | **0.950** | 0.922–0.966 | 0.929 | 0.012 |
| **Grouped-by-row (leakage-controlled)** | **0.908** | 0.774–0.977 | 0.967 | 0.006 |
| Binary drone vs bird (official) | **0.951** | 0.912–0.973 | 0.920 | — |
| Binary drone vs bird (grouped) | 0.886 | 0.721–0.987 | 0.950 | — |

- **SVM** official 0.952 [0.918, 0.973] · grouped 0.906 [0.725, 0.975] — الـCIs متداخلة؛ RF هو الـheadline للـcalibration/interpretability.
- **Per-class grouped:** drone 0.972 [0.932, 0.996] · bird 0.793 [0.470, 0.970] · human 0.958 [0.751, 0.973].
- **Ablations:** canonical3 0.813 · full 0.950 · maxpower3 0.814 · full+maxpower 0.950 · full+edge 0.951.
- **Calibration:** official ECE 0.012 · grouped ECE 0.006 · Brier 0.046/0.072 · log loss 0.084/0.165.

### 8.5 عقد الـAI

- `data/processed/kth/kth_features.parquet` — **75,868 × 43**: sample_id · label/target_class · split/edge · range/time · `center_*` + `maxpower_*` features · units · `data_status=MEASURED` · `gate_status=PRE_GATE_OWNER_DECISION` · `official_e07_signoff=false` · `domain_gap_note`.
- `data/processed/kth/spectra/spectra_center.npy` (75MB, memmap) + `spectra_index.parquet`.
- `experiments/E07/predictions_*.parquet` — held-out predictions للـheadline models.
- أي model card بعد كده لازم يحمل MEASURED + PRE-GATE + KTH citation + domain gap.

### 8.6 قرارات مقفولة

1. **Grouped-by-row هو رقم الـgeneralisation** — الـofficial مرجع متفائل بسبب segment-level leakage.
2. **Centre cell (index 2)** أساسي؛ max-power cell sensitivity فقط.
3. **CR مستبعد** من الـ3-class؛ **edge=1 مستبعد** من التقييم الأساسي ومُدرج في ablation.
4. **Classical baselines فقط** (dummy/logreg/RF/SVM) — مفيش CNN/PyTorch في Phase 3.
5. **PRE-GATE:** `official_e07_signoff=false` لحد ما S10 يقفل البوابة؛ ممنوع ادعاء إن الـofficial E07 اتعمل.
6. **MEASURED منفصل تمامًا** عن SYNTHETIC — مفيش لمس لـ`features.parquet` أو E06.
7. **scikit-learn** هو الاعتمادية الجديدة الوحيدة (مضافة في `requirements.txt`).

### 8.7 إعادة التوليد

```bash
python tools/download_kth.py --dest data/raw/KTH_77GHz_FMCW
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage audit
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage features
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage train
python tools/analyze_e07_predictions.py
python tools/build_e07_report.py
python -m pytest tests/ -q          # 330 passed
```

### 8.8 الاختبارات (330)

`16 S1 + 27 S2 + 21 S3 + 79 S4 + 20 S5 + 34 S6 + 24 S7 + 9 S8 + 16 S9 + 15 KTH + 23 Rotor + 8 Integration + 10 KTH audit + 10 KTH features + 18 KTH classify = 330`

### 8.9 الجاي

- **S10** يقفل بوابة Simulation → `official_e07_signoff=true` وإعادة تشغيل E07 الرسمي.
- **Tier 2:** St Andrews / MathWorks subset (5.7GB + 104MB codes) كتحقق خارجي — بعد KTH فقط.
- **AI track:** CNN على نفس الـspectra/contract مع الحفاظ على grouped split.
- **GitHub:** الـcommits جاهزة؛ الـpush محتاج remote URL.

**توقيع:** S9 Phase 3 مسلَّم (PRE-GATE) — 330/330 · KTH 75,868 سيجمنت · official 0.950 / grouped 0.908 · leakage موثق · domain gap في كل صف.

---

## 9) تحديث Tier 2 — St Andrews / MathWorks (E07b, MEASURED, PRE-GATE)

**التاريخ:** 2026-11-28 · **الفرع:** `phase3/s9-st-andrews` · **الحالة:** ✅ external validation مكتمل (PRE-GATE)

### 9.1 اللي ده إيه

تحقق خارجي من مفهوم الـS9 (3 features micro-Doppler) على **برنامج رادار تاني خالص**: St Andrews /
MathWorks — 3 نطاقات FMCW حقيقية (**24 / 94 / 207 GHz** — Blunderbuss/T220/Theseus) بمهمة
**drone/bird/clutter/noise**. والتريك: الـsubset المنشور (Zenodo 18553708، 5.7GB، CC BY 4.0) هو
**صور spectrograms معالجة** (51,032 صورة 512×512 jet) + label CSVs — مش raw IQ. فالـfeatures بتاعنا
بقت **image-derived**: عكس الـjet colormap بمصفوفة تجريبية → dB matrix → متوسط زمني → بروفايل سرعة →
نفس الـ3 features. كود MATLAB بتاعهم اتقري كتوثيق و**ما اتنفذش**.

### 9.2 الأرقام (RF, four-class, image-derived)

| التقييم | Macro-F1 | 95% CI | Meas.-level | ECE |
|---|---:|---|---:|---:|
| **Official split بتاعهم** (trial-disjoint: 273/24 تسجيل، صفر تسريب — متحقق آليًا) | **0.844** | 0.672–0.981 | 0.815 | 0.070 |
| **Grouped-by-trial re-split** (60/20/20 على 297 تسجيل) | **0.684** | 0.528–0.898 | 0.809 | 0.131 |
| Binary drone-vs-rest (RF): official 0.914 [0.802–0.985] · grouped 0.891 [0.822–0.941] | | | | |

- Baselines official: dummy 0.102 · logreg 0.654 · SVM 0.829 · RF **0.844**.
- Per-class official: drone 0.766 · bird **0.951** · clutter 0.659 · noise **1.000**.
- موديلاتهم العميقة (CNN على نفس الصور) منشورة بـ~91–99% — الـfeatures الكلاسيكية بتاعنا هي
  **المرجع الأدنى الصادق** للتحقق الخارجي، مش منافسة leaderboard.

### 9.3 اللي اتسلّم

| الملف | بيعمل إيه |
|---|---|
| `src/echoeye/datasets/standrews.py` | LUT تجريبي من الصور نفسها → عكس jet → dB → features + grouped split بالتسجيل + contract |
| `tests/test_s9_st_andrews.py` | 10 اختبارات (منها إثبات صحة عكس الـjet ومنع قصور الـtrials) |
| `tools/run_e07b_st_andrews.py` | مراحل features/train/report |
| `docs/phase3/tier2_triage.md` | تقييم الـ7 روابط + الـdecision matrix + نتايج E07b |
| `experiments/E07b/` + `data/processed/st_andrews/` | الأدلة كاملة |

### 9.4 قرارات مقفولة

1. **Image-derived features معلنة** في كل صف/artifact — مش ادعاء raw IQ.
2. **Trial-disjoint** في كل split — مفيش صورة من تسجيل في train وتاني في test.
3. الـSciDB الاتنين (DroneRFc-MM · Radar-acoustic) وMMA-UAV وTSMS: **not now** — مسبب لكل واحد في `tier2_triage.md`.
4. PRE-GATE زي E07 — `official_signoff=false` لحد S10.

### 9.5 الاختبارات

**330** (الـE07 كله) + **10** St Andrews = **340 passed** قبل تسليم Tier 2.

**توقيع:** Tier 2 external validation مسلَّم (PRE-GATE) — 4,639 صورة · official 0.844 / grouped 0.684 · binary 0.914 · الـdomain gap (3 نطاقات ≠ 5G) في كل صف.

---

## 10) جودة Phase 3 — bug-hunt + verification battery (2026-11-29)

فحص جودة شامل قبل التسليم (skills: bug-hunt + verify):

- **11 اختبار bug-hunt هجومي** جديد (`tests/test_s9_phase3_bughunt.py`): فحص السلوك المتطرف — bootstrap ناقص الفئات، truth بأغلبية مختلطة، ECE عند ثقة 1.0، truth ثابت، grayscale degenerate، ألوان خارج الـLUT، عينات صفرية، حلّ الـsoft-vote الموثق.
- **إصلاحان تحصينيان:** `scikit-learn>=1.4,<1.11` (يثبت `SVC(probability=True)`) · `run_e07b --stage features` بيتحقق من MD5 الأرشيف قبل أي استخراج.
- **وثيقتان سلوكان معلنان** (مش bugs): الـmeasurement-level بيستخدم **soft vote** (متوسط الاحتمالات) وقد يخالف أغلبية السيجمنتات · macro-F1 بيحسب الفئة الغايبة صفرًا (zero_division=0) — وكل الـsplits المنشورة فيها كل الفئات (support ظاهر في كل تقرير).
- **Verification battery** (سكريبت مستقل): كل هاش في `E07/manifest.json` و`E07b/manifest.json` **متطابق بايت-ببايت** · هاش عقد KTH وSt Andrews متطابق · كل الأرقام المقتبسة في HANDOVER/README/triage **مطابقة لـmetrics.json** · مفيش ملف من `data/raw/` متتبع · مفيش ملف متتبع فوق 20MB · مفيش باسورد الأرشيف في أي ملف متتبع.

**الحالة النهائية:** 352 اختبار أخضر (341 سابق + 11 regression) · كل الأدلة متحققة · جاهز للتسليم والـpush.
