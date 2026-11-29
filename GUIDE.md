# 📖 دليل البداية — المشروع النهائي EchoEye

إزاي تستخدم الدليل: ده المرجع اليومي للشغل جوه `final project/`. قبل أي مرحلة جديدة اقرأ
قسمها هنا. المرجع التفصيلي: `PLAN_COMPLETE.md` (ملف الخطة الكاملة — بيتوزع من قايدة الفريق بشكل منفصل).

> **الحالة الحالية (2026-11-29):** S1–S9 + **S9 Phase 2 (Rotor)** + **S9 Phase 3 (KTH/E07 + Tier 2 St Andrews/E07b)** مقفولة — **351 اختبار قبول خضرا**
> (330 + 10 St Andrews + 11 bug-hunt).
> الجاي: S10 (Tracking/Dashboard) ثم S11 (Trust). Phase 3 S9 = KTH 77 GHz FMCW (MEASURED, PRE-GATE) — مفيش CNN/PyTorch.
> 🔍 قبل التسليم أو بعد أي regen: `python tools/verify_battery.py` — 68 فحص مستقل (هاشات + كل رقم مقتبس).
> ⚠️ قبل أول pytest: `data/processed/iq.h5` (~329MB) مش شامل في الـZIP — انسخه من حزمة S4
> أو ولّده من `synthesis.py` (موثق في `HANDOVER_S5.md`). KTH raw (1.5GB) مش في git — نزّله بـ`tools/download_kth.py`.

---

## ⚙️ 0) البيئة (مرة واحدة)

```bash
cd "final project"
py -3.11 -m venv .venv          # Python 3.11 فقط — مش 3.12/3.13
.venv/Scripts/activate
pip install -r requirements.txt # ممنوع تثبيت أي حاجة خارج الملف ده
python -m pytest tests/ -v      # كلها خضرا قبل أي شغل جديد
```

**قواعد البيئة الإلزامية:** Python + CPU فقط · MATLAB ممنوع · Sionna/PX4/GNU Radio/OAI
مش جزء من Track C (S9 Rotor)؛ لو دخلوا في مساراتهم تبقى كل واحدة في `.venv` منفصل.

---

## 🔗 عقود البيانات الستة (سلسلة التسليم)

كل مرحلة تسلّم ملف واحد موثق للتالي — ممنوع تجاوز العقد:

```
configs/scene.yaml → data/processed/trajectory.parquet → data/processed/iq.h5
                   → data/processed/detections.parquet → data/processed/tracks.parquet
                   → data/manifests/manifest.json
```

| الملف | من | الغرض |
|---|---|---|
| `scene.yaml` | S1 | كل الأرقام في مكان واحد + seed |
| `trajectory.parquet` | S2 | الحقيقة المرجعية (زمن، موضع، سرعة لكل هدف) |
| `iq.h5` | S4/S5 | الصدى الخام + حقول المصدر (sensor_id, capture_id, sha256) |
| `detections.parquet` | S8 | مرشحات كشف (مترشحين — مش نوع مصنف) |
| `tracks.parquet` | S10 | مسارات + مصفوفة التغاير + الثقة + الحالة |
| `manifest.json` | S11 | التحقق قبل أي تشغيل: hashes + license + config + model_version |

**قاعدة الوراثة:** الـimport الرسمي هو `from echoeye.config import load_scene` —
ممنوع أي مرحلة تقرأ `scene.yaml` بنفسها.

---

## 🛡️ القواعد الحاكمة (ممنوع كسرها — وفيها اختبارات)

1. **Passive Bistatic: ممنوع `R = cτ/2`.** المسار `ΔL = |برج→هدف| + |هدف→مستقبل| − |برج→مستقبل|`
   — واختبار آلي هيرفض أي كود يستخدم صيغة المونوستاتيك.
2. **الترقيم العلمي في YAML بإشارة:** اكتب `3.75e+09` — أما `3.75e9` بيتقرأ **نصًا**
   والـS1 بيرفضه برسالة واضحة (مقفول باختبار).
3. **الفيزياء قبل الـAI:** ممنوع التدريب الرسمي على KTH قبل ما كل اختبارات
   الفيزياء تبقى خضرا وبوابة الدكتور تتخطى. أي تشغيل قبل البوابة يتوسم
   **PRE-GATE** و`official_e07_signoff=false` — زي Phase 3 baseline الحالي.
4. **SYNTHETIC vs MEASURED:** كل شاشة وكل نتيجة عليها لافتة مصدر — للأبد.
5. **كل رقم له وحدة + إطار إحداثي + زمن + مصدر.** ممنوع دمج مقاييس من مصادر مختلفة
   في "دقة" واحدة.
6. **التكرار:** نفس الـseed = نفس النتيجة. كل تجربة مؤرشفة بـconfig + seed + metrics + manifest + hashes.
7. **ممنوع تحديد موضع 3D** من delay/Doppler لوحدهم (ellipse مش نقطة) — التتبع في
   measurement space.
8. **بوابة الثقة (S11):** حتمية — replay/tamper مثبت = UNTRUSTED حتى لو الـAI واثق 99%.
   وSNR واطي = DEGRADED (جودة)، مش هجوم.

---

## 🗺️ خريطة المراحل القادمة (فوق الأساس الحالي)

| المرحلة | الشغل | اختبار القبول |
|---|---|---|
| S2 Trajectory | مولد مسارات 3D (hover / const_v / circle / تقاطع) + oracle | إعادة حساب يدوي مطابقة + صفر حركة → v=0 |
| S3 Waveform | شبكة OFDM NR + pilots (loopback EVM ≈ 0) | loopback بدون قناة |
| S4 Channel | هندسة bistatic + صدى + حقيقة (τ, fD) | القياس = الهندسة + إثبات ≠ cτ/2 |
| S5 Impairments | مستويات L0→L2 (clutter, leakage, CFO, IQ) | قياس IF لكل مستوى |
| S6–S8 DSP | مزامنة/Ĥ → خريطة RD → CFAR | NMSE + Pfa مقاسة بتجارب ≥1000 |
| S9 Micro-Doppler | STFT + بصمة مروحة (f_BPF, f_μD,max) | ablation بمروح/بدون |
| **S9 Phase 2 Rotor** | **scatterers فيزيائية لكل شفرة فوق صدى S4 + E06 موسعة** | **rotor vs no-rotor + RPM/pitch/radius + f_BPF مقاس** |
| **S9 Phase 3 KTH/E07** | **KTH 77 GHz FMCW: audit + features + baselines + calibration + leakage-controlled split** | **official 0.950 / grouped 0.908 + ECE + per-class CIs** |
| S10 Tracking | EKF + gating + NIS + Dashboard | مسار ثابت مع 30% فقد |
| S11 Trust | سياسة الثقة + 12 اختبار سلبي | كل هجوم يُرفض بسبب موثق |

كل مرحلة جديدة: (1) اعرف دورك من `PLAN_COMPLETE.md` (ملف الخطة الموزع من قايدة الفريق) (2) اكتب الكود + اختباراته
(3) `pytest tests/ -v` كله أخضر قبل التسليم للمرحلة اللي بعدها.

---

## 📂 ملاحظات مجلدات

- `data/raw/` **غير قابل للتعديل** (مضاف في `.gitignore`) — أي بيانات خارجية تنزل هنا زي ما هي.
- `experiments/E0X/` — لكل تجربة: `config.yaml` + `metrics.json` + `figures/` + `limitations.md` + `manifest.json`.
- الشغل كله جوه `final project/` — **ممنوع الاعتماد على أي كود من خارج المجلد ده.**
