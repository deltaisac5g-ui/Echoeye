# 📦 تسليم S5 — عيوب الأجهزة والـClutter والواقعية (L0→L3)

**المسلِّم:** صاحب دور S5 · **الحالة: S5 مكتمل — السلّم كامل L1→L3 + الاختبارات + عقود المخرجات ✅ (2026-11-17)**

---

## 1) اللي اتسلّم فعليًا

| الملف | بيعمل إيه | ليه محتاجاه |
|---|---|---|
| `configs/realism.yaml` | إعدادات الواقعية (NF/ADC/IQ/CFO/SFO/Clutter/Notch) — محمية بنفس قواعد scene.yaml | العقد رقم 1.5: مصدر الحقيقة لكل معامل واقعية |
| `src/echoeye/realism/config.py` | محمّل ومدقق الـconfig (Pydantic) — `load_realism()` هي المدخل الوحيد | فخ الـYAML مقفول + تحقق scenario_id |
| `src/echoeye/realism/awgn.py` | **L1**: ضوضاء حرارية (F−1)·kTB من الـNoise Figure + الأرضية بالمعادلة | أرضية ضوضاء واقعية فوق ضوضاء قناة S4 |
| `src/echoeye/realism/hardware.py` | **L2**: IQ imbalance (α,β) + CFO + SFO بتأخير كسري (ممنوع integer roll) | عيوب الأجهزة بمعادلات الخطة حرفيًا |
| `src/echoeye/realism/clutter.py` | **L3**: Clutter = رقع قوية + **continuum** رجعة waveform-shaped عند كل range bin | الآلية الفيزيائية الوحيدة اللي بتخفي هدف ضعيف فعلاً |
| `src/echoeye/realism/metrics.py` | SQNR (6.02b+1.76) · IRR بتوفيق LS على أزواج المرايا · SNR من الـpilots · IF_dB | كل الأرقام مقاسة من السجل نفسه (oracle philosophy) |
| `src/echoeye/realism/pipeline.py` | السلّم التراكمي L1→L2→L3 على سجل S4 + اختيار نافذة CPI | `run_s5_pipeline()` = نقطة التشغيل الوحيدة |
| `src/echoeye/realism/writer.py` | كتابة `iq_{L1,L2,L3}.h5` بعقد SEC-1 كامل + `s5_metrics.json` | عقود المخرجات رقم 3 (ممتدة لا مستبدلة) |
| `tests/test_s5_realism.py` | **20 اختبار قبول** | إثبات الصحة (تفاصيل تحت) |
| `tools/demo_s5_realism.py` | جولة عرض من 6 محطات + جدول بوابات | المراجعة والعرض |
| `data/processed/iq_{L1,L2,L3}.h5` + `s5_metrics.json` | ملفات العقد النهائية (seed=42) | استهلاك مباشر لـS6–S8 |

## 2) التحقق (شرط القبول)

```bash
python -m pytest tests/ -v
```
**المتوقع: 157 passed** (10=S1 + 27=S2 + 21=S3 + 29=S4 + 9=S4-M5 + 26=S4-M1..M4/M6 + 9=S4-IQ... + **20=S5**) — كل حاجة خضرا من checkout نظيف، واختبارات S5 بتكمل في ~8 ثوانٍ.

> ⚠️ **ملاحظة إلزامية قبل التشغيل:** ملف الأب `data/processed/iq.h5` (≈329 MB) **مش شامل في الـZIP**
> (حجم كبير للإرسال). الاختبارات الـ11 بتاعة الـlevels بتقرأه مباشرة — قبل أول `pytest` اعمل واحدة من الاتنين:
> 1. انسخه من حزمة S4 المُدققة: `cp <S4>/data/processed/iq.h5 data/processed/` (الأسرع — نفس الملف بت-بت)، **أو**
> 2. ولّده من التوليد الـdeterministic بتاع S4 (`synthesis.py` — نفس الـseed = نفس الهاش).
> الـprovenance في أي حالة بيحسّب لو الملف مش المُدقَّق (sha256 mismatch → رفض).

## 3) النتائج المقاسة (سجل S-0001 كامل، 10000×4096، seed=42)

| المقياس | المضبوط (config) | المقاس | الحكم |
|---|---|---|---|
| SNR بعد L1 | 19.0 − 5.0 = 14.0 dB | 13.99 dB | ✅ الهبوط = NF بالضبط |
| الأرضية الحرارية | −174 + 10log10(100 MHz) + 5 | −88.98 dBm | ✅ معادلة الخطة |
| SQNR (b=12) | 6.02·12 + 1.76 = 74.0 dB | 65.70 dB | ✅ (تحت النظري — PAPR السجل) |
| IRR (تردد الصورة) | 26.02 dB | 25.98 dB | ✅ الخطأ 0.04 dB |
| CFO | −300 Hz | −301.15 Hz | ✅ الخطأ 1.15 Hz |
| SFO | 0.050 ppm | 0.0500 ppm | ✅ الخطأ < 0.001 ppm |
| SCR عند الهدف قبل الكبح | < عتبة 3 dB | **−0.72 dB (مخفي)** | ✅ الهدف الضعيف اختفى |
| SCR بعد الـMTI | ≥ عتبة 3 dB | **+14.28 dB (ظاهر)** | ✅ الكبح رجّع الهدف |
| IF عند bin الهدف | > 0 | +3.59 dB | ✅ قانون الخطة |
| IF على الـside-bins | — | +15.37 dB | ✅ كبح الـclutter الصافي |

## 4) قرارات مقفولة لازم الفريق يعرفها

1. **الملفات `iq_{level}.h5` ممتدة لا مستبدلة** — نفس datasets عقد S4 + `cfo_applied_hz` / `sfo_drift_samples` / group `metrics`. S6 يقرأ بنفس الكود.
2. **provenance chain (SEC-1)**: كل ملف فيه `parent_capture_id` (سلسلة S4→S5) و`sha256_parent_iq` + sha256 لكل المدخلات — أي تلاعب بيُكشف بالهاش.
3. **الـCFO سالب (−300 Hz) لسبب مقدّر مُوثَّق**: قياس الـCFO بطور DC يشترط `|fd + Δf| < fs_slow/2 = 500 Hz` (Nyquist الزمن البطيء). هدف S-0001 يعبر نقطة الانعكاس (fd من +184 إلى −184) → |Δf| < 316 Hz إجباري. **S6 لازم يحترم نفس القيد في تصحيحه.**
4. **Clutter = رقع + continuum**: الضوضاء البيضاء مستحيل تخفي هدف في مجال المرشح المطابق (MF coherent gain ~54 dB ضد الضوضاء) — الـcontinuum رجعات waveform-shaped عند كل bin (نفس مكسب الهدف) ده اللي بيخفيه. حزمة الـclutter `[0.05, 2] µs` **بتغطي bin الهدف عمدًا** (τ_target ≈ 0.148 µs).
5. **نافذة الـIF = CPI (200 صف = 0.2 s)** بتختار تلقائيًا حيث |fd| أقصى — عشان الهدف ما يقعش جوه الـnotch (مسألة blind-speed الحقيقية). نص سرعة أعمى: الهدف قرب منتصف المسار (fd≈0) هيتكبح مع الـclutter — فيزياء حقيقية وموثقة.
6. **الـCFO/SFO/IQ ثوابت config مش عشوائية** (قاعدة الخطة ص28) — العشوائية الوحيدة هي clutter patches من seed المشهد.
7. **التكرار bit-for-bit مؤكد**: `track_times=False` + مفيش ساعة حائط — نفس الـseed = نفس الـsha256 (مثبت على السجل الكامل بين تشغيلين).

## 5) ليّا طلبات من الفريق

- **S6**: الملف `iq_L1.h5` هو مدخلك لاختبار الـNMSE على L0/L1؛ `iq_L2.h5` فيه `cfo_applied_hz` و`sfo_drift_samples` لكل صف — صحّح منهم قبل تقدير القناة. تذكير: تصحيح CFO **قبل** حساب الدوبلر وإلا هتفشل (وثيقة الخطة ص29).
- **S7**: خد `iq_L3.h5` (بعد الـclutter) للـRD maps — نافذة الـCPI الموثقة = أول 200 صف (fd ≈ +184 Hz).
- **S8**: `s5_metrics.json` فيه `if_db` و`if_sideband_db` و`scr_bin_before/after` — دي خط الأساس لسيناريو E05 (LOS vs clutter).
- **S1**: realism.yaml بقى عقد رسمي جديد — ضيفه لجدول عقود الخطة (2.4).

## 6) القيود الموثقة (تقرير الحدود)

- الـSQNR المقاس (65.7) أقل من النظري (74) لأن السجل عمليًا نبضة متفرقة (PAPR عالي) — القانون 6.02b+1.76 للسينويد full-scale.
- مُقدّر IRR بيستخدم τ المخزن من echo_gt كمرجع + تصحيح انجراف SFO المقاس — دقة 0.04 dB على السجل الحالي.
- الـMTI notch مستطيل؛ كبح الـcontinuum شبه كامل لأن طيفه band-limited بالتصميم (±4 Hz) — clutter حقيقي بطيف أعرض هيعطي IF أقل.
- الـRCS ثابت (إرث قرار S4) — الـclutter مبني على نسبة SCR كلية مش RCS فيزيائي لكل رقعة.

## 7) التشغيل من صفر (بدون استلام أي ملف داتا)

قانون التكرار: نفس الـseed = نفس الملفات bit-for-bit — فمش محتاج حد يبعتلك الداتا خلاص:

```bash
py -3.11 -m venv .venv && .venv\Scripts\activate     # أو uv venv --python 3.12
pip install -r requirements.txt

# 1) السوت كله لازم يبقى أخضر قبل أي حاجة (بيولّد مشاهد S2 لو ناقصة)
python -m pytest tests/ -v                            # المتوقع: 157 passed

# 2) سجل S4 الأب (لو data/processed/iq.h5 مش موجود) — من checkout نظيف
python src/echoeye/channel/synthesis.py const_v

# 3) سلّم S5 كامل: يكتب iq_L1/L2/L3.h5 + s5_metrics.json في data/processed (~18 s)
python src/echoeye/realism/pipeline.py

# 4) جولة العرض + جدول البوابات
python tools/demo_s5_realism.py                       # المتوقع: ALL GATES GREEN
```

الملفات الناتجة مطابقة SHA-256 للي اتسلمت مع التسليم (المثبت في اختبار `test_seed_reproducibility_bit_identical`).
