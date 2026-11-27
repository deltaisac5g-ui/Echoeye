# 📦 تسليم S9 — Micro-Doppler / STFT + عقد أدلة الـAI (SIM-05)

**المُراجع والمُدمج:** صاحبة دور S1 (بالتنسيق مع مراجعة خارجية) · **التاريخ:** 2026-11-21
**الحالة:** مقبول بعد إتمام هذا التوثيق — الشغل الأصلي لصاحبة دور S9 (تنظيف نظيف Clean-room، بدون نسخ من أي prototype — موثق في رأس الموديول)

> ملاحظة أمانة: هذا الملف أُنشئ لإكمال توثيق التسليم (كان النقص الوحيد في المراجعة النهائية) — المحتوى مأخوذ من الكود والاختبارات المتحقق منها بالأرقام، وباعتماد صاحبة دور S1.

---

## 1) اللي اتسلّم فعليًا

| الملف | بيعمل إيه | ليه محتاجاه |
|---|---|---|
| `src/echoeye/microdoppler/stft.py` | STFT (Hann، t=مركز النافذة) + الخصائص الثلاث (centroid/bandwidth/entropy) + مولّد البصمة الصناعية (rotor/no-rotor) | قلب S9 |
| `src/echoeye/microdoppler/features.py` | `build_features()` يستخرج الخصائص ويحفظ الـnpy ويرجع صف العقد · `write_features_parquet()` يكتب عقد أدلة الـAI (pyarrow) | تسليم الـAI |
| `src/echoeye/microdoppler/__init__.py` | بوابة الحزمة + القواعد الحاكمة الموثقة | — |
| `tests/test_s9_microdoppler.py` | **13 اختبار قبول** (منهم اختبارين يرفضان مدخلات فاسدة) | إثبات الصحة |
| `tools/demo_s9_microdoppler.py` | تشغيل كامل يكتب artifacts تجربة **E06** | العرض |
| `data/processed/features.parquet` | **3 صفوف × 17 عمود** — عقد أدلة الـAI (rotor / no_rotor / real-L2) | مدخل تراك AI |
| `data/processed/spectrograms/*.npy` | الصور الثلاثة (float32) — مطابقة لـ`feature_path` في العقد | — |

## 2) التحقق (شرط القبول)

```bash
# إجراء التوليد الموثق أولًا (S4 → S5) — HANDOVER_S5 §7
python src/echoeye/channel/synthesis.py const_v
python src/echoeye/realism/pipeline.py
python -m pytest tests/ -q        # المتوقع: 237 passed
```
**النتيجة الفعلية: 237 passed** (10 S1 + 27 S2 + 21 S3 + 59 S4 + 20 S5 + 34 S6 + 24 S7 + 9 S8 + 13 S9) — من checkout نظيف بعد التوليد.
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
