# AGENTS.md — EchoEye Final Project

تعليمات إلزامية لأي وكيل AI (أو عضو فريق) يشتغل داخل هذا المجلد. المشروع النهائي المستقل الذي
سيُسلَّم: رادار **سلبي ثنائي (Passive Bistatic ISAC)** على 5G NR لمكافحة الطائرات المسيّرة —
كشف، تصنيف، حوكمة قرار. Python 3.11 + CPU فقط، بدون MATLAB.

## حدود صارمة

- **الشغل هنا فقط** — لا تقرأ أو تنسخ أو تستورد أي شيء من خارج هذا المجلد (النماذج الأولية القديمة ليست مرجعاً).
- المرجع الوحيد للمعايير والعقود والأدوار (S1–S11) والتجارب (E01–E11) والـDoD: **`PLAN_COMPLETE.md`** (ملف الخطة الكاملة — متوزع من قايدة الفريق بشكل منفصل ومتجاهل في git عمداً).
- **`KNOWN_ISSUES.md`** = بنود bug-hunt 2026-11-29 اللي محتاجة قرار صاحبة الدور قبل الإصلاح (clutter −4dB · SFO ramp · ΔR bistatic · dl_m override) — **ممنوع إصلاحها من غير الموافقة** لأن كل إصلاح يعيد baseline الأرقام المنشورة.
- اتبع تعليمات `CLAUDE.md` (نفس القواعد بصيغة مختصرة) و`GUIDE.md` للدليل اليومي.
- التوثيق والشرح للمستخدم بالعربية المصرية؛ الكود والمعرفات وأسماء الاختبارات بالإنجليزية.
- ممنوع تنفيذ أي مرحلة جديدة (S2+) إلا بطلب صريح من صاحبة المشروع — الحالة في `README.md`.

## التشغيل

```bash
py -3.11 -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt      # ممنوع تثبيت أي حاجة خارج الملف ده
python -m pytest tests/ -v           # كل الاختبارات خضرا = شرط الدخول لأي شغل جديد
```

- Sionna / PX4 / GNU Radio / OpenAirInterface ممنوعة قبل Phase 2+ (ولو نزلت كل واحدة في venv منفصل).
- **S9 Phase 2 (Track C):** الـrotor الفيزيائي مدمج في `channel/synthesis.py` لكنه **OFF افتراضيًا**؛ تجربة E06 فقط تفعّله وتكتب `iq_rotor.h5` + مستويات S5 في `data/processed/rotor/`. ممنوع تغيير `iq.h5` أو `features.parquet` الأصليين أو خلط SYNTHETIC/MEASURED.
- **S9 Phase 3 (KTH/E07):** MEASURED + **PRE-GATE** (`official_e07_signoff=false` لحد S10). الـraw في `data/raw/KTH_77GHz_FMCW/` (1.5GB، مش في git) والـfeatures/audit في `data/processed/kth/` والـE07 في `experiments/E07/`. ممنوع خلطها مع الـsynthetic أو ادعاء 5G equivalence. `scikit-learn` هي الاعتمادية الجديدة الوحيدة.
- مكتبة `echoeye` src-layout: الاستيراد عبر `tests/conftest.py` أو `sys.path.insert(0,'src')` — غير مثبتة كـpackage.

## القواعد الحاكمة (مقفولة باختبارات — لا تكسرها)

1. **`load_scene()` في `src/echoeye/config.py` هو المدخل الوحيد** لـ`configs/scene.yaml` — ممنوع أي ملف يفتح الـYAML بنفسه.
2. **الـseed ثابت دايماً** (`seed: 42`): نفس الـseed = نفس النتائج بالظبط. أساس إعادة التشغيل العلمي.
3. **الترقيم العلمي في YAML بإشارة إلزامية**: `3.75e+09` وليس `3.75e9` — بدون إشارة يُرفض باختبار.
4. **كل رقم + وحدة + إطار إحداثي** (ENU) — مفاتيح بصيغة `tx_xyz_m` / `fc_hz` / `snr_db`.
5. **هندسة بستاتيكية سلبية: معادلة `cτ/2` ممنوعة نهائياً** — المدى دايماً من `ΔL = |tx→tgt| + |tgt→rx| − |tx→rx|` (لما تيجي S4، اختبار آلي يمنع النصف).
6. **ممنوع ادعاء موقع 3D** من تأخير/دوپلر فقط (قطع ناقص بستاتيكي ≠ نقطة) — التتبع في فضاء القياسات.
7. `src/echoeye/nr/waveform.py` (لما تيجي S3) = **OFDM sanity loopback موثق** — ممنوع وصفه "إشارة 5G كاملة" قبل استبدال py3gpp وتوثيقه.
8. `data/raw/` غير قابل للتعديل ومتجاهَل في git.
9. كل تجربة مستقبلاً تتسجل: `config.yaml + metrics.json + figures + manifest + git commit`.

## معايير القبول

- أي مرحلة مش "خلصت" غير لما اختباراتها تمر + الاختبارات القديمة فضلت خضرا (العدد الحالي: **351** — S1:16 + S2:27 + S3:21 + S4:79 + S5:20 + S6:34 + S7:24 + S8:9 + S9:16 + KTH:15 + Rotor:23 + Integration:8 + KTH audit:10 + KTH features:10 + KTH classify:18 + St Andrews:10 + bug-hunt:11).
- قبل أي تسليم: `pytest tests/ -v` أخضر بالكامل من checkout نظيف (معيار خروج Phase 0).

10. **أرقام `configs/scene.yaml` هي المرجع المعتمد نهائياً** (قرار الفريق 2026-11-14): لو خالفت قيمة في PLAN_COMPLETE — scene.yaml هو اللي ينتصر، والانحراف موثق داخل كود المرحلة نفسها. ممنوع أي مرحلة تبني على أرقام من PLAN مباشرة — كله من `load_scene()`.
