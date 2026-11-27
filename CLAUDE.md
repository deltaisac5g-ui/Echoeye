# CLAUDE.md — تعليمات العمل في المشروع النهائي EchoEye

هذا المجلد (`final project/`) هو **الكود النهائي المستقل الذي سيُسلَّم**. كل الشغل هنا وبس.

## حدود صارمة

- **الشغل جوه هذا المجلد فقط** — لا تقرأ أو تنسخ أو تستورد أي كود من خارج `final project/`.
- المرجع الوحيد للمعايير والأدوار: `PLAN_COMPLETE.md` (ملف الخطة — بيتوزع بشكل منفصل، متجاهل في git).
- **ممنوع تنفيذ أي مرحلة جديدة دون طلب صريح.** الحالة الحالية: **S1–S9 + S9 Phase 2 (Rotor) مقفولة ✅** (292 اختبار خضرا)، والباقي S10/S11 🔜.
- التوثيق والتواصل مع المستخدمة بالعربية المصرية؛ الكود والمعرفات وأسماء الاختبارات بالإنجليزية.

## البيئة (مرة واحدة)

```bash
py -3.11 -m venv .venv          # Python 3.11 فقط
.venv/Scripts/activate
pip install -r requirements.txt # ممنوع تثبيت أي حاجة خارج الملف ده
python -m pytest tests/ -v      # لازم كلها خضرا قبل أي شغل جديد
```

قواعد: Python + CPU فقط · MATLAB ممنوع · Sionna / PX4 / GNU Radio / OAI مش جزء من Track C (S9 Rotor)؛ لو دخلوا في مساراتهم تبقى كل واحدة في venv منفصل.

## قواعد S1 الحاكمة (مقفولة باختبارات)

- `src/echoeye/config.py::load_scene()` هو **المدخل الوحيد** لأي قراءة لـ `configs/scene.yaml` — لا مرحلة (S2..S11) تفتح الملف بنفسها.
- **الـseed ثابت دايماً** (`seed: 42` في scene.yaml) — نفس الـseed = نفس النتائج بالظبط. قاعدة حاكمة للتكرار العلمي.
- **الترقيم العلمي في YAML لازم بإشارة**: اكتب `3.75e+09` وليس `3.75e9` — بدون إشارة يُقرأ نصاً ويرفضه `load_scene()` باختبار.
- **كل رقم بوحدة وإطار إحداثي** (مفاتيح بصيغة `tx_xyz_m`, `fc_hz`, `snr_db`...) والإطار ENU.
- `data/raw/` غير قابل للتعديل ومتجاهَل في git.

## الهيكل

```
final project/
├── configs/scene.yaml   # عقد البيانات رقم 1 — السيناريو S-0001
├── src/echoeye/           # الكود (config.py = S1) · motion/ nr/ channel/ dsp/ microdoppler/ detection/ datasets/
├── tests/               # اختبارات القبول: S1–S9 + KTH + Rotor + Integration (292 اختبار)
├── data/{raw,interim,processed,manifests}/
├── apps/ experiments/ results/ tools/   # 🔜 للمراحل الجاية
├── README.md            # التوثيق الأولي للمشروع وهيكلته
├── GUIDE.md             # الدليل اليومي للشغل
└── requirements.txt
```

## قبل أي تسليم

1. `python -m pytest tests/ -v` أخضر بالكامل.
2. أي تعديل على السيناريو يمر عبر `configs/scene.yaml` فقط + اختبار يغطيه.
3. كل تجربة مستقبلاً تتسجل: config + metrics + commit (قاعدة الـmanifest في الخطة).

- **أرقام scene.yaml هي المرجع المعتمد نهائياً** (قرار 2026-11-14): لو خالفت قيمة في PLAN_COMPLETE — scene.yaml ينتصر والانحراف موثق في كود المرحلة. كل المراحل تقرأ من `load_scene()` فقط.
