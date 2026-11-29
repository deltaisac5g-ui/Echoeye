# تسليم S8 — CFAR Detection & Metrics

## نطاق التنفيذ

تمت إضافة مرحلة S8 كحزمة مستقلة تستهلك خريطة S7 من نوع `RangeDopplerMap`، وتحول القدرة المركبة إلى كشف ثنائي الأبعاد CA-CFAR أو OS-CFAR، ثم تحول الخلايا المكتشفة إلى مرشحين بقياسات فيزيائية.

## الملفات المضافة

| الملف | الوظيفة |
|---|---|
| `src/echoeye/detection/cfar.py` | خوارزميات 2D CA-CFAR وOS-CFAR، تقدير الضوضاء، العتبة، وقناع الخلايا الصالحة |
| `src/echoeye/detection/metrics.py` | حساب Pd/Pfa/precision/recall من truth mask مستقل، أو قياس Pfa من خريطة no-target صريحة |
| `src/echoeye/detection/pipeline.py` | تكامل `RangeDopplerMap` من S7 مع CFAR وكتابة `detections.parquet` و`s8_metrics.json` |
| `src/echoeye/detection/__init__.py` | واجهة استيراد الحزمة |
| `tests/test_s8_cfar.py` | اختبارات قبول S8 |
| `tools/demo_s8_cfar.py` | تجربة Monte-Carlo قابلة لإعادة الإنتاج، 1000 تجربة لكل نقطة |
| `HANDOVER_S8.md` | هذا المستند |

## المعادلات

- CA-CFAR: متوسط خلايا التدريب ثم `threshold = alpha × noise_mean`، حيث
  `alpha = N × (Pfa^(-1/N) - 1)` للضوضاء الأسية.
- OS-CFAR: ترتيب إحصائي لخلايا التدريب، ومعامل `alpha` يحل معادلة Pfa للـorder statistic تحت نموذج الضوضاء الأسية.
- تتم معالجة القدرة الخطية `abs(RD)^2` وليس صورة dB.
- خلايا الحواف التي لا تملك نافذة تدريب كاملة تستبعد ولا يتم حشوها بضوضاء مصطنعة.

## عقد التسليم إلى S10

`run_s8(rd_map, output_dir, ...)` يكتب:
- `detections.parquet`: صف لكل مرشح، ويشمل `range_m`, `doppler_hz`, `radial_velocity_mps`, `power_linear`, `threshold_linear`, `range_bin`, `doppler_bin`, `cfar_method`, `capture_id`.
- `s8_metrics.json`: الإعدادات، شكل الخريطة، عدد الخلايا الصالحة، وعدد الاكتشافات.

المرشحات ليست تصنيفًا ولا تحديد موضع ثلاثي الأبعاد؛ إنها قياسات في فضاء (range, Doppler) كما ينص دليل المشروع.

## المقاييس وحدود الصدق

`detection_metrics(detections, truth)` يحسب Pd وPfa وprecision وrecall فقط عندما تزود المرحلة بقناع حقيقة أرضية مستقل بنفس أبعاد خريطة RD. `noise_only_pfa(detections, valid_cells)` يحسب Pfa من خريطة معلنة صراحةً على أنها بلا أهداف.

لا يتم اشتقاق الحقيقة الأرضية من خرج CFAR، ولا يتم اعتبار كل detection إنذارًا كاذبًا. ملف trajectory وحده لا يكفي لتكوين truth mask في فضاء RD من دون إسقاط هندسي/تزامن/association موثق.

## الاختبارات

تم تشغيل:
```bash
PYTHONPATH=src pytest -q tests/test_s8_cfar.py
```
النتيجة في بيئة التنفيذ: **9 passed**. وتشمل الاختبارات:
- معايرة معاملات CA/OS.
- شكل المخرجات واستبعاد الحواف.
- التقاط هدف صناعي قوي.
- 1000 تجربة ضوضاء مستقلة لكل خوارزمية للتحقق من Pfa تجريبي حول القيمة المصممة.
- حساب Pd/Pfa من truth mask مستقل.
- تحويل الكشف إلى range/Doppler/velocity من عقد S7.

## ما لم يمكن إثباته من الحزمة الحالية

- الحزمة لا تحتوي ملفات IQ الفعلية `iq.h5` و`iq_L1/L2/L3.h5` المشار إليها في تسليم S6/S7؛ لذلك لم يتم تشغيل السلسلة الفعلية من IQ إلى RD إلى CFAR على هذه النسخة.
- لا يوجد تسجيل no-target معتمد، لذلك لا يمكن إعلان Pfa ميداني مقاس.
- لا توجد truth mask على شبكة RD مرتبطة بالهدف، لذلك لا يمكن إعلان Pd ميداني أو RMSE range/velocity موثوق.
- كتابة Parquet تتطلب `pyarrow` أو محرك Parquet بديل. `pyarrow` مدرج في `requirements.txt`، لكنه لم يكن مثبتًا في بيئة التحقق الحالية؛ لذلك تم اختبار تحويل DataFrame، ولم يتم ادعاء اختبار كتابة Parquet في هذه البيئة.

## التشغيل

من جذر المشروع:
```bash
python -m pip install -r requirements.txt
python tools/demo_s8_cfar.py
```

ولتشغيل S8 على كائن S7 في كودك:
```python
from echoeye.detection.pipeline import run_s8

report = run_s8(
    rd_map,
    output_dir="results/s8",
    method="ca",       # أو "os"
    pfa=1e-4,
    training=(8, 8),
    guard=(2, 2),
    capture_id="S-0001",
)
```

## تحديث 2026-11-29 — الحالة الحالية بعد تسليم S9

الملاحظات في قسم "ما لم يمكن إثباته" أعلاه كانت صحيحة وقت تسليم S8 (2026-11-20) وتم تجاوزها لاحقًا:

- `iq.h5` و`iq_L1/L2/L3.h5` أصبحوا متوفرين في `data/processed/` (والهاشات متحقق منها في `tools/verify_battery.py`).
- `pyarrow` مثبت وسلسلة IQ → RD → CFAR اشتغلت فعليًا على السجلات الحقيقية: `results/s8/real_iq_L2_os_report.json` (**6/6 blocks** كشف، RMSE range 0.85 m < 1.53 m) و`real_iq_L3_os_report.json` (**0/6 blocks** — هدف L3 لم يُكتشف في بوابة oracle المختبرة، قيد موثق).
- Monte-Carlo: empirical Pfa 0.0116 مقابل تصميم 0.01 (`results/s8/s8_monte_carlo.json`)، و Pd = 1.0 عند SNR ≥ 10 dB.
- لا يزال لا يوجد تسجيل no-target حقيقي، فـ Pfa "الضوضاء فقط" على IQ حقيقي لم تقس بعد.
- مجموعة القبول الكاملة خضراء: **351 passed** (بما فيها اختبارات S9 الثلاثة).
