# Known issues & adjudication items — 2026-11-29 bug-hunt

نتيجة الفحص الشامل قبل التسليم (bug-hunt على S1–S9 + verification battery).
المصنف هنا **مش مشاكل فورية** — كل بند إما قيد تصميمي محتاج قرار صاحبة الدور،
أو تأثير مقيس وموثق. **مفيش حاجة هنا بتكسر القوانين الحاكمة** (مفيش `cτ/2`،
مفيش ادعاء 3D، الـseed ثابت، الـdomain gap موجود).

اللي **اتصلح فورًا** في نفس اليوم (S7 محور الدوبلر + `rd_12` + `cpi_ms`):
شوف `HANDOVER_S7.md` — تحديث 2026-11-29.

---

## 🟠 يحتاج قرار صاحبة الدور قبل الإصلاح (كل إصلاح = إعادة توليد + إعادة baseline)

### 1. `delta_range_m` بيرجع `c/(2B)` حتى للخريطة البستاتيكية — S7
`src/echoeye/dsp/range_doppler.py` (`delta_range_m`). محور المدى البستاتيكي نفسه
بيدوس `c/B = 3.06 m/bin` (عامل 1.0 — صح)، لكن الـproperty بتقول 1.53 m.
- **التعارض:** الخطة بتثبّت "ΔR ≈ 1.5 m" + اختبار مقفول بيأكدها حتى للـbistatic —
  يعني ده **تعارض اتفاقيات موثق** مش هفوة صامتة (docstring الاتنين متناقضين).
- **القرار المطلوب:** إما `delta_range_m` تبقى متوافقة مع الخطة (زي ما هي)
  مع docstring يوضح إن دقة المحور الفعلية c/B — أو يتغير التسمية بعد موافقة
  صاحبة S7/S1 وتحديث سطر الخطة.

### 2. `oracle_range_doppler(dl_m=...)` بيستبدل محور المدى بمصفوفة per-row — S7 (latent)
`src/echoeye/dsp/range_doppler.py` — `dl_m` per-row (n_rows) بتتكتب مكان
`range_m` per-bin (n_pilots=1632) بدون فحص شكل. أي `peak()` بعدها = IndexError
أو تسمية غلط فيزيائيًا. مستخدم حاليًا في اختبار واحد مش بيستدعي `peak()`.
- **القرار المطلوب:** إيه الدلالة المقصودة من الـoverride؟ (غالبًا: متتبعش
  الاستخدام، يتشال أو يتحوط بفحص شكل + توضيح docstring — وفيه docstring
  تانية بتزعم parameter مش موجود).

### 3. ميزانية قدرة الـclutter أضعف بـ 10·log10(n_pilots/n_fft) ≈ 4.0 dB — S5
`src/echoeye/realism/clutter.py` (scaling بـ√total_power) عبر
`clutter_power_for_target` في `pipeline.py`. الـpatches متطبعة على قدرة
**grid** مش قدرة **زمنية** — SCR المنفذ = المُعد − 4.0 dB (30 → ~26 dB).
- **الأثر:** كل أرقام L3 (وأي مستوى بالـclutter) بستاتيك أدنى بمقدار ثابت
  ومقيس من المُعد. الاختبارات بتعدي لأنها inequalities بهامش.
- **القرار المطلوب:** تصحيح المعامل (÷P_grid) وإعادة توليد `iq_L3` + سلم
  الـrotor + كل الأرقام المقاسة اللي بستند عليها (إعادة baseline كاملة)
  بقرار صاحبة S5 — أو توثيق الإزاحة الرسميًا كتصحيح معلن.

### 4. `apply_sfo` بيستخدم ramp بتردد غير معلوم على النصف السالب — S5
`src/echoeye/realism/hardware.py` — الـphase ramp على bins التحويل غير المزاح
(k=0..N−1) بيسيب عامل ثابت `e^(−j2πδ(t))` على النصف السالب كله، فالـSFO
المُطبق مش تأخير كسري نقي بالقانون المكتوب في docstring (قانون S4).
متحقق عدديًا: tone موجب مطابق، tone سالب منحرف بالعامل.
- **الأثر:** عند eps=0.05 ppm دوران ≈6 Hz للنصف السالب في الزمن البطيء —
  تأثير على L2/L3 بس (L0/L1 و`iq.h5` العقد سليمين).
- **القرار المطلوب:** توحيد الاتفاقية مع `echo_grid` (ترددات معلومة على grid
  مزاح) وإعادة توليد L2/L3 + المصف + E06 (نفس cascada البند 3).

## 🟡 صغيرة (توثيق/نظافة — مفيش أثر على الأرقام المنشورة)

- **ضوضاء لكل هدف قبل الجمع** (`synthesis.py`): في multi-target
  (crossing/near_crossing) كل هدف بياخد noise مستقل قبل الجمع → تباين الضوضاء
  الكلي ×2. الرسمي `const_v` سليم. قرار تصميمي بسيط للفريق.
- **`iq_L1.h5` attrs** بتشيل `cfo_applied_hz/sfo_drift_samples` (قيم config)
  مع إنها مش متطبقة على L1 — مستهلك يصحح على L1 هيبوظها. توضيح writer أو حذف
  الـattrs من L1.
- **`rejection.py`**: بيهاردكود beacon symbol 13 (اقرأه من nr_config) ·
  بيرفع KeyError على ملف بدون `mode` attr (المفروض REJECTED) · بروبات
  التأخير بتاخد أول هدف في ملفات multi-target (ممكن false-REJECT — موثق
  جزئيًا كـsingle-target).
- **docstring mismatches**: `metrics.py` "mid-rise" والتنفيذ mid-tread ·
  `link.py` wrap [−π,π) مش (−π,π] · `range_doppler_map` docstring بتزعم
  parameter `dl_m` مش موجود.
- **نتائج قديمة**: `results/s8_ca/` و`results/s8_os/` snapshots يدوية قبل
  إصلاح محور الدوبلر — إما تتولد من جديد أو تتشال أو تتعلّم "pre-fix".
- **dead code**: `synth_echo_multi_row` مستخدم في اختبار بس (مسار الـrotor
  الرسمي بيعيد نفس الجمع inline — خطر انحراف بين الاتنين) · imports
  غير مستخدمة (`C_MPS` في synthesis/rejection، `json` في rejection) ·
  `fs` local محسوبة ومش مستخدمة في `clutter.py` · `_REPO_ROOT` مكرر.

## ✅ اللي اتأكدنا إنه سليم (للاطمئنان)

- **قانون البستاتيك سليم في كل السلسلة**: ΔL = |Tx−T|+|T−Rx|−|Tx−Rx|،
  τ=ΔL/c، مفيش `cτ/2` ولا استنتاج 3D — geometry/doppler/link/echo_gt/synthesis
  + rejection gate بيطردها آليًا.
- sync/channel_est/cfar (CA α = N(Pfa^(−1/N)−1) + Rohling OS)/metrics/pipeline:
  CLEAN — متحققين سطر بسطر + عدديًا.
- الحتمية مثبتة حية: S2 + S3 + S4-GT + `iq.h5` اتولدوا **byte-identical**.
- إشارة الدوبلر: sweep ±183.7 Hz مطابق للتحقق المستقل ±184، الـiq.h5 oracle
  مطابق لـecho_gt صف بصف، و180.515 = median كتلة CPI (دلالة موثقة).
