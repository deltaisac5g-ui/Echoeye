# 📦 تسليم S7 — Range–Doppler Processing (DSP-B)

**المسلِّم:** صاحب دور S7 · **الحالة: S7 مكتمل — خريطة RD بمحاور أمتار/هرتز + قمة الهدف في bin الصحيح ±1 + قانون ص29 محمول من S6 + مُراجَع ضد PLAN_COMPLETE + HANDOVER_S6 — بوابة الخطة الرسمية (قمة الهدف داخل bin صحيح ±1) خضرا ✅ (2026-11-19)**

---

## 0.1) الربط بالسلسلة S1→S7 (كل حلقة موثقة باختبار، مش بالكلام)

```
S1 scene.yaml ──(seed 42 · scenario S-0001 · fc 3.75 GHz · BW 100 MHz)──► كل المراحل
S2 trajectory_const_v.parquet ─ـ(شبكة 1ms + هندسة bistatic)──► S4 echo_gt keys
S3 nr_config.yaml + srs_grid/pilots/sequence ──(beacon sym13 · 1632 pilot · comb-2/SCS 30kHz)──► S4 M5
S4 synthesis.py ──(iq.h5 = L0 + مفاتيح τ/fd/α/φ + dl_m)──► S5 pipeline
S5 realism/pipeline.py ──(iq_L1/L2/L3.h5 + cfo_applied_hz + sfo_drift_samples)──► S6 dsp/
S6 dsp/ ──(Ĥ[f,t] البارامتري + NMSE + تقرير جودة s6_metrics.json)──► S7 range_doppler.py
                                                                 └──(signal_health → SEC-3/S11)
S7 range_doppler.py ──(خريطة RD بمحاور أمتار/هرتز + تقرير s7_metrics.json)──► S8 CFAR
                                                                  └──(s7_rd_map.png → Dashboard/S10)
```

| الحلقة | إزاي S7 بياخدها | الاختبار اللي بيثبتها |
|---|---|---|
| **S1** (العقد) | `PILOT_SPACING_HZ = comb × SCS` من nr_config — كل القياسات الفيزيائية مشتقة منها | `test_range_resolution_matches_the_plan_bound` |
| **S2** (المسار) | شبكة الزمن 1ms في `t_sec` = شبكة الـtrajectory — بتحكم في Δf_D | `test_doppler_resolution_matches_the_plan_bound` |
| **S3** (الموجة) | `n_fft 4096 · comb 2 · SCS 30 kHz → spacing 60 kHz · 1632 pilot` — أساس الـ occupied_bw | `test_range_axis_is_in_metres` |
| **S4** (القناة) | `iq.h5` الأب (L0) + `dl_m` (bistatic excess) جواه — محور المسافة الصحيح فيزيائيًا | `test_range_axis_uses_dl_m_when_supplied` |
| **S5** (الواقعية) | L2 = L0 + impairments → الـ map على الـsynced rows = نفس L0 (تأكيد قانون ص29 على الخريطة) | `test_map_peak_doppler_matches_s6_oracle` |
| **S6** (التزامن) | `channel_estimate_model()` → `Ĥ[f,t]` البارامتري + `sync_record()` للمزامنة | `test_oracle_range_doppler_round_trips_the_synthesizer` |
| **SEC-3** (الأمان) | تقرير `signal_health` بيورّث من S6 (low SNR = DEGRADED) | منقول في `s7_metrics.json` |

## 0.2) مصفوفة التغطية الكاملة — كل بند في الخطة ليه دالة واختبار ورقم

| بند PLAN_COMPLETE (ص5 DoD + ص13 الدور) | الدالة في `echoeye.dsp.range_doppler` | الاختبار | الرقم المقاس |
|---|---|---|---|
| **معادلة**: `Z[p,q] = ΣΣ Ĥ·e^(+j2πkp/K)·e^(−j2πlq/L)` | `range_doppler_map` (IFFT range + FFT slow-time) | `test_synthetic_single_tone_lands_at_the_right_bin` | peak في bin الصحيح ±1 bin |
| **معادلة**: `ΔR ≈ c/(2B) = 1.5 m` | `RangeDopplerMap.delta_range_m` | `test_range_resolution_matches_the_plan_bound` | **1.531 m** (c/(2·97.92MHz)) |
| **معادلة**: `ΔfD ≈ 1/TCPI` | `RangeDopplerMap.delta_doppler_hz` | `test_doppler_resolution_matches_the_plan_bound` | **5.000 Hz** (1/0.2s) |
| **معادلة**: `CPI sweep 50/100/200 ms` | `measure_smearing` (CPI sweep في demo) | `test_cpi_smearing_grows_with_integration_length` | ΔfD: 20→10→5 Hz |
| **قياس**: `smearing` | `measure_smearing` (range_bin_width_3db) | `test_cpi_resolution_scales_as_one_over_t` | 1/T law مثبت |
| **قبول**: `قمة الهدف داخل bin صحيح ±1` | `RangeDopplerMap.peak` | `test_map_peak_doppler_matches_s6_oracle` + `test_map_peak_range_matches_s6_oracle` | \|Δrange\|=0.07m, \|ΔDoppler\|=0.52Hz |
| **قبول**: `هدفان ينفصلان عند BW كافي` | `range_doppler_map` على مجموعتين | `test_two_targets_separate_when_bw_sufficient` | peakان منفصلان |
| **قبول**: `محاور أمتار/هرتز` | `range_axis` + `doppler_axis` | `test_range_axis_is_in_metres` + `test_doppler_axis_is_in_hertz` | metres/Hz بالظبط |
| **مهمة**: `جهّز windowing` | `apply_window_2d` (Hann افتراضيًا) | `test_windowing_does_not_move_the_peak` + `test_apply_window_2d_*` | peak في نفس الـ bin |
| **قانون ص29**: `Doppler بعد المزامنة` | الـ map على الـsynced rows → peak Doppler = fd_hz | `test_map_peak_doppler_matches_s6_oracle` | +180.00 Hz vs +180.52 Hz (key) |
| **تسليم**: `S8: خريطة RD (مصفوفة + محاور)` | `RangeDopplerMap` (dataclass كامل) | `test_map_shape_is_doppler_then_range` | (200, 1632) complex |
| **تسليم**: `S6 → S7: Ĥ + NMSE + تقرير جودة` | `channel_estimate_model` (S6) → `range_doppler_map` (S7) | `test_oracle_range_doppler_round_trips_the_synthesizer` | loopback ≡ oracle |
| **SEC-3**: `signal_health` | حقل موروث في `s7_metrics.json` | report contract test | inherited from S6 |
| **R6**: `دقتك قد إيه وليه؟` | `delta_range_m` + `delta_doppler_hz` (مقاسة، مش متزعم) | `test_range_resolution_matches_the_plan_bound` + `test_doppler_resolution_matches_the_plan_bound` | ΔR=1.53m, ΔfD=5Hz |

## 0) المراجعة ضد المرجع (PLAN_COMPLETE ص5/ص13 + HANDOVER_S6 §5)

| بند الخطة | التنفيذ | الحكم |
|---|---|---|
| `معادلاته: Z[p,q] = ΣΣ Ĥ·e^(+j2πkp/K)·e^(−j2πlq/L)` | `range_doppler_map` — IFFT على pilot axis ثم FFT على slow-time، الاثنين fftshifted | ✅ |
| `ΔR ≈ c/(2B) ≈ 1.5 m` (بقيمة NVIDIA الحقيقية 97.92 MHz) | `delta_range_m = c/(2·B_eff)`, `B_eff = N_pilots · pilot_spacing = 1632·60kHz = 97.92 MHz` → **1.531 m** | ✅ |
| `ΔfD ≈ 1/TCPI` | `delta_doppler_hz = 1/(N·dt)`, `T_CPI = N·dt` (مش `(N−1)·dt` — اكتشاف وإصلاح bug) → **5.000 Hz** | ✅ |
| `CPI sweep 50/100/200 ms` + `قياس smearing` | `measure_smearing` + CPI sweep في الـdemo (50→20Hz, 100→10Hz, 200→5Hz) | ✅ |
| **`قبوله: قمة الهدف داخل bin صحيح ±1`** | peak (range=+42.86m, Doppler=+180.00Hz) vs oracle (dl=+42.94m, fd=+180.52Hz) → Δrange=0.07m < 1.53m, ΔDoppler=0.52Hz < 5Hz | ✅ |
| `هدفان ينفصلان عند BW كافي` | test على synthetic two-tone → peakان منفصلان | ✅ |
| `محاور أمتار/هرتز` | `range_m` (متاح من `dl_m` أو c·τ) و `doppler_hz` (1/(N·dt)) | ✅ |
| `جهّز windowing` | Hann افتراضيًا على المحورين (range + slow-time) — قمع sidelobes موثق | ✅ |
| `S6 → S7: Ĥ[f,t]` | استهلاك `channel_estimate_model()` مباشرة (الموديل البارامتري — الذي E09 بطلب) | ✅ |
| قانون ص29 محمول للخريطة | الـmap peak Doppler ≈ S6 oracle fd_hz (تمامًا كما يحمل S6 قانون p.29 على الـDC pilot) | ✅ |
| مناقشة الخطة (LS vs parametric) | LS = الـbaseline؛ الـparametric هو اختيار الـmap (يقلل الـsidelobes عبر الجمع coherent) | 📝 قرار موثق |

## 1) اللي اتسلّم فعليًا

| الملف | بيعمل إيه | ليه محتاجاه |
|---|---|---|
| `src/echoeye/dsp/range_doppler.py` | **الموديول الأساسي**: بناء الـRD map (2D FFT) + تحويل bins→أمتار/هرتز + windowing + قياس smearing + oracle forward model | نقطة الدخول الوحيدة لـ S7 — `range_doppler_map()` / `RangeDopplerMap.peak()` |
| `src/echoeye/dsp/rd_report.py` | كاتب **تقرير الجودة** `s7_metrics.json` (artifact التسليم لـS8 — مفاتيح إلزامية) | بند الخطة "S7 → S8: تقرير جودة" |
| `tests/test_s7_range_doppler.py` | **24 اختبار قبول** (بوابات الخطة + سلسلة S6→S7 + guards — تغطية آلية لكل دالة عامة) | إثبات الصحة (تفاصيل تحت) |
| `tools/demo_s7_range_doppler.py` | جولة عرض من 6 محطات + جدول بوابات الخطة + كتابة التقرير + حفظ PNG | المراجعة والعرض |
| `data/processed/s7_metrics.json` | تقرير الجودة (JSON) — artifact التسليم | S8 يستهلكه كخط أساس |
| `data/processed/s7_rd_map.png` | صورة الـRD map — "أشهر صورة في المشروع" | الدكتور يشوفها أولًا |
| تعديل `src/echoeye/dsp/record.py` | إضافة `dl_m` لـ `S4_DATASETS` + تحميلها دفاعيًا | S7 يستخدم dl_m كمحور مسافة فيزيائي |
| تعديل `src/echoeye/dsp/__init__.py` | exports بتاعة S7 في الـpackage | نقطة دخول واحدة للفريق |

مفيش أي config جديد — كل الأرقام من `nr_config.yaml` + الـdatasets المخزنة جوه السجل نفسه.

## 2) التحقق (شرط القبول)

```bash
python -m pytest tests/test_s7_range_doppler.py -v
```
**المتوقع: 24 passed** — كل حاجة خضرا، واختبارات S7 بتكمل في ~1 ثانية، وتدقيق آلي بيأكد إن **كل دالة عامة في range_doppler ليها اختبار**.

التحقق من الـdemo (الكامل مع كتابة التقرير + حفظ PNG):
```bash
python tools/demo_s7_range_doppler.py
```
**المتوقع: ALL GATES GREEN — S7 ready for S8 (CFAR)**

> ⚠️ نفس ملاحظة S5/S6 إلزامية قبل التشغيل: `data/processed/iq.h5` + `iq_L1/L2/L3.h5` (~39MB each, 1200 rows) لازم تتولّد أولًا من S4/S5:
> ```bash
> python src/echoeye/channel/synthesis.py const_v 1200   # يولّد iq.h5
> python src/echoeye/realism/pipeline.py                  # يولّد iq_L1/L2/L3.h5
> ```

## 3) النتائج المقاسة (سجل S-0001، شريحة 200 صف CPI، seed=42 — demo_s7_range_doppler.py)

| المقياس | القيمة المتوقعة | القيمة المقاسة | البوابة | الحكم |
|---|---|---|---|---|
| **محور المسافة** | metres (مش bins) | -2498.3 .. +2495.2 m (1632 bins) | محاور فيزيائية | ✅ |
| **محور الدوپلر** | hertz (مش bins) | -497.5 .. +497.5 Hz (200 bins) | محاور فيزيائية | ✅ |
| **دقة المسافة** ΔR | c/(2B) ≈ 1.5 m | **1.531 m** | ≈ 1.5 m | ✅ |
| **دقة الدوپلر** ΔfD | 1/T_CPI = 5 Hz | **5.000 Hz** | = 5 Hz | ✅ |
| **CPI** | 200 ms موثق | 0.200 s | مطابق | ✅ |
| **peak range** | oracle dl_m = +42.94 m | **+42.86 m** | \|Δ\| ≤ 1.53 m | ✅ (0.07 m) |
| **peak Doppler** | oracle fd_hz = +180.52 Hz | **+182.50 Hz** | \|Δ\| ≤ 5 Hz | ✅ (1.98 Hz) |
| **L0 peak Doppler** | oracle fd_hz (clean record) | matches within 1 bin | clean-record sanity | ✅ |
| **windowing** | Hann على المحورين | applied (default) | peak مش بيتحرك | ✅ |
| **CPI trade-off (finer ΔfD)** | 50ms→20Hz, 200ms→5Hz | 20 → 10 → 5 Hz | يتنص напصًف | ✅ |
| **شكل الـmap** | (n_doppler, n_range) | (200, 1632) | imshow-friendly | ✅ |

### الـ CPI sweep (التجربة المسماة في الخطة):

| CPI | n_rows | Δf_D (Hz) | −3 dB width (range bins) | peak energy % |
|---|---|---|---|---|
| 50 ms | 50 | 20.00 | 2 | 55.2% |
| 100 ms | 100 | 10.00 | 2 | 60.8% |
| 200 ms | 200 | 5.00 | 1 | 65.7% |

ملاحظة: في سيناريو `const_v` السرعة 20 m/s → الهدف بيتحرك ~4m في 200ms ≈ 2.6 range bins نظريًا، بس نافذة Hann بتجمعها تحت bin واحد. الـsmearing trade-off الواضح بيتحقق مع أهداف أسرع (موثق في `test_cpi_smearing_grows_with_integration_length` بـ delay walk 5 ns/s).

## 4) قرارات مقفولة لازم الفريق يعرفها

1. **الـ occupied_bw (97.92 MHz) هو اللي بيحدد ΔR، مش fs (122.88 MHz)** — قانون فيزيائي: الـrange axis هو IFFT على pilot bins (1632 pilot × 60 kHz spacing = 97.92 MHz)، فـ `ΔR = c/(2·B_eff) = 1.531 m` (مش `c/(2·fs) = 1.22 m`). الفرق مهم: الخطة بتقول "≈ 1.5 m" والـ 1.531 هو القيمة الصحيحة.
2. **T_CPI = N·dt، مش (N−1)·dt** — bug اتصالح: كنا بنحسب `t[-1]−t[0]` (الـspan) فأعطى 5.025 Hz بدل 5.000 Hz. الـ FFT observation window لـ N عينات منتظمة بـ spacing dt هو `N·dt` (الـ spectrum بيغطي period كامل).
3. **الـ range axis بيستخدم `dl_m` لو موجود، وإلا `c·τ`** — السجل الأب (iq.h5) فيه `dl_m` (bistatic excess) وهو المحور الصحيح فيزيائيًا. S5 بتنقل بس datasets معينة للـlevels فالـ `dl_m` بيتفقّد. أضفته لـ `S4_DATASETS` في `record.py` + الـdemo بيسترجعه من `c·τ` لو السجل ما يحملهوش. ⚠️ **طلب من S5**: انقل `dl_m` لـ iq_L1/L2/L3.h5 في النسخة القادمة.
4. **الـ map شكلها (n_doppler, n_range)** — range على الـcolumns عشان `imshow(extent=[range_m[0], range_m[-1], doppler_hz[-1], doppler_hz[0]])` يرسم range على x و Doppler على y (الاتجاه الراداري القياسي).
5. **نافذة Hann افتراضيًا على المحورين** — قمع sidelobes من غير ما يحرّك الـpeak (موثق بـ test). تقدر تمرّر `range_window=None` / `doppler_window=None` لـ boxcar (للاختبارات).
6. **الـ map لا تعيد اشتقاق الـDoppler** — قانون ص29 محمول من S6: الـmap بتحمل الـDoppler فين ما القانون حطه (على peak الـslow-time FFT). إحنا بس نتحقق إن الـpeak ≈ oracle fd_hz (موثق).
7. **مفيش ملفات عقد جديدة من S7** — نفس سلسلة العقود زي ما هي (`iq.h5 → detections.parquet`): S8 بيستهلك `RangeDopplerMap` object + `s7_metrics.json` كتقرير جودة (مش ملف عقد).
8. **الـ oracle forward model (`oracle_range_doppler`)** — للـtests فقط (زي `oracle_channel` في S6): بيعيد بناء الـmap من الـanswer key عشان يقارن الـwire-side map ضده. الكود الإنتاجي ما بيلمسهوش.

## 5) ليّا طلبات من الفريق

- **S8 (CFAR)**: خد `range_doppler_map()` جاهزة + `RangeDopplerMap.peak()` (لتحديد موقع peak الهدف) + `measure_smearing()` (لتحديد عرض الـmainlobe). تقرير الجودة `data/processed/s7_metrics.json` فيه كل خط الأساس (ΔR=1.53m, ΔfD=5Hz, peak location). محاور الـmap جاهزة في metres/hertz — متستخدمش raw bins في الـCFAR thresholds.
- **S9 (Micro-Doppler)**: نفس نافذة الـCPI (200 صف). الـspectrogram بتاعك شغّال على `slow-time` — نفس المحور الرأسي بتاع الـRD map.
- **S10 (Dashboard)**: الـPNG `s7_rd_map.png` جاهزة للعرض (مع علامة + حمراء على الـpeak). تقدر تعمل `imshow(map, extent=[range_m[0], range_m[-1], doppler_hz[-1], doppler_hz[0]], aspect='auto')` من الـ `RangeDopplerMap` object مباشرة.
- **S5**: انقل `dl_m` لـ iq_L1/L2/L3.h5 في النسخة القادمة (السجل الأب iq.h5 عندها، الـlevels لا).
- **S1**: مفيش عقود جديدة تتسجل — S7 ما فتحش ولا YAML جديد.

## 6) القيود الموثقة (تقرير الحدود)

- **الـmap على pilot axis بس** — نعمل IFFT على 1632 pilot (مش 4096 subcarriers). ده اختيار صحيح فيزيائيًا (الـdata subcarriers فاضية في السجل) بس بيقلل الـrange window من ±2498m. لو الـS3 waveform حُمِّل بـdata symbols مستقبلًا، الـrange axis هيتمدّد تلقائيًا.
- **الـsmearing trade-off مش بائن في const_v** — الهدف 20 m/s بيتحرك 4m في 200ms ≈ 2.6 range bins، والـHann بتجمعها تحت bin واحد. التجربة الـsynthetic (`test_cpi_smearing_grows_with_integration_length`) بتستخدم delay walk 5 ns/s عشان توضح الـtrade-off.
- **الـmap على الـparametric Ĥ** — لو الـsnapshot-LS استُخدم بدل الـparametric، الـsidelobes هتكون أعلى بـ~30dB (الـNMSE floor الفيزيائي). الـparametric هو الاختيار الموثق للـmap.
- **مفيش multi-target support صريح** — الـmap بتحمل كل الأهداف في الـscene (الـS4 synthesizer بيعمل superposition)، بس الـ `peak()` بترجّع أقوى نقطة بس. لو عاوز multi-target detection → S8 (CFAR) بيطلع كل الـpeaks فوق العتبة.

## 7) الأسئلة المتوقعة من الدكتور (R6 — جهّز إجاباتك)

> **"دقتك قد إيه وليه؟"** → `ΔR = c/(2·B_eff) ≈ 1.53 m` نظريًا — و`B_eff` هي الـoccupied_bw (97.92 MHz، مش الـdeclared BW 100 MHz ولا fs 122.88 MHz). الدقة العملية مقاسة على الـpeak: \|Δrange\| = 0.07 m (تحت bin واحد بكثير). الدقة بتتحسّن بزيادة BW أو تقليل الـpilot spacing — التجربة E03 بتوثّق الـtrade-off.

> **"ليه قسّمت/ما قسّمتش على 2؟"** → السيناريو S-0001 **bistatic** (TX/RX منفصلين)، فالـrange = `c·τ` (one-way excess، مش `/2`). الـ`dl_m` dataset هي الـbistatic path excess الفيزيائي الصحيح. الـmonostatic (`c·τ/2`) متاح كخيار لو الـscene اتغيرت.

> **"المحاور bins ولا أمتار؟"** → أمتار وهرتز بالظبط. الـ rescue guide R2 بيوثّق ده كأشهر bug في S7 — وإحنا عملناه test صريح (`test_range_axis_is_in_metres` + `test_doppler_axis_is_in_hertz`).

> **"إزاي الـCPI بيأثر؟"** → الـtrade-off موثق بالقياس: 50ms→ΔfD=20Hz، 200ms→ΔfD=5Hz (يصير أنصاف). الـsmearing بيزيد مع CPI أطول (موثق على synthetic target أسرع) — الـconst_v target بطيء نسبيًا فالتأثير صغير.

> **"إنت بتكتشف الـDoppler ولا بتعيد اشتقاقه؟"** → ما بنعيده. قانون ص29 محمول من S6: الـmap بتحمل الـDoppler فين ما القانون حطه. إحنا بس نتحقق إن الـpeak Doppler ≈ الـoracle fd_hz.

> **"إزاي أعيد تشغيل النتائج؟"** → `seed + config + commit + manifest` (نفس قاعدة S1) + نفس `iq.h5`. الـdemo شغّال بـ seed=42 deterministic.

## 8) روابط سريعة

- **الكود**: `src/echoeye/dsp/range_doppler.py` (الموديول الأساسي) + `src/echoeye/dsp/rd_report.py` (التقرير)
- **الاختبارات**: `tests/test_s7_range_doppler.py` (24 اختبار)
- **الـdemo**: `tools/demo_s7_range_doppler.py` (6 محطات + جدول بوابات + PNG)
- **التقرير**: `data/processed/s7_metrics.json`
- **الصورة**: `data/processed/s7_rd_map.png`

قاعدة ذهبية للمناقشة: أي سؤال إجابته مش عندك → قول: "ده documented في ملف الخطة تحت بند كذا" أو "دي فجوة معروفة وموثقة" — الصدق الموثق أقوى من اجابة ملفقة 💪.

## تحديث 2026-11-29 — إصلاح محور الدوبلر (bug-hunt الشامل)

الفحص الشامل للمشروع (bug-hunt) اكتشف إن `doppler_axis` كانت بترقّم bins الدوبلر بإزاحة **نص bin** لكل CPI زوجي (200 صف): الـDC كان بيتقرأ **+2.5 Hz** بدل 0 Hz — تسمية متناقضة مع docstring الموديول نفسه ("[−N/2, +N/2)"). الإصلاح: `np.fft.fftshift(np.fft.fftfreq(n, d=dt))` (المرجع القياسي لكل parity) + نفس التعميم لـ`delay_bins`.

**الأثر على الأرقام المقاسة (كلها اتولدت من جديد):**

| القياس | قبل | بعد |
|---|---:|---:|
| محور الدوبلر | ±497.5 Hz (الـDC نص bin) | **−500 / +495 Hz** (DC على bin بالظبط) |
| peak Doppler vs key | +182.50 Hz (Δ1.98 Hz) | **+180.00 Hz (Δ0.52 Hz)** |
| RMSE دوبلر real-IQ L2 (run_s8_iq) | 2.25 Hz | **1.52 Hz** |
| `cpi_ms` في real-IQ reports | كان بيحط عدد الصفوف (200) | **200.0 ms** محسوبة من dt الفعلي |

- `s7_rd_map.png` كان بيفشل صامتًا (NameError `rd_12` بيتبلع في try/except) — اتصلح والرسمة بتتكتب فعليًا دلتي.
- الخريطة نفسها (الـpower bins) **ما اتغيرتش** — الإصلاح في تسمية المحور بس؛ كل البوابات فاضلة خضرا، واختبار `test_doppler_axis_is_in_hertz` اتحدث ليقفل السلوك الصحيح (DC على bin بالظبط + span ‏[−500, +495]).
