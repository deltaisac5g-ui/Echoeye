# 📦 تسليم S6 — DSP: المزامنة وتقدير القناة (Sync & Channel Estimation)

**المسلِّم:** صاحب دور S6 · **الحالة: S6 مكتمل — تغطية كاملة لبنود الخطة + ربط موثّق بالسلسلة S1→S5 + مُراجَع ضد PLAN_COMPLETE + مراجع المعادلات القديمة — بوابة الخطة الرسمية (NMSE < 0.01 على L0) خضرا ✅ (2026-11-18)**

---

## 0.1) الربط بالسلسلة S1→S6 (كل حلقة موثقة باختبار، مش بالكلام)

```
S1 scene.yaml ──(seed 42 · scenario S-0001 · snr_db)──► كل المراحل
S2 trajectory_const_v.parquet ──(شبكة 1ms + هندسة)──► S4 echo_gt keys
S3 nr_config.yaml + srs_grid/pilots/sequence ──(beacon sym13 · 1632 pilot · fs/N/SCS/CP)──► S4 M5
S4 synthesis.py ──(iq.h5 = L0 + مفاتيح τ/fd/α/φ)──► S5 pipeline
S5 realism/pipeline.py ──(iq_L1/L2/L3.h5 + cfo_applied_hz + sfo_drift_samples + المقدّرين)──► S6 dsp/
S6 dsp/ ──(Ĥ[f,t] البارامتري + NMSE + تقرير الجودة s6_metrics.json)──► S7 RD maps
                                                     └──(signal_health → SEC-3/S11)
```

| الحلقة | إزاي S6 بياخدها | الاختبار اللي بيثبتها |
|---|---|---|
| **S1** (العقد) | `load_scene()` للـseed/scenario — كل capture_id مشتق منها | `test_s1_to_s6_provenance_chain` |
| **S2** (المسار) | شبكة الزمن 1ms في السجل = شبكة الـtrajectory | `test_s2_trajectory_grid_feeds_the_record` |
| **S3** (الموجة) | الـbeacon grid + مواقع الـpilots + fs/N/SCS — أساس demod/estimation | `test_s6_numerology_contract` + `test_srs_pilot_geometry` |
| **S4** (القناة) | `iq.h5` الأب (L0) + مفاتيح الـoracle (τ, α, φ, fd) جواه | chain test (SEC-1: sha256_parent_iq + lineage) |
| **S5** (الواقعية) | `iq_L1/L2.h5` + مفاتيح التصحيح لكل صف + مقدّرات الـresidual | `test_l2_stored_keys_match_the_plan_equations` + chain test |
| **SEC-1** (الأمان) | سلسلة الـhash: `sha256_parent_iq` = sha الأب الفعلي + `capture_id` = hash(الأب، L2، seed) | `test_s1_to_s6_provenance_chain` |

## 0.2) مصفوفة التغطية الكاملة — كل بند في الخطة ليه دالة واختبار ورقم

| بند PLAN_COMPLETE (ص5 DoD + ص13 الدور) | الدالة في `echoeye.dsp` | الاختبار | الرقم المقاس |
|---|---|---|---|
| **معادلة**: `timing n̂₀ = argmax\|Σ r[n]·s*[n−d]\|` | `sync.timing_delay_samples` | `test_timing_delay_samples_matches_the_stored_tau` + `test_timing_zero_delay_locks_on_zero` | خطأ وسيطي 55.45 milli-sample |
| **معادلة**: `LS: Ĥ[k,l] = Y/X` | `channel_est.estimate_channel_pilots` | `test_channel_estimation_loopback_is_the_oracle_itself` | loopback ≡ oracle (1e-9) |
| **معادلة**: `NMSE للجودة` | `nmse_db` + `nmse_aligned_db` | `test_nmse_law_and_alignment_properties` | قانون المحاذاة مثبت |
| **مهمة**: `Remove CP → FFT` | `channel_est.demod_rows` (CP-less record — no-op موثق) | loopback test | — |
| **مهمة**: `استخراج pilots` | `record.load_iq_level` + `subcarrier_masks` | `test_srs_pilot_geometry` | 1632 pilot، DC=2048 موجود |
| **مهمة**: `تصحيح CFO معروف → تحسين مقاس` | `sync.correct_cfo/sync_record` | `test_l2_sync_residual_cfo_below_gate` + Doppler tests | −301.15 → −1.33 Hz |
| **قبول**: `NMSE < 0.01 على L0` | `channel_est.fit_channel_model` + `channel_estimate_model` | `test_model_fit_nmse_l0_below_the_plan_gate` | **−49.44 dB** (0.0126 → 1.1e-5) |
| **قبول**: `التصحيح يحسّن مقابل غير مصحح` | المزامنة كاملة | `test_l2_without_sync_fails_the_nmse_gate` + `test_l2_after_sync_nmse_below_gate` | +0.20dB → −13.30dB |
| **تحذير**: `لا قسمة على data symbols` | الـbeacon المعروف فقط + رفض الـbins الفاضية | `test_pilot_estimate_rejects_empty_beacon_bins` | loud ValueError |
| **تسليم**: `S7: Ĥ[f,t] + NMSE + تقرير جودة` | `channel_estimate_model` + `report.write_s6_metrics` | `test_s6_metrics_report_contract` | `s6_metrics.json` مكتوب |
| **SEC-3**: `signal_health (SNR منخفض = DEGRADED)` | حقل `signal_health` في التقرير | report contract test | SNR_pilot 19.0 dB |
| **قانون ص29**: `CFO قبل أي Doppler` | `channel_est.doppler_from_phase` | `test_doppler_slope_biased_by_cfo_before_correction` | −119.49 → +180.51 Hz |

## 0) المراجعة ضد المرجع (PLAN_COMPLETE ص5/ص13 + Equations Eq 1.12)

| بند الخطة | التنفيذ | الحكم |
|---|---|---|
| `LS: Ĥ[k,l] = Y/X` عند الـpilots | `estimate_channel_pilots` — بالظبط | ✅ |
| `timing n̂₀ = argmax\|Σ r[n]·s*[n−d]\|` | `timing_delay_samples` — matched filter + تنعيم parabolic | ✅ |
| `تصحيح CFO معروف → تحسين مقاس` | تصحيح بالمفاتيح المخزنة + التحسين **مقاس** (+0.2dB → −13.3dB) | ✅ |
| **`قبوله: NMSE < 0.01 على L0`** | المقدّر البارامتري: **−49.44 dB** (0.01 = −20dB) — بهامش ~30dB | ✅ |
| `التصحيح يحسّن النتيجة مقابل غير مصحح` | مقاس ومثبت (بدون sync = +0.20dB فشل موثق) | ✅ |
| `Remove CP → FFT` | السجل S4 أصلاً beacon-aligned بدون CP — no-op موثق | ✅ (موثق) |
| `لا قسمة على data symbols غير معروفة` | قسمة على الـbeacon المعروف فقط (S3 contract) | ✅ |
| `S6 → S7: Ĥ[f,t] + NMSE + تقرير جودة` | `channel_estimate_model` + `data/processed/s6_metrics.json` | ✅ |
| Eq 1.12 (CFO من CP-repeat) | مش applicable على سجل beacon-only (مفيش CP repeats) — موثق؛ المسار المعتمد: مفاتيح S5 المخزنة + مقدّر S5 التفاضلي | 📝 موثق |
| مناقشة الخطة (LS vs LMMSE) | LS = الـbaseline حرفياً؛ المقدّر البارامتري هو "الأفضل" بدون covariance (القناة single-tap بنية حقيقية) — LMMSE مقارنة مستقبلية | 📝 قرار موثق |

## 1) اللي اتسلّم فعليًا

| الملف | بيعمل إيه | ليه محتاجاه |
|---|---|---|
| `src/echoeye/dsp/sync.py` | **التصحيح العكسي**: SFO⁻¹ → CFO⁻¹ (عكس ترتيب تطبيق S5 بالظبط) بالمفاتيح المخزنة لكل صف + **timing matched-filter** (معادلة الخطة) | نقطة الدخول الوحيدة للمزامنة — `sync_record()` / `timing_delay_samples()` |
| `src/echoeye/dsp/channel_est.py` | تقدير القناة **Ĥ على الـpilots** (LS = معادلة الخطة) + **المقدّر البارامتري** (α̂,τ̂ من 1632 pilot) + إعادة بناء الـoracle + **NMSE** (raw/aligned) + **τ̂** من ميل الطور + **Doppler** من طور الـDC pilot | كل مقياس S6 ومخرجات S7 |
| `src/echoeye/dsp/record.py` | القارئ الموحد لسجلات IQ (`iq.h5` و`iq_{L1,L2,L3}.h5`) — datasets + attrs | نفس الـschema في مكان واحد لـS7/S8 (زي `load_scene` لـS1) |
| `src/echoeye/dsp/report.py` | كاتب **تقرير الجودة** `s6_metrics.json` (artifact التسليم لـS7 — مفاتيح إلزامية) | بند الخطة "S6 → S7: تقرير جودة" |
| `tests/test_s6_dsp.py` | **34 اختبار قبول** (بوابات الخطة + سلسلة S1→S6 + guards — تغطية آلية 17/17 دالة) | إثبات الصحة (تفاصيل تحت) |
| `tools/demo_s6_dsp.py` | جولة عرض من 6 محطات + جدول بوابات الخطة + كتابة التقرير | المراجعة والعرض |

مفيش أي config جديد — كل الأرقام من `nr_config.yaml` + الـdatasets المخزنة جوه السجل نفسه.

## 2) التحقق (شرط القبول)

```bash
python -m pytest tests/ -v
```
**المتوقع: 191 passed** (10=S1 + 27=S2 + 21=S3 + 79=S4 + 20=S5 + **34=S6**) — كل حاجة خضرا، واختبارات S6 بتكمل في ~17 ثانية، وتدقيق آلي بيأكد إن **كل دالة عامة في الـdsp (17/17) ليها اختبار**.

> ⚠️ نفس ملاحظة S5 إلزامية قبل التشغيل: `data/processed/iq.h5` (~329MB) مش شامل في الـZIP —
> ولّده من `synthesis.py` قبل أول pytest (HANDOVER_S5 §7)، وبعدها `pipeline.py` يولّد الـlevels.

## 3) النتائج المقاسة (سجل S-0001، شريحة 1200 صف × 4096، seed=42 — demo_s6_dsp.py)

| المقياس | القبل | القعد | البوابة | الحكم |
|---|---|---|---|---|
| Residual CFO (مقدَّر بمقدّر S5 نفسه) | −301.15 Hz | **−1.33 Hz** | < 5 Hz | ✅ (الباقي ضوضاء المقدّر مش تصحيح ناقص) |
| Residual SFO (نفس المقدّر) | +0.04912 ppm | **−0.000030 ppm** | < 0.005 ppm | ✅ |
| **Timing** n̂₀ (معادلة الخطة) | — | خطأ وسيطي **55.45 milli-sample** | < 0.1 sample | ✅ (الـacquisition الخشن؛ الدقيق هو τ̂) |
| ميل Doppler (DC pilot) قبل التصحيح | **−119.49 Hz** = f_D+Δf بالظبط | — | إزاحة = Δf موثقة | ✅ قانون ص29 **مقاس مش متزعم** |
| ميل Doppler بعد التصحيح | — | **+180.51 Hz** (المفتاح +180.52) | ±5 Hz | ✅ |
| **NMSE snapshot-LS** — L0 | — | **−19.00 dB** = 1/SNR_pilot بالظبط | قانون فيزيائي ±1.5dB | ✅ (الـfloor — **مش قادر يعدي −20dB أبداً**) |
| **NMSE بارامتري — L0** | — | **−49.44 dB** (0.0126 → 1.1e-5) | **بوابة الخطة < 0.01 (−20dB)** | ✅ **بوابة الخطة الرسمية خضرا بهامش ~30dB** |
| NMSE بارامتري — L1 / L2-sync | — | **−44.03 / −43.82 dB** | < 0.01 | ✅ |
| NMSE aligned — L1 (LS) | — | −13.55 dB | ≤ −10 dB | ✅ الهبوط 5.45dB ≈ NF=5dB |
| NMSE aligned — L2 **بدون** sync | — | **+0.20 dB** | لازم يفشل | ✅ الفشل الموثق (decorrelation ≈ 0dB) |
| τ̂ من ميل الطور مقابل المفتاح | — | **خطأ وسيطي 0.007 ns** | < 5 ns | ✅ (دقة الـbin = 10.2 ns) |

## 4) قرارات مقفولة لازم الفريق يعرفها

1. **بوابة الخطة الرسمية `NMSE < 0.01 على L0` بتتعدي بالمقدّر البارامتري مش بالـLS** — قانون فيزيائي مقاس: أي مقدّر snapshot عنده floor = 1/SNR_pilot (مقاس −19.00dB بالظبط عند 19dB، أي 0.0126 > 0.01). القناة هنا **single-tap بنية حقيقية** (قانون تركيب S4)، فتقدير (α̂, τ̂) من الـ1632 pilot بتوسط الضوضاء coherent → −49.44dB. ده estimation شرعي (مدخلاته السجل + الـbeacon بس) — مش oracle leakage. LS يفضل موجود كالـbaseline (معادلة الخطة حرفياً). مناقشة LMMSE في الخطة محتاجة covariance موثوق — مقارنة مستقبلية، مش شرط للبوابة.
2. **ترتيب التصحيح = SFO⁻¹ ثم CFO⁻¹** — عكس ترتيب التطبيق في S5 (IQ→CFO→SFO). البناء المعكوس في أي اختبار (CFO∘SFO) **مش بيتراجع** وسيب residual fast-time ramp ~2e-4 — مثبت باختبار السلسلة الكاملة.
3. **الـφ0 (0.3 rad) مش dataset مخزنة عمدًا** — طور ثابت مشترك مش قابل للمعرفة على السلك. المقدّر بيشيله كجزء من الطور المطلق للقناة، والـNMSE بيتحكم **phase-aligned** بـscalar معقد واحد. **المقام في الـaligned NMSE هو ‖ref‖² الأصلي دايماً** (باغ تم اكتشافه وإصلاحه: قسمة على ‖c·ref‖² كانت بتفرقع +64dB للسجلات المتفككة — موثق جوه الكود).
4. **قانون الخطة ص29 مثبت بالقياس مش بالتزعم**: ميل طور الـDC pilot قبل التصحيح = f_D + Δf (الإزاحة = −300Hz بالظبط)، وبعد التصحيح = f_D. DC (bin 2048) **فعلاً pilot** في comb-2 offset-0 — مثبت باختبار الهندسة.
5. **التصحيح بالمفاتيح المخزنة فقط** (`cfo_applied_hz` / `sfo_drift_samples` لكل صف) — `realism.yaml` لسه ممنوع يتقرأ غير بـ`load_realism()` (الاختبارات بس بتقراه للمقارنة oracle-style). Eq 1.12 في دليل المعادلات (CFO من CP-repeats) مش applicable على سجل beacon-only — موثق في HANDOVER §0.
6. **الـIQ imbalance (β) مش بيتصحح في المزامنة** — ده عيب كسب مش عيب ساعة؛ صورته بتعدّي تقدير القناة عند |β/α|² ≈ −26 dB (أثرها على الـNMSE ≈ 0.0025 linear — مهمل قدام −13.5dB).
7. **τ̂ بيعمل unwrap على محور التردد** — الطور الخام sawtooth (ramp ±46 rad عند τ≈0.15µs)؛ الخطوة بين pilot والتاني (60kHz) ≪ π فالـunwrap مضبوط.
8. **مفيش ملفات عقد جديدة من S6** — سلسلة العقود زي ما هي (`iq.h5 → detections.parquet`): S7/S8 بيستهلكوا دوال الـdsp مباشرة + `s6_metrics.json` كتقرير جودة (مش ملف عقد).

## 5) ليّا طلبات من الفريق

- **S7 (RD maps)**: خد `sync_record()` جاهزة + `channel_estimate_model()` (الـĤ[f,t] البارامتري — اللي E09 بطلب) — نافذة الـCPI الموثقة = أول 200 صف (f_D ≈ +180Hz)، والـDoppler اقراه من الـDC pilot **بعد** المزامنة (قانون ص29). تقرير الجودة `data/processed/s6_metrics.json` فيه كل خط الأساس (NMSE/residuals/بوابات الخطة).
- **S8 (CFAR)**: نفس قواعد القياس — الأرقام المقاسة دي هي خط الأساس لأي بوابة كشف.
- **S1**: مفيش عقود جديدة تتسجل — S6 ما فتحش ولا YAML جديد.

## 6) القيود الموثقة (تقرير الحدود)

- تقدير القناة **LS نقطة-نقطة** (كل snapshot مستقل، من غير متوسط زمني) — متوسط على نافذة هيحسّن الـNMSE ~3dB بس هيعمّي الحركة؛ قرار متعمد يفضل في S7.
- الـSFO كبير (حتى 61 عينة @ 10s) بيوزّع طاقة النبضة على bins فاضية (الـfractional delay unitary إجماليًا مش لكل bin) — القياس عند الـpilots بس، فالـĤ المقاس أضعف شوية من الـoracle عند الصفوف المتأخرة (norm ratio 1.023).
- الـresidual CFO المتبقي (−1.33Hz) = ضوضاء مقدّر S5 التفاضلي على 200 صف — مش تصحيح ناقص.
- التمدد جوه الصف المتجاهَل (ε·n ≤ 0.4 عينة) إرث قرار S5 الموثق — التطبيق والتصحيح الاتنين على نفس الموديل فالتراجع مضبوط.

## 7) التشغيل من صفر (بدون استلام أي ملف داتا)

```bash
py -3.11 -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

# 1) السوت كله أخضر قبل أي حاجة (بيولّد مشاهد S2 لو ناقصة)
python -m pytest tests/ -v                            # المتوقع: 191 passed

# 2) سجل S4 الأب + سلّم S5 (لو data/processed ناقصة) — من checkout نظيف
python src/echoeye/channel/synthesis.py const_v       # iq.h5 (~330 MB)
python src/echoeye/realism/pipeline.py                # iq_L1/L2/L3.h5 + s5_metrics.json

# 3) جولة العرض + جدول البوابات
python tools/demo_s6_dsp.py                           # المتوقع: ALL GATES GREEN
```

**ملاحظة إعادة التوليد:** الـcapture_ids بتاعة الـlevels (9b48a4…/74e70a…/c1486a…) **مطابقة للتسليم الأصلي** وكل الأرقام المقاسة مطابقة (SNR/IRR/CFO/SCR/IF) — إثبات إن المحتوى deterministic. الـsha256 بتاع **ملف** الـHDF5 ممكن يختلف مع إصدار h5py مختلف (metadata بتاع الحاوية) — ضمان التكرار الحقيقي هو `test_seed_reproducibility_bit_identical` جوه نفس البيئة.
