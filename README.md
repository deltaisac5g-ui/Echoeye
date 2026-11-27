# 🏹 EchoEye — المشروع النهائي (Final Project)

> **EchoEye is a passive bistatic radar: the 5G tower is the illuminator, we are the passive receiver.**

نموذج بحثي: رادار **سلبي ثنائي الاتجاه (Passive Bistatic ISAC)** بيحول أبراج 5G NR لشبكة استشعار
ترصد الطائرات المسيّرة — كشف، تصنيف، وحوكمة قرار. Python فقط، بدون MATLAB، على الـCPU.

⚠️ **ده الكود النهائي المستقل** — بيتبنى من الصفر جوه المجلد ده بالكامل.
المرجع الوحيد للمعايير والعقود هو `PLAN_COMPLETE.md`.

## التشغيل السريع

```bash
py -3.11 -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt
python -m pytest tests/ -v        # اختبارات القبول — كلها خضرا = المشروع سليم (191 حاليًا)
```

## الحالة الحالية (Phase 0 → 1)

| الدور | الملف | الحالة |
|---|---|---|
| S1 Config | `src/echoeye/config.py` + `configs/scene.yaml` | ✅ تحميل + تحقق عقد + فخ الترقيم العلمي مقفول باختبار · n_fft: 4096 (محاذاة بقرار صاحبة S1 — 2026-11-17) |
| S2 Trajectory | `src/echoeye/motion/trajectory.py` + `data/processed/trajectory_*.parquet` + `tools/SIM_Kinematics_fixed.ipynb` | ✅ 6 مسارات + oracle + pytest أخضر |
| S3 Waveform | `src/echoeye/nr/waveform.py` (ملف واحد) + `configs/nr_config.yaml` + `data/processed/tx_samples.npy` + `srs_*.npy` | ✅ OFDM loopback EVM 3.36e-16 + SRS beacon (272 RB, comb-2, سيمبل 13) — 21 اختبار + أداة فريق أحمر · ✅ n_fft متسق (4096 — الانحراف القديم اتقفل بقرار صاحبة S1) |
| S4 Channel (M1–M6 كاملة) | `src/echoeye/channel/` (geometry · doppler · link · echo_gt · synthesis · rejection) + `data/processed/echo_gt_*.parquet` + `iq.h5` + `apps/review_s4.py` | ✅ هندسة بستاتيكية + دوبلر اتجاهي + ميزانية رابط + تركيب صدى بتأخير كسري + **بوابة رفض** (cτ/2 و2v/λ مرفوضان آلياً) + صفحة مراجعة الدكتور — **79 اختبار** (53 M1-M4 + 9 M5 + 17 M6) |
| S5 Realism (L1→L3) | `src/echoeye/realism/` (awgn · hardware · clutter · metrics · pipeline · writer) + `configs/realism.yaml` + `data/processed/iq_{L1,L2,L3}.h5` + `s5_metrics.json` + `tools/demo_s5_realism.py` | ✅ سلّم الواقعية: ضوضاء حرارية (SNR هبط بالـNF بالظبط) + IQ/CFO/SFO (IRR 26dB مقاس) + clutter يخفي الهدف والـMTI يرجعه — **20 اختبار** + كل رقم مقاس من السجل |
| S6 DSP (Sync & Ĥ) | `src/echoeye/dsp/` (sync · channel_est · record · report) + `tests/test_s6_dsp.py` + `tools/demo_s6_dsp.py` + `s6_metrics.json` | ✅ **مُراجَع ضد PLAN_COMPLETE + ربط موثق S1→S6** — بوابة الخطة `NMSE<0.01 على L0` خضرا بالمقدّر البارامتري (−49.4dB؛ LS floor فيزيائي 1/SNR مقاس −19.0dB) + timing matched-filter (معادلة الخطة) + مزامنة SFO⁻¹→CFO⁻¹ (residual −1.33Hz) + قانون ص29 **مقاس** + τ̂ 0.007ns + تقرير جودة لـS7 — **34 اختبار (تغطية آلية 17/17 دالة)** |
| **الإجمالي: 191 اختبار قبول خضرا** | **⚠️ ملاحظة تشغيلية:** `iq.h5` (~329MB) مش شامل في الـZIP — انسخه من حزمة S4 أو ولّده قبل أول pytest (موثق في `HANDOVER_S5.md`) — أو شغّل `run_all.bat` | |
| S7–S8 DSP (RD · CFAR) · S9 Micro-Doppler · S10 Tracking/Dashboard · S11 Trust | — | 🔜 |

## هيكل المجلدات

| المجلد | الغرض |
|---|---|
| `configs/` | سيناريوهات `scene.yaml` (كل تجربة بملف واحد موحد بـseed ثابت) |
| `src/echoeye/` | الكود: `motion/` `nr/` `channel/` `dsp/` `microdoppler/` `track/` `security/` |
| `data/` | `raw/` (غير قابل للتعديل) · `interim/` · `processed/` · `manifests/` |
| `experiments/` | تجارب E01–E11 (config + metrics + figures + manifest) |
| `results/` | مخرجات كل تجربة |
| `apps/` | الداشبورد (S10) |
| `tools/` | سكربتات التشغيل والمراجعة |
| `tests/` | اختبارات القبول لكل مرحلة |

📖 **دليل البداية الكامل: [GUIDE.md](GUIDE.md)**


## S8 — CFAR Detection & Metrics

S8 now provides 2-D CA-CFAR and OS-CFAR, physical measurement-space
detection candidates, explicit Pd/Pfa metric helpers, automated tests,
and a reproducible 1,000-trial Monte-Carlo demo. See `HANDOVER_S8.md`
for the S7 interface, commands, validation and limitations.

## S8 real-IQ validation and Visual Studio Code

- Open this folder in Visual Studio Code; workspace tasks are defined in `.vscode/tasks.json`.
- The uploaded `iq_L1.h5`, `iq_L2.h5`, and `iq_L3.h5` records are included under `data/processed/`.
- Run the S8 unit tests: `python -m pytest tests/test_s8_cfar.py -v`.
- Run the real-IQ S8 evaluation: `python tools/run_s8_iq.py --level L2 --method os`.
- Evaluate cluttered L3 separately: `python tools/run_s8_iq.py --level L3 --method os`.
- Read `REPORT_S8_AR.md` for measured results and limitations. In particular, the L3 target was not detected in the tested oracle gate; a no-target capture and the L0 parent `iq.h5` are not included, so real noise-only Pfa and the complete upstream test suite remain unverified.
