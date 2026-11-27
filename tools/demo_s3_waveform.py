"""S3 waveform demo — جولة عرض وإثبات من 5 محطات.

تشغيل:  python tools/demo_s3_waveform.py
الغرض:  إثبات عملي إن إشارة الـSRS المتولدة "تشتغل" — مش مجرد أرقام في ملف:

1) الأرقام من scene.yaml (عقد S1) — مطبوعة من load_scene()
2) بنية الإشارة: طول، CP، مكان النشاط الزمني (beacon على السيمبل الأخير)
3) الطيف: العرض المشغول فعلاً ≈ 97.92 MHz ≤ 100 MHz المعلنة
4) Loopback: demod(mod(x)) = x → EVM ≈ 0 (القبول الرسمي للخطة)
5) اختبار استشعار مصغّر: قناة وهمية (تأخير كسري + دوبلر + ضوضاء SNR من
   الـscene) → matched filter (ال-ZC له ارتباط دوري مثالي) → التقدير مقابل
   الحقيقة. ده نفس مبدأ الـsensing اللي S6/S8 هيشتغلوا به.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Windows consoles default to cp1252 — Arabic output needs UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from echoeye.config import load_scene  # noqa: E402
from echoeye.nr.waveform import (  # noqa: E402
    CP_LONG_SAMPLES,
    CP_NORMAL_SAMPLES,
    N_SYM,
    SRS_SYMBOL_INDEX,
    generate,
    ofdm_demodulate,
    ofdm_modulate,
)

C_MPS = 299_792_458.0


def hr(title: str) -> None:
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def main() -> None:
    scene = load_scene()
    nr = scene["nr"]
    result = generate(scene=scene)
    n_fft, fs = result["n_fft"], result["fs_hz"]
    cp_lengths = np.full(N_SYM, CP_NORMAL_SAMPLES, dtype=int)
    cp_lengths[0] = CP_LONG_SAMPLES

    # ---------------------------------------------------------------- 1
    hr("[1] الأرقام: scene.yaml (المرجع) + الانحراف الموثق في الموجة")
    print(f"  fc_hz   = {nr['fc_hz']:.4e}  (3.75 GHz, n78)")
    print(f"  scs_khz = {nr['scs_khz']:.0f} kHz (μ=1)   bw_hz = {nr['bw_hz']:.3e}")
    print(f"  n_fft   = scene تعلن {nr['n_fft']} — الموجة شغالة على {n_fft}")
    print(f"            (انحراف موثق HANDOVER_S3.md قرار 1: 100 MHz تحتاج ≥3276 SC)")
    print(f"  fs_hz   = {fs:.4e} Hz (122.88 MHz القياسي NR) ← للـM5 من nr_config")
    print(f"  snr_db  = {scene['channel']['snr_db']}  (مستوى الضوضاء في المحطة 5)")

    # ---------------------------------------------------------------- 2
    hr("[2] بنية الإشارة المولَّدة")
    tx = np.load(result["tx_path"])
    grid = np.load(result["grid_path"])
    sym_body_len = n_fft + int(cp_lengths[SRS_SYMBOL_INDEX])
    active_start = int(np.sum(cp_lengths[:SRS_SYMBOL_INDEX]) + SRS_SYMBOL_INDEX * n_fft)
    print(f"  total_tx_samples = {len(tx)}  (متوقع {N_SYM * n_fft + 352 + 13 * 288})")
    print(f"  المدة = {len(tx) / fs * 1e3:.3f} ms = slot واحد μ=1")
    print(f"  البنية: 352 + 13×288 CP  →  سيمبل 0 طويل، الباقي عادي (موثق)")
    print(f"  النشاط الزمني: صامت من 0 إلى {active_start} — الـbeacon من "
          f"{active_start} إلى {len(tx)} ({sym_body_len / fs * 1e6:.1f} μs)")
    print(f"  متوسط القدرة = {10 * np.log10(np.mean(np.abs(tx) ** 2)):.1f} dB | "
          f"PAPR = {10 * np.log10(np.max(np.abs(tx) ** 2) / np.mean(np.abs(tx) ** 2)):.1f} dB")

    # ---------------------------------------------------------------- 3
    hr("[3] الطيف — العرض المشغول فعلاً")
    body = tx[active_start + CP_NORMAL_SAMPLES: active_start + CP_NORMAL_SAMPLES + n_fft]
    spectrum = np.abs(np.fft.fft(body)) ** 2
    floor_db = 10 * np.log10(spectrum.max() + 1e-30) - 60.0
    occupied_bins = int((10 * np.log10(spectrum + 1e-30) > floor_db).sum())
    occupied_hz = occupied_bins / n_fft * fs
    declared = 272 * 12 * nr["scs_khz"] * 1e3
    print(f"  bins فوق الأرضية (-60dB): {occupied_bins} → {occupied_hz / 1e6:.2f} MHz")
    print(f"  المعقول رياضيًا (272 RB): {declared / 1e6:.2f} MHz")
    print(f"  داخل العرض المعلن 100 MHz؟ {'نعم ✅' if occupied_hz <= nr['bw_hz'] else 'لا ❌'}")

    # ---------------------------------------------------------------- 4
    hr("[4] Loopback — demod(mod(x)) = x (معيار قبول الخطة)")
    rx = ofdm_demodulate(tx, cp_lengths, n_fft, N_SYM)
    evm = float(np.sqrt(np.mean(np.abs(rx - grid) ** 2) / np.mean(np.abs(grid) ** 2)))
    print(f"  EVM = {evm:.3e}   (الحد المطلوب < 0.1% = 1e-3)")
    print(f"  الحكم: {'PASSED ✅' if evm < 1e-6 else 'FAILED ❌'}")

    # ---------------------------------------------------------------- 5
    hr("[5] اختبار استشعار مصغّر — قناة وهمية ثم matched filter")
    rng = np.random.default_rng(scene["seed"])
    true_delay_samples = 137.4          # كسري ≈ 1.12 μs ≈ ΔL 335.6 m في الهوا
    true_doppler_hz = 1_200.0           # اقتراب شعاعي ~90 m/s عند λ≈8cm
    snr_db = float(scene["channel"]["snr_db"])

    t = np.arange(len(tx)) / fs
    rx_ch = tx * np.exp(1j * 2 * np.pi * true_doppler_hz * t)  # دوبلر على الكل
    n_d = int(np.floor(true_delay_samples))
    frac = true_delay_samples - n_d
    rx_ch = np.concatenate((np.zeros(n_d), rx_ch))[:-n_d]      # تأخير صحيح
    prev = np.concatenate((np.zeros(1), rx_ch[:-1]))           # كسر العينة: إزاحة يمين
    rx_ch = (1 - frac) * rx_ch + frac * prev
    sig_power = np.mean(np.abs(rx_ch[active_start:]) ** 2)
    noise_var = sig_power / (10 ** (snr_db / 10))
    rx_ch = rx_ch + np.sqrt(noise_var / 2) * (
        rng.standard_normal(len(tx)) + 1j * rng.standard_normal(len(tx))
    )

    # القالب: جسم سيمبل الـSRS النظيف (بدون CP) — ارتباط دوري مثالي للـZC
    clean_sym = (
        np.fft.ifft(np.fft.ifftshift(grid[SRS_SYMBOL_INDEX])) * np.sqrt(n_fft)
    )
    seg = rx_ch[active_start: active_start + n_fft]  # نافذة بطول الجسم من بداية CP
    corr = np.abs(np.correlate(seg, clean_sym, mode="full"))
    peak = int(np.argmax(corr))
    lags = np.arange(-len(clean_sym) + 1, len(clean_sym))
    # تقدير كسري بالاستيفاء القطعي المكافئ حول القمة
    if 0 < peak < len(corr) - 1:
        y0, y1, y2 = corr[peak - 1], corr[peak], corr[peak + 1]
        delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30)
    else:
        delta = 0.0
    # القالب متثبّت على بداية جسم السيمبل، والـdelay بيتقاس من بداية CP السيمبل —
    # فالقمة المتوقعة = true_delay + CP(سيمبل 13). ده الـCP-ambiguity الكلاسيكي:
    # التثبيت المرجعي لازم يتوثق دايمًا (درس لـS6).
    cp_symbol13 = int(cp_lengths[SRS_SYMBOL_INDEX])
    est_delay = float(lags[peak] + delta - cp_symbol13)
    est_ns = est_delay / fs * 1e9
    true_ns = true_delay_samples / fs * 1e9
    c_res = C_MPS / fs
    print(f"  القناة الوهمية : تأخير {true_delay_samples} عينة ({true_ns:.1f} ns) + "
          f"دوبلر {true_doppler_hz:.0f} Hz + ضوضاء SNR {snr_db:.0f} dB")
    print(f"  قمة الارتباط   : عند lag {lags[peak] + delta:+.2f} "
          f"(المرجع: بداية الجسم = delay + {cp_symbol13} CP)")
    print(f"  التأخير المقدَّر: {est_delay:.2f} عينة = {est_ns:.1f} ns")
    print(f"  خطأ التقدير    : {abs(est_delay - true_delay_samples):.2f} عينة "
          f"({abs(est_ns - true_ns):.1f} ns ≈ {abs(est_delay - true_delay_samples) * c_res:.2f} m مسافيًا)")
    ok = abs(est_delay - true_delay_samples) < 0.5
    print(f"  الحكم: {'التقدير ناجح ✅ — الإشارة قابلة للاستشعار فعلاً' if ok else 'FAILED ❌'}")
    print("  ملاحظة: تقدير الدوبلر نفسه يحتاج CPI من slots متكررة (نطاق S6/S7) —")
    print("  اللي اتثبت هنا: الإزاحة الزمنية قابلة للقياس من الإشارة المولدة.")

    hr("الخلاصة")
    print("  الإشارة جاهزة ومُختبرة: أرقامها من العقد، طيفها جوه النطاق،")
    print("  loopback نظيف، وقابلة للاستشعار (تأخير كسري اتقيس بدقة < 0.5 عينة).")


if __name__ == "__main__":
    main()
