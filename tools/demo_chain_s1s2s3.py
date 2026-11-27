"""Chain demo — ربط S1→S2→S3 end-to-end: إثبات إن الثلاثة نظام واحد.

تشغيل:  python tools/demo_chain_s1s2s3.py

الفكرة: مش محاضرة عن الربط — تطبيق فعلي للسلسلة على لحظة واحدة من الزمن:

  S1 (scene.yaml)   → الأرقام: مواقع البرج والمستقبل + fc + SNR
  S2 (trajectory)   → حركة الهدف الرسمي T-01 في لحظة t (من ملف const_v)
  S4-glue (channel) → الهندسة البستاتيكية: ΔL و τ و fD من حركة S2
  S3 (waveform)     → تطبيق القناة على tx_samples ثم القياس من الإشارة نفسها
                      (matched filter) ومقارنة المقاس بالمحسوب من الحركة

لو المقاس = المحسوب → السلسلة موصولة فعلاً وS4 M5 يبدأ على أرض صلبة.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from echoeye.config import load_scene  # noqa: E402
from echoeye.channel.geometry import C_MPS, compute_geometry  # noqa: E402
from echoeye.channel.doppler import compute_doppler  # noqa: E402
from echoeye.nr.waveform import (  # noqa: E402
    CP_LONG_SAMPLES,
    CP_NORMAL_SAMPLES,
    N_SYM,
    SRS_SYMBOL_INDEX,
    generate,
    ofdm_modulate,
)

S1 = "S1"
S2 = "S2"


def hr(title: str) -> None:
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def main() -> None:
    scene = load_scene()
    nr = scene["nr"]
    result = generate(scene=scene)
    n_fft, fs = result["n_fft"], result["fs_hz"]
    tx = np.load(result["tx_path"])
    grid = np.load(result["grid_path"])

    cp_lengths = np.full(N_SYM, CP_NORMAL_SAMPLES, dtype=int)
    cp_lengths[0] = CP_LONG_SAMPLES
    active_start = int(cp_lengths[:SRS_SYMBOL_INDEX].sum() + SRS_SYMBOL_INDEX * n_fft)
    cp_symbol13 = int(cp_lengths[SRS_SYMBOL_INDEX])

    # ---------------------------------------------------------------- 1
    hr("[1] S1 — عقد المشهد (المصدر الوحيد لكل الأرقام)")
    tx_xyz = tuple(scene["geometry"]["tx_xyz_m"])
    rx_xyz = tuple(scene["geometry"]["rx_xyz_m"])
    print(f"  البرج Tx = {tx_xyz} م · المستقبل Rx = {rx_xyz} م")
    print(f"  fc = {nr['fc_hz']:.3e} Hz → λ = {C_MPS / nr['fc_hz'] * 100:.2f} cm")
    print(f"  SNR التجربة = {scene['channel']['snr_db']} dB · target T-01")

    # ---------------------------------------------------------------- 2
    hr("[2] S2 — حركة T-01 من الملف الرسمي (const_v)")
    traj = pd.read_parquet(_REPO_ROOT / "data" / "processed" / "trajectory_const_v.parquet")
    t_pick = 4.0  # لحظة فيها دوبلر غير صفري (عند t=5 الهدف في مستوى Tx/Rx → fD=0 لحظيًا)
    row = traj[traj.t_sec == t_pick].iloc[0]
    p = (float(row.x_m), float(row.y_m), float(row.z_m))
    v = (float(row.vx_mps), float(row.vy_mps), float(row.vz_mps))
    t01 = scene["targets"][0]
    expected = tuple(t01["p0_m"][i] + t01["v0_mps"][i] * t_pick for i in range(3))
    link_12 = all(abs(p[i] - expected[i]) < 1e-6 for i in range(3))
    print(f"  عند t = {t_pick} s: p = {p} م · v = {v} م/ث")
    print(f"  تحقق الربط S1→S2 (p == p0 + v0·t من scene): {ok_bad(link_12)}")

    # ---------------------------------------------------------------- 3
    hr("[3] الهندسة البستاتيكية — الغراء بين حركة S2 وأرقام S1")
    frame = traj[traj.t_sec == t_pick].copy()
    geom = compute_geometry(frame, tx_xyz, rx_xyz)
    dop = compute_doppler(frame, geom, tx_xyz, rx_xyz, nr["fc_hz"])
    tau_true = float(geom.tau_s.iloc[0])          # التأخير الزائد بالثانية
    dl_true = float(geom.dl_m.iloc[0])            # المسار الزائد بالمتر
    fd_true = float(dop.fd_hz.iloc[0])            # الدوبلر بهرفنا الموثق
    print(f"  ΔL = {dl_true:.3f} م  →  τ = {tau_true * 1e9:.2f} ns  →  "
          f"بالعينات = {tau_true * fs:.2f} عينة")
    print(f"  fD = {fd_true:+.1f} Hz (اقتراب موجب — الـconvention الموثق في S4)")

    # ---------------------------------------------------------------- 4
    hr("[4] S3 — تطبيق القناة على الموجة لحظة القياس")
    rng = np.random.default_rng(scene["seed"])
    applied_samples = tau_true * fs
    n_d, frac = int(np.floor(applied_samples)), applied_samples - int(np.floor(applied_samples))

    t = np.arange(len(tx)) / fs
    rx_ch = tx * np.exp(1j * 2 * np.pi * fd_true * t)          # دوبلر من هندسة S2
    rx_ch = np.concatenate((np.zeros(n_d), rx_ch))[:-n_d]       # تأخير τ من هندسة S2
    prev = np.concatenate((np.zeros(1), rx_ch[:-1]))
    rx_ch = (1 - frac) * rx_ch + frac * prev                    # الكسر
    sig_power = np.mean(np.abs(rx_ch[active_start:]) ** 2)
    noise_var = sig_power / (10 ** (scene["channel"]["snr_db"] / 10))
    rx_ch = rx_ch + np.sqrt(noise_var / 2) * (
        rng.standard_normal(len(tx)) + 1j * rng.standard_normal(len(tx))
    )
    print(f"  طبقنا على tx_samples: تأخير {applied_samples:.2f} عينة "
          f"(= τ الهندسة) + دوبلر {fd_true:+.1f} Hz + ضوضاء SNR {scene['channel']['snr_db']:.0f} dB")

    # ---------------------------------------------------------------- 5
    hr("[5] القياس من الإشارة نفسها — هل السلسلة موصولة؟")
    clean_sym = ofdm_modulate(grid[SRS_SYMBOL_INDEX:SRS_SYMBOL_INDEX + 1], np.array([0]), n_fft)
    seg = rx_ch[active_start: active_start + n_fft]
    corr = np.abs(np.correlate(seg, clean_sym, mode="full"))
    peak = int(np.argmax(corr))
    lags = np.arange(-len(clean_sym) + 1, len(clean_sym))
    if 0 < peak < len(corr) - 1:
        y0, y1, y2 = corr[peak - 1], corr[peak], corr[peak + 1]
        delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30)
    else:
        delta = 0.0
    est_samples = float(lags[peak] + delta) - cp_symbol13  # المرجع: بداية الجسم
    tau_est = est_samples / fs
    dl_est = C_MPS * tau_est
    err_samples = abs(est_samples - applied_samples)
    print(f"  المقاس من الموجة : τ = {tau_est * 1e9:.2f} ns  (ΔL = {dl_est:.3f} م)")
    print(f"  المحسوب من S2    : τ = {tau_true * 1e9:.2f} ns  (ΔL = {dl_true:.3f} م)")
    print(f"  خطأ القياس       : {err_samples:.2f} عينة "
          f"({abs(tau_est - tau_true) * 1e9:.1f} ns ≈ {abs(dl_est - dl_true):.2f} م)")
    connected = err_samples < 0.5
    print(f"  الحكم: {'السلسلة S1→S2→S3 موصولة فعلاً ✅' if connected else 'FAILED ❌'}")

    hr("الخلاصة")
    print("  رقم من S1 + حركة من S2 + موجة من S3 = قياس واحد متطابق.")
    print("  مش ثلاث جزر — نظام واحد. وده نفس المسار اللي M5 هيشتغل بيه،")
    print("  بس هنا اتثبت end-to-end قبل ما تبدأي.")


def ok_bad(flag: bool) -> str:
    return "✅" if flag else "❌"


if __name__ == "__main__":
    main()
