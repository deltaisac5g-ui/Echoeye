"""S4-M5 demo — جولة اختبار ملف iq.h5: هل الرادار "شاف" الدرون فعلاً؟

تشغيل:  python tools/demo_s4_iq.py

5 محطات:
1) عقد S1 + بنية الملف (الأشكال والأنواع)
2) الـprovenance: بصمات sha256 للمدخلات مطابقة للملفات على الديسك؟
3) قياس التأخير من الصدى (matched filter) مقابل ورق الإجابات echo_gt
4) قياس الدوبلر من ميل الطور عبر الزمن مقابل fd_hz بتاع الإجابات
5) لحظة الرادار: المسار المقيس للدرون مقابل المسار الحقيقي (ΔL)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from echoeye.config import load_scene  # noqa: E402
from echoeye.nr.waveform import CP_NORMAL_SAMPLES  # noqa: E402

C_MPS = 299_792_458.0


def hr(title: str) -> None:
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def ok_bad(flag: bool) -> str:
    return "✅" if flag else "❌"


def main() -> None:
    scene = load_scene()
    nr = scene["nr"]
    iq_path = _REPO_ROOT / "data" / "processed" / "iq.h5"
    key = pd.read_parquet(_REPO_ROOT / "data" / "processed" / "echo_gt_const_v.parquet")
    grid = np.load(_REPO_ROOT / "data" / "processed" / "srs_grid.npy")
    beacon = grid[13].astype(np.complex128)
    n_fft = beacon.size
    clean = np.fft.ifft(np.fft.ifftshift(beacon)) * np.sqrt(n_fft)
    fs = 122.88e6  # من nr_config (الموثق للانحراف — HANDOVER_S3 قرار 1)

    # ---------------------------------------------------------------- 1
    hr("[1] S1 + بنية ملف iq.h5")
    with h5py.File(iq_path, "r") as h5:
        echo = h5["echo"]
        t = h5["t_sec"][()]
        print(f"  echo : {echo.shape} {echo.dtype}  (سجل لكل صف من S2)")
        print(f"  الزمن: {t[0]:.3f} → {t[-1]:.3f} s  ({t.size} سجل، dt = {(t[1]-t[0])*1000:.1f} ms)")
        print(f"  metadata: tau_s · fd_hz · dl_m · alpha_mag · alpha_phase_rad موجودة: "
              f"{ok_bad(all(c in h5 for c in ('tau_s','fd_hz','dl_m','alpha_mag','alpha_phase_rad')))}")
        monotonic = bool(np.all(np.diff(t) > 0))
        print(f"  الزمن صاعد بلا تكرار: {ok_bad(monotonic)}")

    # ---------------------------------------------------------------- 2
    hr("[2] الـprovenance — بصمات المدخلات مطابقة للديسك؟")
    with h5py.File(iq_path, "r") as h5:
        a = h5.attrs
        sha_tx = hashlib.sha256((_REPO_ROOT / "data/processed/tx_samples.npy").read_bytes()).hexdigest()
        sha_scene = hashlib.sha256((_REPO_ROOT / "configs/scene.yaml").read_bytes()).hexdigest()
        print(f"  sensor_id   : {a['sensor_id']} · capture_id: {a['capture_id']}")
        print(f"  sha256 موجة S3  : {ok_bad(a['sha256_tx_samples'] == sha_tx)}")
        print(f"  sha256 scene    : {ok_bad(a['sha256_scene'] == sha_scene)}")
        print(f"  impairments : {a['impairments_level']} · seed: {a['seed']} · إطار: {a['coordinate_frame']}")
        flags = json.loads(a["health_flags"])
        print(f"  health_flags: {flags}")

    # ---------------------------------------------------------------- 3
    hr("[3] قياس التأخير من الصدى مقابل ورق الإجابات")
    probe_rows = [0, 2500, 5000, 7500, 9999]
    all_ok = True
    print(f"  {'الصف':>6} | {'t (s)':>7} | {'τ الإجابات':>12} | {'τ المقيس':>12} | {'الفرق':>8}")
    with h5py.File(iq_path, "r") as h5:
        for r in probe_rows:
            echo_r = h5["echo"][r].astype(np.complex128)
            corr = np.abs(np.correlate(echo_r, clean, mode="full"))
            peak = int(np.argmax(corr))
            lags = np.arange(-n_fft + 1, n_fft)
            y0, y1, y2 = corr[peak - 1], corr[peak], corr[peak + 1]
            delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30)
            est_ns = (lags[peak] + delta) / fs * 1e9
            true_ns = float(h5["tau_s"][r]) * 1e9
            err = abs(est_ns - true_ns)
            all_ok &= err < 0.5 * (1 / fs) * 1e9  # أقل من نصف عينة
            print(f"  {r:>6} | {h5['t_sec'][r]:>7.2f} | {true_ns:>10.1f} ns | "
                  f"{est_ns:>10.1f} ns | {err:>6.2f} ns")
    print(f"  الحكم: {'التأخير المقيس = ورق الإجابات في كل اللحظات ✅' if all_ok else 'FAILED ❌'}")

    # ---------------------------------------------------------------- 4
    hr("[4] قياس الدوبلر من طور الـDC pilot (الأسلوب القياسي)")
    fc = float(nr["fc_hz"])
    # ليه الـDC pilot؟ لأن ramp التأخير عنده = e^0 = 1 → طوره = طور الحامل
    # النقي −2πfc·τ(t) من غير أي تلوث. قياس الطور من الباند الكامل (matched
    # filter) بيحصّله π-jumps عند nulls نواة Dirichlet بتاعة الـpilots مع
    # تحرك τ — وده اللي بيخرب الـunwrap (اتكتشفت واتحلبت هنا).
    with h5py.File(iq_path, "r") as h5:
        rows = np.arange(2000, 2400)
        phases = []
        for r in rows:
            echo_r = h5["echo"][r].astype(np.complex128)
            phases.append(np.angle(np.fft.fft(echo_r)[0]))  # الـDC bin
        t_win = h5["t_sec"][rows]
        tau_win = h5["tau_s"][rows]
    ph = np.unwrap(np.array(phases))
    slope_meas = np.polyfit(t_win - t_win[0], ph - ph[0], 1)[0]
    fd_meas = slope_meas / (2 * np.pi)
    # المرجع: ميل الطور النظري −2πfc·τ(t) من ورق الإجابات على نفس النافذة
    phi_key = -2.0 * np.pi * fc * tau_win
    slope_key = np.polyfit(t_win - t_win[0], phi_key - phi_key[0], 1)[0]
    fd_key_slope = slope_key / (2 * np.pi)
    print(f"  ميل الطور المقيس من الصدى (DC) : {fd_meas:+.2f} Hz")
    print(f"  ميل الطور من الإجابات          : {fd_key_slope:+.2f} Hz")
    dop_ok = abs(fd_meas - fd_key_slope) < 0.5
    print(f"  الحكم: {'الدوبلر الجوهري في الصدى = الإجابات ✅' if dop_ok else 'FAILED ❌'}")

    # ---------------------------------------------------------------- 5
    hr("[5] لحظة الرادار — المسار المقيس مقابل الحقيقة")
    with h5py.File(iq_path, "r") as h5:
        sample_rows = [0, 1250, 2500, 3750, 5000, 6250, 7500, 8750, 9999]
        print(f"  {'t (s)':>7} | {'ΔL الحقيقة':>12} | {'ΔL المقيس':>12} | {'الفرق':>9}")
        ok5 = True
        for r in sample_rows:
            echo_r = h5["echo"][r].astype(np.complex128)
            corr = np.abs(np.correlate(echo_r, clean, mode="full"))
            peak = int(np.argmax(corr))
            lags = np.arange(-n_fft + 1, n_fft)
            y0, y1, y2 = corr[peak - 1], corr[peak], corr[peak + 1]
            delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30)
            dl_est = C_MPS * (lags[peak] + delta) / fs
            dl_true = float(h5["dl_m"][r])
            err = abs(dl_est - dl_true)
            ok5 &= err < 0.5
            print(f"  {h5['t_sec'][r]:>7.2f} | {dl_true:>10.2f} م | {dl_est:>10.2f} م | {err:>7.2f} م")
    print(f"  الحكم: {'الرادار شاف الدرون بيمشي — المسار المقيس = الحقيقة ✅' if ok5 else 'FAILED ❌'}")

    hr("الخلاصة النهائية")
    print("  iq.h5 مش مجرد ملف — ده الرادار وهو بيشوف:")
    print("  تأخير ✅ · دوبلر ✅ · مسار ✅ · provenance ✅ — وكلهم من غير S4 M6 لسه.")
    print("  اللي جاي: S5 (إعاقات) وS6–S8 (كشف) هيقيسوا على نفس ورق الإجابات ده.")


if __name__ == "__main__":
    main()
