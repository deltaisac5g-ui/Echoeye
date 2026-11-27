"""Red-team drill — جولة هجمات سلبية على سلسلة S1→S3 (القاعدة الحاكمة 8).

تشغيل:  python tools/red_team_demo.py

إزاي بتشتغل: لكل هجوم بياخد **نسخة معزولة نظيفة** من المشروع في مجلد مؤقت،
يطبّق الهجوم عليها (تعديل كود / تلاعب ببيانات / تخريب scene)، يشغّل
``pytest`` عليها، ويحكم:

- CAUGHT ✅ — الاختبارات فضحت الهجوم (اسم الاختبار الماسك مطبوع)
- ESCAPED ❌ — الهجوم عدّى بحرية (لوجو فوري للفريق: ثغرة تتجاوب)

ملاحظة أمانة: النسخ المؤقتة بتتمسح بعد كل هجوم — المشروع الأصلي ميتلمسش.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_REPO = Path(__file__).resolve().parents[1]
_IGNORE = shutil.ignore_patterns(".venv*", ".idea", ".pytest_cache", "__pycache__")


def _replace(root: Path, rel: str, old: str, new: str) -> None:
    p = root / rel
    text = p.read_text(encoding="utf-8")
    if old not in text:
        raise RuntimeError(f"mutation anchor not found in {rel}: {old!r}")
    p.write_text(text.replace(old, new, 1), encoding="utf-8")


def _a1_waveform_nfft_1024(root: Path) -> None:
    _replace(
        root, "src/echoeye/nr/waveform.py",
        "WAVEFORM_N_FFT = 4096", "WAVEFORM_N_FFT = 1024",
    )


def _a2_drop_sqrt_n(root: Path) -> None:
    _replace(
        root, "src/echoeye/nr/waveform.py",
        ") * np.sqrt(n_fft)", ")",
    )


def _a3_cp_long_288(root: Path) -> None:
    _replace(
        root, "src/echoeye/nr/waveform.py",
        "CP_LONG_SAMPLES = 352", "CP_LONG_SAMPLES = 288",
    )


def _a4_beacon_symbol_5(root: Path) -> None:
    _replace(
        root, "src/echoeye/nr/waveform.py",
        "SRS_SYMBOL_INDEX = N_SYM - 1", "SRS_SYMBOL_INDEX = 5",
    )


def _a5_comb_4(root: Path) -> None:
    _replace(root, "src/echoeye/nr/waveform.py", "SRS_COMB = 2", "SRS_COMB = 4")


def _a6_zero_tx_samples(root: Path) -> None:
    p = root / "data" / "processed" / "tx_samples.npy"
    tx = np.load(p)
    tx[58000:58010] = 0.0  # حفر 10 عينات جسم الـbeacon
    np.save(p, tx)


def _a7_inflate_pilot(root: Path) -> None:
    p = root / "data" / "processed" / "srs_sequence.npy"
    seq = np.load(p)
    seq[100] *= 1.5  # pilot خرج من unit modulus
    np.save(p, seq)


def _a8_config_duplicate_keys(root: Path) -> None:
    p = root / "configs" / "nr_config.yaml"
    with p.open("a", encoding="utf-8") as fh:
        fh.write("\ncp_len: 286\ntotal_tx_samples: 61440\n")  # مفتاح مكرر + legacy


def _a9_unsigned_notation(root: Path) -> None:
    _replace(root, "configs/scene.yaml", "fc_hz: 3.75e+09", "fc_hz: 3.75e9")


def _a10_negative_rcs(root: Path) -> None:
    _replace(root, "configs/scene.yaml", "rcs_sqm: 0.05", "rcs_sqm: -0.05")


ATTACKS: list[tuple[str, str, object]] = [
    ("A1  waveform: WAVEFORM_N_FFT 4096→1024 (كسر فيزياء 100 MHz)", "does not fit",                           _a1_waveform_nfft_1024),
    ("A2  waveform: شيل √N من التعديل (فخ الخطة W2-1)",       "test_tx_power_convention",               _a2_drop_sqrt_n),
    ("A3  waveform: الـCP الطويل 352→288",                    "test_tx_length_matches_cp_structure",    _a3_cp_long_288),
    ("A4  waveform: الـbeacon من سيمبل 13 إلى 5",             "test_srs_beacon_only_symbol_13",         _a4_beacon_symbol_5),
    ("A5  waveform: الـcomb من 2 إلى 4",                      "test_srs_pilot_count_and_comb",          _a5_comb_4),
    ("A6  بيانات: حفر 10 عينات من tx_samples",                "test_independent_replay_reproduces_grid", _a6_zero_tx_samples),
    ("A7  بيانات: تضخيم pilot ×1.5 (كسر unit modulus)",       "test_srs_sequence_unit_modulus",         _a7_inflate_pilot),
    ("A8  config: مفتاح مكرر + cp_len قديم رجع",              "test_config_file_is_clean",              _a8_config_duplicate_keys),
    ("A9  scene: ترقيم علمي بدون إشارة 3.75e9",               "test_fc_hz_is_a_real_number_not_string", _a9_unsigned_notation),
    ("A10 scene: RCS سالب",                                   "SceneError",                             _a10_negative_rcs),
]


def run_pytest(root: Path) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q"],
        cwd=root, capture_output=True, text=True, timeout=180, encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def main() -> None:
    print("=" * 66)
    print("RED-TEAM DRILL | 10 هجمات على سلسلة S1→S3")
    print("=" * 66)

    # Control: نسخة نظيفة لازم تفضل خضرا — من غيرها الحكم ملوش معنى
    control = Path(tempfile.mkdtemp(prefix="rt_control_"))
    shutil.copytree(_REPO, control, dirs_exist_ok=True, ignore=_IGNORE)
    code, out = run_pytest(control)
    shutil.rmtree(control, ignore_errors=True)
    clean = code == 0
    print(f"\n[CONTROL] نسخة نظيفة بدون أي هجوم: {'اخضرار ✅' if clean else 'فشل ❌'}"
          f"  ({out.strip().splitlines()[-1] if out.strip() else ''})")
    if not clean:
        print("  النسخة الأصلية مش سليمة — شغّل الاختبارات الأول قبل الهجمات.")
        return

    caught, escaped = [], []
    for name, expect, mutate in ATTACKS:
        root = Path(tempfile.mkdtemp(prefix="rt_"))
        try:
            shutil.copytree(_REPO, root, dirs_exist_ok=True, ignore=_IGNORE)
            try:
                mutate(root)
            except RuntimeError as exc:
                print(f"\n{name}\n  ⚠️ تعديل الهجوم نفسه فشل: {exc}")
                escaped.append(name)
                continue
            code, out = run_pytest(root)
            hit = code != 0 and expect in out
            if hit:
                caught.append(name)
                print(f"\n{name}\n  CAUGHT ✅ — قبضه: {expect}")
            elif code == 0:
                escaped.append(name)
                print(f"\n{name}\n  ESCAPED ❌ — الهجوم عدّى! الاختبارات فضلت خضرا")
            else:
                caught.append(name)
                first_fail = next(
                    (l for l in out.splitlines() if l.startswith("FAILED")), "؟"
                )
                print(f"\n{name}\n  CAUGHT ✅ (باختبار تاني) — أول فشل: {first_fail.strip()}")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    print("\n" + "=" * 66)
    print(f"النتيجة: قبض {len(caught)}/{len(ATTACKS)} | هرب {len(escaped)}")
    if escaped:
        print("⚠️ هجمات عدّت — لازم اختبار جديد يقفلها فورًا:")
        for name in escaped:
            print(f"   - {name}")
    else:
        print("كل الهجمات اتضبطت — الجدار الحارس شغال. للهجوم اليدوي:")
        print("  انسخ المشروع، عدّل ملف، وشغّل python -m pytest tests/ -v")


if __name__ == "__main__":
    main()
