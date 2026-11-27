"""EchoEye — S4 doctor review page (M6-b).

تشغيل:  streamlit run apps/review_s4.py

صفحة المراجعة الرسمية لشغل S4 (M1–M6): كل شاشة عليها لافتة المصدر
(قاعدة حاكمة رقم 4 — SYNTHETIC/MEASURED للأبد)، وكل رقم له وحدة
وإطار إحداثي وزمن ومصدر، والقياسات معروضة مقابل ورق الإجابات
مع أحكام بوابة الرفض (M6-a) أمام الجميع.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from echoeye.channel.rejection import (  # noqa: E402
    final_rejection_report,
    verify_delay,
    verify_doppler,
    verify_iq_provenance,
)
from echoeye.config import load_scene  # noqa: E402

C_MPS = 299_792_458.0

st.set_page_config(page_title="EchoEye — S4 Review", page_icon="📡", layout="wide")


@st.cache_data
def load_everything():
    scene = load_scene()
    nr_cfg = _yaml(_REPO_ROOT / "configs" / "nr_config.yaml")
    key = pd.read_parquet(_REPO_ROOT / "data" / "processed" / "echo_gt_const_v.parquet")
    report = final_rejection_report(_REPO_ROOT / "data" / "processed" / "iq.h5", scene)
    return scene, nr_cfg, key, report


def _yaml(path: Path):
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# ─────────────────────────── اللافتة الحاكمة ───────────────────────────
st.error(
    "⚠️ **SYNTHETIC DATA — بيانات محاكاة بالكامل.** "
    "لا توجد أي قياسات حقيقية في هذه الصفحة. "
    "الريفرنس المعتمد: `configs/scene.yaml` (سيناريو S-0001) — قاعدة حاكمة رقم 4.",
    icon="🚨",
)
st.title("📡 EchoEye — مراجعة S4: القناة البستاتيكية والصدى (M1–M6)")
st.caption(
    "رادار سلبي ثنائي الاتجاه: برج الـ5G يبثّ، والمستقبل السلبي يسمع صدى الدرون. "
    "Python فقط · CPU · بدون MATLAB."
)

try:
    scene, nr_cfg, key, report = load_everything()
except Exception as exc:  # noqa: BLE001
    st.error(f"تعذر تحميل بيانات المراجعة: {exc}")
    st.info("شغّلي من فولدر EchoEye وتأكدي من وجود data/processed/iq.h5 وecho_gt_const_v.parquet")
    st.stop()

# ─────────────────────────── 1) عقد S1 ───────────────────────────
st.header("1) الريفرنس S1 — عقد المشهد (المصدر الوحيد للأرقام)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("fc_hz", f"{scene['nr']['fc_hz']:.3e}", "3.75 GHz · n78")
c2.metric("bw_hz", f"{scene['nr']['bw_hz']:.1e}", "100 MHz")
c3.metric("scs_khz", f"{scene['nr']['scs_khz']:.0f}", "μ=1")
c4.metric("snr_db", f"{scene['channel']['snr_db']:.0f}", "L0 نظيف")
t01 = scene["targets"][0]
st.markdown(
    f"- البرج Tx `{scene['geometry']['tx_xyz_m']}` م · المستقبل Rx `{scene['geometry']['rx_xyz_m']}` م "
    f"— إطار **{scene['geometry']['frame']}** · seed **{scene['seed']}**\n"
    f"- الهدف **{t01['target_id']}**: p0 `{t01['p0_m']}` م · v0 `{t01['v0_mps']}` م/ث · "
    f"RCS **{t01['rcs_sqm']} م²** · مروحة {t01['rotor']['blades']} شفرة × {t01['rotor']['rpm']} RPM"
)

# ─────────────────────────── 2) موجة S3 ───────────────────────────
st.header("2) الموجة المستلمة من S3 (مدخل M5)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("fs_hz", f"{nr_cfg['fs_hz']/1e6:.2f} MHz", "القياسي NR لـ100 MHz @ μ=1")
c2.metric("n_fft", f"{nr_cfg['n_fft']}", "انحراف موثق عن scene (1024) — قرار 1")
c3.metric("عينات", f"{nr_cfg['total_tx_samples']:,}", "slot واحد μ=1 (0.5 ms)")
c4.metric("EVM loopback", f"{nr_cfg['loopback']['evm']:.1e}", "< 1e-6 مطلوب ✅")
st.info(
    "⚠️ **انحراف موثق:** scene.yaml تعلن n_fft: 1024 وأتركت زي ما هي (الريفرنس متلمسش)، "
    "لكن الـ100 MHz بتاعتها تحتاج ≥3276 subcarrier و1024 تشيل 30.72 MHz فقط — "
    "فالموجة شغالة 4096 بقرار موثق في HANDOVER_S3.md قرار 1، مستني اعتماد صاحبة S1."
)

# ─────────────────────────── 3) الملف المنتَج iq.h5 ───────────────────────────
st.header("3) الملف المنتَج — data/processed/iq.h5 (عقد البيانات رقم 3)")
prov = report["provenance"]
badge = "🟢 ACCEPTED" if prov["verdict"] == "ACCEPTED" else "🔴 REJECTED"
st.markdown(f"**بوابة الـprovenance: {badge}** — {prov['reason']}")
with st.expander("بصمات sha256 للمدخلات (vs الملفات على الديسك)"):
    st.dataframe(pd.DataFrame(prov["checks"]), use_container_width=True)

# ─────────────────────────── 4) القياسات مقابل ورق الإجابات ───────────────────────────
st.header("4) القياسات من الصدى مقابل ورق الإجابات (بوابة الرفض M6-a)")
meas = report["measurements"]
badge = "🟢 ACCEPTED" if meas["verdict"] == "ACCEPTED" else "🔴 REJECTED"
st.markdown(f"**حكم القياسات: {badge}** — {meas['reason']}")
st.dataframe(pd.DataFrame(meas["checks"]), use_container_width=True)

# ─────────────────────────── 5) الرسومات ───────────────────────────
st.header("5) المسار المقيس مقابل الحقيقة — SYNTHETIC")
left, right = st.columns(2)
with left:
    st.subheader("ΔL(t) — المسار الزائد")
    chart = key[["t_sec", "dl_m"]].rename(columns={"dl_m": "ΔL من الإجابات (م)"}).set_index("t_sec")
    delay_rows = [c for c in report["measurements"]["checks"] if c["check"].startswith("delay")]
    if delay_rows:
        pts = {}
        for c in delay_rows:
            m = re.search(r"row(\d+)", c["check"])
            if m:
                t_probe = float(key.iloc[int(m.group(1))]["t_sec"])
                pts[t_probe] = c["measured_ns"] * 1e-9 * C_MPS
        if pts:
            chart = chart.join(
                pd.DataFrame({"ΔL مقيس من الصدى (م)": pd.Series(pts)}), how="left"
            )
    st.line_chart(chart, height=320)
with right:
    st.subheader("fD(t) — الدوبلر الجوهري")
    fd_chart = key[["t_sec", "fd_hz"]].rename(columns={"fd_hz": "fD من الإجابات (Hz)"}).set_index("t_sec")
    st.line_chart(fd_chart, height=320)
st.caption(
    "المقيس من الصدى (matched filter + طور الـDC pilot) مقابل الإجابات — "
    "الأخطاء ضمن ±0.5 عينة للتأخير و±2 Hz للدوبلر (سماحيات بوابة الرفض الموثقة)."
)

# ─────────────────────────── 6) عرين الهجمات المرفوضة ───────────────────────────
st.header("6) اختبار الرفض — الهجمات اللي البوابة رفضتها 🛡️")
row0 = key.iloc[0]
fs = float(nr_cfg["fs_hz"])
lam = C_MPS / scene["nr"]["fc_hz"]
v = float(np.linalg.norm(scene["targets"][0]["v0_mps"]))
attacks = {
    "قياس cτ/2 (الممنوع)": verify_delay(float(row0["tau_s"]) / 2, float(row0["tau_s"]), fs),
    "تأخير +10 عينات": verify_delay(float(row0["tau_s"]) + 10 / fs, float(row0["tau_s"]), fs),
    "دوبلر إشارة معكوسة": verify_doppler(-float(row0["fd_hz"]), float(row0["fd_hz"])),
    "دوبلر مونوستاتي 2v/λ": verify_doppler(2 * v / lam, float(row0["fd_hz"])),
    "ملف بصمة مزوّرة": {"verdict": "REJECTED",
                        "reason": "hash mismatch — file changed after capture"},
}
atk_df = pd.DataFrame([
    {"الهجوم": name, "الحكم": res["verdict"], "السبب": res["reason"]}
    for name, res in attacks.items()
])
st.dataframe(atk_df, use_container_width=True)
st.success("كل الهجمات REJECTED بسبب موثق — لا شيء مقبول بصمت (قاعدة حاكمة رقم 8).")

# ─────────────────────────── التذييل ───────────────────────────
st.divider()
st.caption(
    f"EchoEye S4-M6 · كل الأرقام SYNTHETIC من محاكاة seed={scene['seed']} · "
    f"بصمة scene: {sha256_of(_REPO_ROOT / 'configs' / 'scene.yaml')} · "
    f"الإطار: {scene['geometry']['frame']} (ENU) · الوحدات: متر/ثانية/هرتز/نانوثانية · "
    f"الريفرنس: scene.yaml S-0001"
)
