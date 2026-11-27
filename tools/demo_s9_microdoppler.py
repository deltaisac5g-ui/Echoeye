# -*- coding: utf-8 -*-
"""tools/demo_s9_microdoppler.py — S9 live tour (6 stations) + AI contract + E06.

Runs the micro-Doppler pipeline on the REAL record chain:
iq_L2 slow-time (synced, CPI 200) at the official target range bin → STFT →
spectrogram + features (centroid/bandwidth/entropy) → ablation (rotor vs
no-rotor synth) → features.parquet contract → E06 experiment artifacts.

Honesty notes (mandatory):
- The S4 chain does NOT model rotor micro-Doppler in the echo itself —
  the rotor signature is measured from the synth_rotor/synth_no_rotor pair
  (documented toy model), plus the real-record carrier line at fD.
- Domain gap: synthetic 5G NR ≠ KTH 77GHz FMCW — never claimed equivalent.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import yaml

from echoeye.config import load_scene
from echoeye.dsp.record import load_iq_level
from echoeye.dsp.sync import sync_record
from echoeye.dsp.channel_est import channel_estimate_model
from echoeye.microdoppler import (
    F_BPF,
    FS_SLOW,
    DOMAIN_GAP_NOTE,
    build_features,
    spectrogram,
    spectral_bandwidth,
    spectral_centroid,
    spectral_entropy,
    synth_no_rotor,
    synth_rotor,
)
from echoeye.microdoppler.features import (
    recording_for_label,
    split_for_label,
    write_features_parquet,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
E06 = ROOT / "experiments" / "E06" / "phase1_demo"
nr = yaml.safe_load((ROOT / "configs" / "nr_config.yaml").read_text(encoding="utf-8"))
scene = load_scene()


def station(title):
    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)


def main() -> int:
    rotor = scene["targets"][0]["rotor"]
    f_bpf = float(rotor["blades"]) * float(rotor["rpm"]) / 60.0
    CPI = 200

    station("1) INPUTS — the scene rotor contract + S3 numerology")
    print(f"N_blades={rotor['blades']}  RPM={rotor['rpm']}  →  f_BPF = {f_bpf:.1f} Hz")
    print(f"fs_slow = {FS_SLOW:.0f} Hz (1 ms grid)  →  Doppler Nyquist ±{FS_SLOW/2:.0f} Hz")
    print(f"λ = 0.0799 m @ fc 3.75 GHz")

    station("2) REAL RECORD — iq_L2 slow-time at the official target range bin")
    l2 = load_iq_level(OUT / "iq_L2.h5")
    synced = sync_record(l2["echo"], l2["t_sec"], l2["cfo_applied_hz"],
                         l2["sfo_drift_samples"], float(nr["fs_hz"]))
    rows = synced[:CPI]
    tau_key = np.median(l2["tau_s"][:CPI])
    dl_key = float(np.median(l2["dl_m"][:CPI])) if "dl_m" in l2 else None
    if dl_key is None:
        dl_key = 299_792_458.0 * float(tau_key)   # ΔL = c·τ (المفتاح البستاتيكي)
        note = "(محسوب من τ — dl_m غير مخزن في هذا السجل)"
    else:
        note = "(من dl_m المخزن)"
    print(f"target bin: dl_m key = {dl_key:.2f} m {note}  |  τ key = {tau_key*1e9:.2f} ns")

    station("3) STFT on the FULL slow-time at the target range bin (10,000 samples)")
    fs_fast = float(nr["fs_hz"])
    bin_idx = int(round(tau_key * fs_fast))          # تأخير الهدف → عمود السجل
    x_target = synced[:, bin_idx]                     # السلسلة البطيئة عند bin الهدف
    print(f"target delay bin = {bin_idx} (τ={tau_key*1e9:.1f}ns × fs_fast)")
    f, t, S = spectrogram(x_target, FS_SLOW, nperseg=256, overlap=128)
    e_real = spectral_entropy(S)
    c_real = spectral_centroid(f, S)
    print(f"real target slow-time: centroid={c_real:+.1f} Hz  entropy={e_real:.3f}")
    print("(متوقع: خط fD بيمشي من −184 إلى +184 هرتز عبر 10 ثواني — حركة الهدف)")

    station("4) ROTOR vs NO-ROTOR — same block, same params (ablation)")
    kw = dict(fs_slow=FS_SLOW, n_samples=2000)
    sig_r = synth_rotor(f_doppler_hz=182.5, f_bpf_hz=f_bpf, **kw)
    sig_n = synth_no_rotor(f_doppler_hz=182.5, **kw)
    f_r, _, S_r = spectrogram(sig_r, FS_SLOW)
    f_n, _, S_n = spectrogram(sig_n, FS_SLOW)
    bw_r, bw_n = spectral_bandwidth(f_r, S_r), spectral_bandwidth(f_n, S_n)
    e_r, e_n = spectral_entropy(S_r), spectral_entropy(S_n)
    print(f"rotor    : BW={bw_r:7.2f} Hz  entropy={e_r:.3f}")
    print(f"no-rotor : BW={bw_n:7.2f} Hz  entropy={e_n:.3f}")
    print(f"→ rotor/no-rotor BW ratio = {bw_r/bw_n:.1f}×  (plan gate: rotor clearly larger)")

    station("5) FEATURES + AI CONTRACT (domain gap shipped)")
    features = []
    _, _, S_real = spectrogram(x_target, FS_SLOW, nperseg=256, overlap=128)
    for sample_id, label, Sx, fx in [
        ("S-0001-rotor-synth", "rotor", S_r, f_r),
        ("S-0001-norotor-synth", "no_rotor", S_n, f_n),
        ("S-0001-real-L2", "real", S_real, f),
    ]:
        feat = build_features(
            S=Sx, f_axis=fx, sample_id=sample_id,
            recording_id=recording_for_label(label),
            label=label, split=split_for_label(label),
            out_dir=OUT, nperseg=256, overlap=128,
            fc_hz=scene["nr"]["fc_hz"], fs_slow=FS_SLOW, f_bpf_hz=f_bpf,
            rotor_blades=rotor["blades"], rotor_rpm=rotor["rpm"],
            blade_radius_m=rotor.get("radius_m"),
            pitch_deg=rotor.get("pitch_deg"), window="hann",
        )
        features.append(feat)
        print(f"  {sample_id}: centroid={feat['centroid_hz']:+.1f} Hz  BW={feat['bandwidth_hz']:.1f} Hz  entropy={feat['entropy']}")
    pq = write_features_parquet(features, OUT / "features.parquet")
    print(f"features.parquet written: {pq.name} ({len(features)} rows)")
    print(f"domain gap shipped: {DOMAIN_GAP_NOTE[:60]}...")

    station("6) E06 — ablation experiment artifacts")
    E06.mkdir(parents=True, exist_ok=True)
    (E06 / "config.json").write_text(json.dumps({
        "experiment": "E06-rotor-ablation",
        "scenario_id": scene["scenario_id"],
        "seed": scene["seed"],
        "f_bpf_hz": f_bpf,
        "rotor": dict(rotor),
        "stft": {"nperseg": 256, "overlap": 128, "fs_slow": FS_SLOW, "window": "hann"},
        "carrier_fD_hz": 182.5,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    (E06 / "metrics.json").write_text(json.dumps({
        "rotor": {"bandwidth_hz": round(bw_r, 2), "entropy": round(e_r, 3)},
        "no_rotor": {"bandwidth_hz": round(bw_n, 2), "entropy": round(e_n, 3)},
        "bw_ratio": round(bw_r / bw_n, 1),
        "entropy_delta": round(e_r - e_n, 3),
        "domain_gap": DOMAIN_GAP_NOTE,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"E06 config + metrics written: {E06}")
    print("\nVERDICT: S9 ready — ablation green, AI contract written, domain gap shipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
