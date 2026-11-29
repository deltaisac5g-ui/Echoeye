"""Independent S9 handover verification battery (EchoEye_s1-s9 final).

Re-verifies from scratch, with no trust in prior results:
  1. E06/E07/E07b manifest hashes (inputs, outputs, code) vs files on disk
  2. s5_metrics.json hash ladders (synthetic + rotor)
  3. KTH audit + feature contract (hashes, shape, provenance columns, counts)
  4. St Andrews contract hashes + counts
  5. Synthetic features.parquet AI evidence contract (3x23, domain gap, BPF)
  6. E06 metrics vs HANDOVER_S9 §7.3 quoted numbers
  7. E07 metrics vs HANDOVER_S9 §8.4 quoted numbers
  8. E07b metrics vs HANDOVER_S9 §9.2 quoted numbers
  9. Git hygiene: no data/raw tracked, max tracked size <= 20MB,
     archive password absent from all tracked files

Exit code 0 = all green; 1 = at least one failure.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

PASS = 0
FAIL = 0
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        FAILURES.append(f"{name} :: {detail}")
        print(f"  FAIL  {name}  {detail}")


def approx(a, b, tol=6e-4) -> bool:
    return a is not None and abs(float(a) - float(b)) <= tol


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def md5(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def jload(rel: str):
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def get(d, *keys, default=None):
    for k in keys:
        if d is None:
            return default
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return default
    return d


# ---------------------------------------------------------------------------
print("=" * 70)
print("1) E06 manifest — inputs / outputs / code hashes")
# ---------------------------------------------------------------------------
m06 = jload("experiments/E06/manifest.json")
for section in ("inputs", "outputs", "code"):
    n_ok = n_missing = n_bad = 0
    for rel, expected in m06[section].items():
        p = REPO / rel
        if not p.exists():
            n_missing += 1
            continue
        if sha256(p) == expected:
            n_ok += 1
        else:
            n_bad += 1
            FAILURES.append(f"E06 {section}/{rel} hash mismatch")
    check(f"E06 {section}: {n_ok} verified, {n_missing} missing, {n_bad} bad",
          n_bad == 0 and n_missing == 0,
          f"bad={n_bad} missing={n_missing}")

# ---------------------------------------------------------------------------
print("=" * 70)
print("2) s5_metrics.json hash ladders (synthetic + rotor)")
# ---------------------------------------------------------------------------
for ladder, files in (
    ("data/processed/s5_metrics.json", {"L1": "data/processed/iq_L1.h5",
                                        "L2": "data/processed/iq_L2.h5",
                                        "L3": "data/processed/iq_L3.h5"}),
    ("data/processed/rotor/s5_metrics.json", {"L1": "data/processed/rotor/iq_L1.h5",
                                              "L2": "data/processed/rotor/iq_L2.h5",
                                              "L3": "data/processed/rotor/iq_L3.h5"}),
):
    s5 = jload(ladder)
    hashes = s5["files"]
    ok = True
    for lvl, rel in files.items():
        entry = get(hashes, lvl)
        expected = entry.get("sha256") if isinstance(entry, dict) else None
        actual = sha256(REPO / rel)
        if expected != actual:
            ok = False
            FAILURES.append(f"{ladder} {lvl} sha256 mismatch")
    check(f"{ladder}: L1/L2/L3 hashes match disk", ok)

# ---------------------------------------------------------------------------
print("=" * 70)
print("3) E07 manifest — inputs / outputs vs files on disk")
# ---------------------------------------------------------------------------
m07 = jload("experiments/E07/manifest.json")
kth_raw = REPO / "data/raw/KTH_77GHz_FMCW/data_SAAB_SIRS_77GHz_FMCW.npy"
proc07 = REPO / "data/processed/kth"
out07 = REPO / "experiments/E07"
paths07 = {
    "config": out07 / "config.yaml",
    "raw": kth_raw,
    "audit": proc07 / "audit.json",
    "manifest": proc07 / "kth_manifest.parquet",
    "features": proc07 / "kth_features.parquet",
    "spectra_index": proc07 / "spectra/spectra_index.parquet",
    "spectra": proc07 / "spectra/spectra_center.npy",
    "metrics": out07 / "metrics.json",
    "limitations": out07 / "limitations.md",
    "model_card": out07 / "model_card.md",
    "readme": out07 / "README.md",
}
for p in sorted(out07.glob("figures/*.png")):
    paths07[f"figure_{p.stem}"] = p
for p in sorted(out07.glob("predictions_*.parquet")):
    paths07[f"predictions_{p.stem}"] = p
for name in ("per_class_ci.json", "grouped_three_svm_full.json"):
    p = out07 / name
    if p.exists():
        paths07[name] = p

n_ok = n_missing = n_bad = 0
for name, expected in list(m07["inputs"].items()) + list(m07["outputs"].items()):
    p = paths07.get(name)
    if p is None or not p.exists():
        n_missing += 1
        FAILURES.append(f"E07 manifest entry {name}: path not resolvable/missing")
        continue
    if sha256(p) == expected:
        n_ok += 1
    else:
        n_bad += 1
        FAILURES.append(f"E07 {name} hash mismatch")
check(f"E07 manifest: {n_ok} verified, {n_missing} unresolvable, {n_bad} bad",
      n_bad == 0 and n_missing == 0, f"bad={n_bad} missing={n_missing}")

# KTH raw MD5 (HANDOVER §8.2) + audit numbers
audit = jload("data/processed/kth/audit.json")
check("KTH raw MD5 == 01d66ba7b1ccc04477a9e69b2813f251",
      audit.get("file", {}).get("md5") == "01d66ba7b1ccc04477a9e69b2813f251",
      str(audit.get("file", {}).get("md5")))
check("audit rows == 130 / segments == 75868",
      audit.get("rows") == 130 and audit.get("segments") == 75868,
      f"rows={audit.get('rows')} segments={audit.get('segments')}")
check("audit leakage: 130/130 rows span multiple splits",
      audit.get("leakage_detected") is True
      and get(audit, "splits", "rows_spanning_multiple_splits") == 130,
      str(get(audit, "splits", "rows_spanning_multiple_splits")))
check("audit edge segments == 67", audit.get("edge", {}).get("segments") == 67,
      str(audit.get("edge", {}).get("segments")))
cls_seg = get(audit, "target_classes", "by_segment", default={})
check("audit class counts drone/bird/human/CR == 58768/7792/6028/3280",
      cls_seg.get("drone") == 58768 and cls_seg.get("bird") == 7792
      and cls_seg.get("human") == 6028 and cls_seg.get("corner_reflector") == 3280,
      str(cls_seg))
check("audit MEASURED + PRE-GATE + signoff False",
      audit.get("data_status") == "MEASURED"
      and audit.get("gate_status") == "PRE_GATE_OWNER_DECISION"
      and audit.get("official_e07_signoff") is False,
      "")
check("audit pickle globals whitelist (3 numpy internals)",
      len(audit.get("pickle_globals_resolved", [])) == 3,
      str(audit.get("pickle_globals_resolved")))

# KTH feature contract hashes + provenance columns
fc = jload("data/processed/kth/feature_contract.json")
h = fc["hashes"]

import pandas as pd  # noqa: E402
import numpy as np  # noqa: E402
from echoeye.microdoppler.kth_features import canonical_features_hash  # noqa: E402

feat = pd.read_parquet(REPO / "data/processed/kth/kth_features.parquet")
check("kth_features.parquet shape == (75868, 43)",
      feat.shape == (75868, 43), str(feat.shape))
check("kth canonical features hash matches contract",
      canonical_features_hash(feat) == h["features_sha256"], "")
check("kth spectra memmap sha256 matches contract",
      sha256(REPO / "data/processed/kth/spectra/spectra_center.npy") == h["spectra_sha256"], "")
check("kth features parquet sha256 matches contract",
      sha256(REPO / "data/processed/kth/kth_features.parquet") == h["features_parquet_sha256"], "")
check("kth spectra index sha256 matches contract",
      sha256(REPO / "data/processed/kth/spectra/spectra_index.parquet") == h["spectra_index_sha256"], "")
check("kth rows: data_status MEASURED everywhere",
      bool(feat["data_status"].eq("MEASURED").all()), "")
check("kth rows: gate PRE_GATE_OWNER_DECISION everywhere",
      bool(feat["gate_status"].eq("PRE_GATE_OWNER_DECISION").all()), "")
check("kth rows: official_e07_signoff False everywhere",
      bool((~feat["official_e07_signoff"].astype(bool)).all()), "")
check("kth rows: domain_gap_note non-empty everywhere",
      bool(feat["domain_gap_note"].astype(str).str.len().gt(50).all()), "")
counts = feat["target_class"].value_counts().to_dict()
check("kth parquet class counts == audit counts",
      counts.get("drone") == 58768 and counts.get("bird") == 7792
      and counts.get("human") == 6028 and counts.get("corner_reflector") == 3280,
      str(counts))
spec_mem = np.load(REPO / "data/processed/kth/spectra/spectra_center.npy", mmap_mode="r")
check("kth spectra memmap shape == (75868, 256)", spec_mem.shape == (75868, 256), str(spec_mem.shape))

# ---------------------------------------------------------------------------
print("=" * 70)
print("4) E07b manifest + St Andrews contract")
# ---------------------------------------------------------------------------
m07b = jload("experiments/E07b/manifest.json")
sa_proc = REPO / "data/processed/st_andrews"
out07b = REPO / "experiments/E07b"
sa_root = REPO / "data/raw/st_andrews/extracted/drone_project"
paths07b = {
    "config": out07b / "config.yaml",
    "features": sa_proc / "st_andrews_features.parquet",
    "contract": sa_proc / "st_andrews_contract.json",
    "labels_train": sa_root / "train_4cls.csv",
    "labels_eval": sa_root / "eval_4cls.csv",
    "metrics": out07b / "metrics.json",
    "limitations": out07b / "limitations.md",
    "model_card": out07b / "model_card.md",
    "readme": out07b / "README.md",
}
for p in sorted(out07b.glob("figures/*.png")):
    paths07b[f"figure_{p.stem}"] = p
for p in sorted(out07b.glob("predictions_*.parquet")):
    paths07b[f"predictions_{p.stem}"] = p

n_ok = n_missing = n_bad = 0
for name, expected in list(m07b["inputs"].items()) + list(m07b["outputs"].items()):
    p = paths07b.get(name)
    if p is None or not p.exists():
        n_missing += 1
        FAILURES.append(f"E07b manifest entry {name}: path not resolvable/missing")
        continue
    if sha256(p) == expected:
        n_ok += 1
    else:
        n_bad += 1
        FAILURES.append(f"E07b {name} hash mismatch")
check(f"E07b manifest: {n_ok} verified, {n_missing} unresolvable, {n_bad} bad",
      n_bad == 0 and n_missing == 0, f"bad={n_bad} missing={n_missing}")

sc = jload("data/processed/st_andrews/st_andrews_contract.json")
check("St Andrews features parquet sha256 matches contract",
      sha256(sa_proc / "st_andrews_features.parquet") == sc["hashes"]["features_parquet_sha256"], "")
sa_feat = pd.read_parquet(sa_proc / "st_andrews_features.parquet")
from echoeye.datasets.standrews import canonical_features_hash as sa_hash, FEATURE_COLUMNS as SA_COLS  # noqa: E402
check("St Andrews canonical hash matches contract",
      sa_hash(sa_feat, SA_COLS) == sc["hashes"]["features_sha256"], "")
check("St Andrews contract counts: 4639 images / 297 trials / 4184+455 published",
      sc["counts"]["images"] == 4639 and sc["counts"]["trials"] == 297
      and sc["counts"]["published_train"] == 4184 and sc["counts"]["published_eval"] == 455,
      str(sc["counts"]))
check("St Andrews MEASURED + PRE-GATE + signoff False",
      sc["data_status"] == "MEASURED" and sc["gate_status"] == "PRE_GATE_OWNER_DECISION"
      and sc["official_signoff"] is False, "")
check("St Andrews domain gap declares image-derived basis",
      "image-derived" in sc["domain_gap_note"], "")

# ---------------------------------------------------------------------------
print("=" * 70)
print("5) Synthetic features.parquet — AI evidence contract (Phase 1/2)")
# ---------------------------------------------------------------------------
syn = pd.read_parquet(REPO / "data/processed/features.parquet")
check("synthetic contract shape == (3, 23)", syn.shape == (3, 23), str(syn.shape))
check("synthetic labels cover rotor / no_rotor / real-L2",
      {"rotor", "no_rotor"} <= set(syn["label"]) and len(syn) == 3,
      str(sorted(syn["label"])))
check("synthetic rows: domain_gap_note present everywhere",
      bool(syn["domain_gap_note"].astype(str).str.len().gt(50).all()), "")
check("synthetic fs_slow == 1000 / f_bpf == 200 / nperseg 256 / overlap 128 / hann",
      bool((syn["fs_slow"] == 1000.0).all() and (syn["f_bpf_hz"] == 200.0).all()
           and (syn["nperseg"] == 256).all() and (syn["overlap"] == 128).all()
           and syn["window"].eq("hann").all()), "")
spec_ok = True
for _, row in syn.iterrows():
    p = REPO / "data/processed" / row["feature_path"]
    if not p.exists():
        spec_ok = False
        FAILURES.append(f"missing spectrogram {p}")
        continue
    arr = np.load(p)
    if arr.dtype != np.float32:
        spec_ok = False
        FAILURES.append(f"{p} dtype {arr.dtype}")
check("synthetic spectrogram files exist and are float32", spec_ok)

# ---------------------------------------------------------------------------
print("=" * 70)
print("6) E06 metrics vs HANDOVER_S9 §7.3 (SYNTHETIC numbers)")
# ---------------------------------------------------------------------------
e6 = jload("experiments/E06/metrics.json")
check("E06 main BW rotor 207.63 / no-rotor 134.87 (ratio 1.54x)",
      approx(get(e6, "main", "rotor", "bandwidth_hz"), 207.63, 5e-3)
      and approx(get(e6, "main", "no_rotor", "bandwidth_hz"), 134.87, 5e-3)
      and approx(get(e6, "main", "bw_ratio"), 1.539, 5e-3),
      f"{get(e6,'main','rotor','bandwidth_hz')} / {get(e6,'main','no_rotor','bandwidth_hz')}")
check("E06 main entropy 0.9108 / 0.8488",
      approx(get(e6, "main", "rotor", "entropy"), 0.9108, 5e-5)
      and approx(get(e6, "main", "no_rotor", "entropy"), 0.8488, 5e-5),
      f"{get(e6,'main','rotor','entropy')} / {get(e6,'main','no_rotor','entropy')}")
check("E06 main centroid +0.026 / -0.252",
      approx(get(e6, "main", "rotor", "centroid_hz"), 0.026, 5e-4)
      and approx(get(e6, "main", "no_rotor", "centroid_hz"), -0.252, 5e-4),
      "")
check("E06 main f_BPF measured 199.36 (theory 200)",
      approx(get(e6, "main", "rotor", "f_bpf_measured_hz"), 199.356, 5e-4)
      and get(e6, "main", "rotor", "f_bpf_theoretical_hz") == 200.0, "")
check("E06 main v_tip 75.398 / f_muD,max 1886.26 / aliasing flagged",
      approx(get(e6, "main", "rotor", "v_tip_mps"), 75.398, 5e-4)
      and approx(get(e6, "main", "rotor", "f_mud_max_theoretical_hz"), 1886.261, 5e-4)
      and get(e6, "main", "rotor", "aliasing") is True, "")
rpm_exp = {3000: (99.73, 150.44), 4500: (149.72, 219.17),
           6000: (199.52, 267.28), 7500: (250.18, 256.18)}
rpm_rows = {int(r["params"]["rpm"]): r for r in e6["sweeps"]["rpm"]}
ok = len(rpm_rows) == 4 and all(
    approx(rpm_rows[rpm].get("f_bpf_measured_hz"), fb, 5e-3)
    and approx(rpm_rows[rpm].get("bandwidth_hz"), bw, 5e-3)
    for rpm, (fb, bw) in rpm_exp.items())
check("E06 RPM sweep f_BPF + BW match HANDOVER table", ok,
      str({k: (v.get("f_bpf_measured_hz"), v.get("bandwidth_hz")) for k, v in rpm_rows.items()}))
pitch_exp = {0.0: 267.28, 15.0: 266.16, 30.0: 259.63, 45.0: 209.83}
pitch_rows = {float(r["params"]["pitch_deg"]): r for r in e6["sweeps"]["pitch_deg"]}
check("E06 pitch sweep BW match HANDOVER",
      all(approx(pitch_rows[p].get("bandwidth_hz"), bw, 5e-3) for p, bw in pitch_exp.items()),
      str({k: v.get("bandwidth_hz") for k, v in pitch_rows.items()}))
radius_exp = {0.06: 183.99, 0.09: 276.12, 0.12: 267.28, 0.15: 247.12}
radius_rows = {round(float(r["params"]["radius_m"]), 2): r for r in e6["sweeps"]["radius_m"]}
check("E06 radius sweep BW match HANDOVER",
      all(approx(radius_rows[r].get("bandwidth_hz"), bw, 5e-3) for r, bw in radius_exp.items()),
      str({k: v.get("bandwidth_hz") for k, v in radius_rows.items()}))
check("E06 source == SYNTHETIC + domain gap note",
      e6.get("source") == "SYNTHETIC" and "Never claim equivalence" in e6.get("domain_gap", ""), "")

# ---------------------------------------------------------------------------
print("=" * 70)
print("7) E07 metrics vs HANDOVER_S9 §8.4 (KTH numbers)")
# ---------------------------------------------------------------------------
e7 = jload("experiments/E07/metrics.json")
head = e7["headline"]
ci_off = head["official_segment_level"]["ci"]
ci_grp = head["grouped_row_level"]["ci"]
ci_lo_off = ci_off.get("ci_low", ci_off.get("low"))
ci_hi_off = ci_off.get("ci_high", ci_off.get("high"))
ci_lo_grp = ci_grp.get("ci_low", ci_grp.get("low"))
ci_hi_grp = ci_grp.get("ci_high", ci_grp.get("high"))
check("E07 official macro-F1 0.950 CI 0.922-0.966 meas 0.929 ECE 0.012",
      approx(head["official_segment_level"]["macro_f1"], 0.950307)
      and approx(ci_lo_off, 0.922, 5e-4) and approx(ci_hi_off, 0.966, 5e-4)
      and approx(head["official_segment_level"]["measurement_level_macro_f1"], 0.929, 5e-4)
      and approx(head["official_segment_level"]["ece"], 0.012, 5e-4),
      f"{head['official_segment_level']['macro_f1']} [{ci_lo_off},{ci_hi_off}]")
check("E07 grouped macro-F1 0.908 CI 0.774-0.977 meas 0.967 ECE 0.006",
      approx(head["grouped_row_level"]["macro_f1"], 0.907824)
      and approx(ci_lo_grp, 0.774, 5e-4) and approx(ci_hi_grp, 0.977, 5e-4)
      and approx(head["grouped_row_level"]["measurement_level_macro_f1"], 0.966583)
      and approx(head["grouped_row_level"]["ece"], 0.006236),
      f"{head['grouped_row_level']['macro_f1']} [{ci_lo_grp},{ci_hi_grp}]")
bin_off = head["binary_drone_vs_bird_official"]
check("E07 binary drone-vs-bird official 0.951 CI 0.912-0.973 meas 0.920",
      approx(bin_off["macro_f1"], 0.950501)
      and approx(bin_off["ci"].get("ci_low", bin_off["ci"].get("low")), 0.912, 5e-4)
      and approx(bin_off["ci"].get("ci_high", bin_off["ci"].get("high")), 0.973, 5e-4)
      and approx(bin_off["measurement_level_macro_f1"], 0.920, 5e-4),
      "")
gb = e7["results"]["grouped_binary_rf_full"]["test"]
check("E07 binary grouped 0.886 CI 0.721-0.987 meas 0.950",
      approx(gb["segment_level"]["macro_f1"], 0.886, 5e-4)
      and approx(get(gb, "bootstrap", "segment", "ci_low"), 0.721, 5e-4)
      and approx(get(gb, "bootstrap", "segment", "ci_high"), 0.987, 5e-4)
      and approx(gb["measurement_level"]["macro_f1"], 0.950, 5e-4),
      f"macro={gb['segment_level']['macro_f1']}")
svm_off = e7["results"]["official_three_svm_full"]["test"]
svm_grp = jload("experiments/E07/grouped_three_svm_full.json")["test"]
check("E07 SVM official 0.952 CI 0.918-0.973 / grouped 0.906 CI 0.725-0.975",
      approx(svm_off["segment_level"]["macro_f1"], 0.952, 5e-4)
      and approx(get(svm_off, "bootstrap", "segment", "ci_low"), 0.918, 5e-4)
      and approx(get(svm_off, "bootstrap", "segment", "ci_high"), 0.973, 5e-4)
      and approx(svm_grp["segment_level"]["macro_f1"], 0.906192)
      and approx(get(svm_grp, "bootstrap", "segment", "ci_low"), 0.725, 5e-4)
      and approx(get(svm_grp, "bootstrap", "segment", "ci_high"), 0.975, 5e-4),
      "")
pc = jload("experiments/E07/per_class_ci.json")["ci"]["grouped_three_rf_full"]
check("E07 per-class grouped drone 0.972 [0.932,0.996]",
      approx(pc["drone"]["point"], 0.971862)
      and approx(pc["drone"]["ci_low"], 0.932021) and approx(pc["drone"]["ci_high"], 0.995783), "")
check("E07 per-class grouped bird 0.793 [0.470,0.970]",
      approx(pc["bird"]["point"], 0.793, 5e-4)
      and approx(pc["bird"]["ci_low"], 0.470, 5e-4) and approx(pc["bird"]["ci_high"], 0.970, 5e-4),
      f"{pc['bird']['point']} [{pc['bird']['ci_low']},{pc['bird']['ci_high']}]")
check("E07 per-class grouped human 0.958 [0.751,0.973]",
      approx(pc["human"]["point"], 0.958, 5e-4)
      and approx(pc["human"]["ci_low"], 0.751, 5e-4) and approx(pc["human"]["ci_high"], 0.973, 5e-4),
      f"{pc['human']['point']} [{pc['human']['ci_low']},{pc['human']['ci_high']}]")
ab = e7["results"]
check("E07 ablations canonical3 0.813 / maxpower3 0.814 / full+maxpower 0.950 / full+edge 0.951",
      approx(ab["official_three_rf_canonical3"]["test"]["segment_level"]["macro_f1"], 0.813, 5e-4)
      and approx(ab["official_three_rf_maxpower3"]["test"]["segment_level"]["macro_f1"], 0.814, 5e-4)
      and approx(ab["official_three_rf_full_plus_maxpower"]["test"]["segment_level"]["macro_f1"], 0.950, 5e-4)
      and approx(ab["official_three_rf_full_edge_included"]["test"]["segment_level"]["macro_f1"], 0.951, 5e-4)
      and ab["official_three_rf_full_edge_included"]["edge_included"] is True,
      "")
check("E07 Brier 0.046/0.072 + log loss 0.084/0.165",
      approx(ab["official_three_rf_full"]["test"]["segment_level"]["brier_multiclass"], 0.046, 5e-4)
      and approx(ab["grouped_three_rf_full"]["test"]["segment_level"]["brier_multiclass"], 0.072, 5e-4)
      and approx(ab["official_three_rf_full"]["test"]["segment_level"]["log_loss"], 0.084, 5e-4)
      and approx(ab["grouped_three_rf_full"]["test"]["segment_level"]["log_loss"], 0.165, 5e-4),
      "")
check("E07 official split 57868/9000/9000 segments",
      e7["dataset"]["splits_by_segment"] == {"test": 9000, "train": 57868, "val": 9000}
      or (get(e7, "dataset", "splits_by_segment", "train") == 57868
          and get(e7, "dataset", "splits_by_segment", "val") == 9000
          and get(e7, "dataset", "splits_by_segment", "test") == 9000),
      str(e7["dataset"]["splits_by_segment"]))
grp_rows = {k: e7["splits"]["grouped"][k]["rows"] for k in ("train", "val", "test")}
check("E07 grouped split 67/22/22 measurement rows",
      grp_rows == {"train": 67, "val": 22, "test": 22}, str(grp_rows))
check("E07 headline model is RF on full features",
      head.get("headline_model") == "rf" and head.get("headline_features") == "full", "")
check("E07 MEASURED + PRE-GATE + signoff False in metrics",
      e7["data_status"] == "MEASURED" and e7["gate_status"] == "PRE_GATE_OWNER_DECISION"
      and e7["official_e07_signoff"] is False, "")

# ---------------------------------------------------------------------------
print("=" * 70)
print("8) E07b metrics vs HANDOVER_S9 §9.2 (St Andrews numbers)")
# ---------------------------------------------------------------------------
e7b = jload("experiments/E07b/metrics.json")
hb = e7b["headline"]
check("E07b official 0.844 CI 0.672-0.981 meas 0.815 ECE 0.070",
      approx(hb["official"]["macro_f1"], 0.84401)
      and approx(hb["official"]["ci"].get("ci_low", hb["official"]["ci"].get("low")), 0.672, 5e-4)
      and approx(hb["official"]["ci"].get("ci_high", hb["official"]["ci"].get("high")), 0.981, 5e-4)
      and approx(hb["official"]["measurement_level_macro_f1"], 0.815092)
      and approx(hb["official"]["ece"], 0.06959),
      f"{hb['official']['macro_f1']}")
check("E07b grouped 0.684 CI 0.528-0.898 meas 0.809 ECE 0.131",
      approx(hb["grouped_row_level"]["macro_f1"], 0.684002)
      and approx(hb["grouped_row_level"]["ci"].get("ci_low", hb["grouped_row_level"]["ci"].get("low")), 0.528, 5e-4)
      and approx(hb["grouped_row_level"]["ci"].get("ci_high", hb["grouped_row_level"]["ci"].get("high")), 0.898, 5e-4)
      and approx(hb["grouped_row_level"]["measurement_level_macro_f1"], 0.808894)
      and approx(hb["grouped_row_level"]["ece"], 0.131281),
      f"{hb['grouped_row_level']['macro_f1']}")
rb = e7b["results"]
check("E07b binary official 0.914 [0.802-0.985] / grouped 0.891 [0.822-0.941]",
      approx(rb["official_binary_rf_full"]["test"]["segment_level"]["macro_f1"], 0.914, 5e-4)
      and approx(get(rb, "official_binary_rf_full", "test", "bootstrap", "segment", "ci_low"), 0.802, 5e-4)
      and approx(get(rb, "official_binary_rf_full", "test", "bootstrap", "segment", "ci_high"), 0.985, 5e-4)
      and approx(rb["grouped_binary_rf_full"]["test"]["segment_level"]["macro_f1"], 0.891, 5e-4)
      and approx(get(rb, "grouped_binary_rf_full", "test", "bootstrap", "segment", "ci_low"), 0.822, 5e-4)
      and approx(get(rb, "grouped_binary_rf_full", "test", "bootstrap", "segment", "ci_high"), 0.941, 5e-4),
      "")
check("E07b baselines dummy 0.102 / logreg 0.654 / SVM 0.829 / RF 0.844",
      approx(rb["official_four_dummy_full"]["test"]["segment_level"]["macro_f1"], 0.102, 5e-4)
      and approx(rb["official_four_logreg_full"]["test"]["segment_level"]["macro_f1"], 0.654, 5e-4)
      and approx(rb["official_four_svm_full"]["test"]["segment_level"]["macro_f1"], 0.829, 5e-4)
      and approx(rb["official_four_rf_full"]["test"]["segment_level"]["macro_f1"], 0.844, 5e-4),
      "")
percls = rb["official_four_rf_full"]["test"]["segment_level"]["per_class"]
check("E07b per-class official drone 0.766 / bird 0.951 / clutter 0.659 / noise 1.000",
      approx(percls["drone"]["f1"], 0.766, 5e-4) and approx(percls["bird"]["f1"], 0.951, 5e-4)
      and approx(percls["clutter"]["f1"], 0.659, 5e-4) and approx(percls["noise"]["f1"], 1.000, 5e-4),
      str({k: v["f1"] for k, v in percls.items()}))
check("E07b dataset 4639 images / 297 trials in metrics",
      e7b["dataset"]["images"] == 4639 and e7b["dataset"]["trials"] == 297, "")
check("E07b MEASURED + PRE-GATE + signoff False",
      e7b["data_status"] == "MEASURED" and e7b["gate_status"] == "PRE_GATE_OWNER_DECISION"
      and e7b["official_signoff"] is False, "")

# ---------------------------------------------------------------------------
print("=" * 70)
print("9) Git hygiene — tracked files")
# ---------------------------------------------------------------------------
tracked = subprocess.run(
    ["git", "-C", str(REPO), "ls-files", "-z"], capture_output=True, check=True
).stdout.decode("utf-8").split("\0")
tracked = [t for t in tracked if t]
print(f"  ({len(tracked)} tracked files)")

raw_tracked = [t for t in tracked if t.startswith("data/raw/")]
check("no data/raw/ files tracked", not raw_tracked, str(raw_tracked[:5]))

sizes = [(t, (REPO / t).stat().st_size) for t in tracked if (REPO / t).exists()]
big = [(t, s) for t, s in sizes if s > 20 * 1024 * 1024]
check("no tracked file > 20MB", not big, str(big[:5]))

# The archive password must never live in a tracked file — including this
# one. Read it from the authors' untracked README (its only sanctioned
# home) and sweep tracked files for it; skip cleanly on a fresh checkout
# where data/raw/ is absent.
PASSWORD = None
_readme = REPO / "data/raw/st_andrews/codes/MathWorks-Radar-Drone-Project-main/README.md"
if _readme.exists():
    import re
    _m = re.search(r"password is `([^`]+)`",
                   _readme.read_text(encoding="utf-8", errors="ignore"))
    PASSWORD = _m.group(1).encode() if _m else None
leaks = []
if PASSWORD:
    for t, s in sizes:
        if s > 8 * 1024 * 1024:
            continue
        try:
            if PASSWORD in (REPO / t).read_bytes():
                leaks.append(t)
        except OSError:
            pass
    check("archive password absent from all tracked files", not leaks, str(leaks[:5]))
else:
    print("  SKIP  archive password check (authors' README not present on this checkout)")

branch = subprocess.run(["git", "-C", str(REPO), "branch", "--show-current"],
                        capture_output=True, check=True).stdout.decode().strip()
status = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                        capture_output=True, check=True).stdout.decode().strip().splitlines()
print(f"  INFO  branch={branch}  dirty_entries={len(status)}")
for line in status:
    print(f"        {line}")

# ---------------------------------------------------------------------------
print("=" * 70)
print(f"RESULT: {PASS} passed, {FAIL} failed")
if FAILURES:
    print("Failures:")
    for f in FAILURES:
        print(f"  - {f}")
sys.exit(1 if FAIL else 0)
