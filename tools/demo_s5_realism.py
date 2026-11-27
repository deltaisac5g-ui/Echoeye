# -*- coding: utf-8 -*-
"""EchoEye | S5 demo — Impairments, Clutter & Realism: a 6-station tour.

Run:  python tools/demo_s5_realism.py

Stations:
  1. Inputs          — the S4 contract file (iq.h5) + provenance check
  2. Level 1         — thermal noise from the Noise Figure + the SQNR law
  3. Level 2         — IQ imbalance (the image frequency) + CFO + SFO
  4. Level 3         — clutter hides the weak target; the MTI notch restores it
  5. Outputs         — the per-level contract files (SEC-1 provenance)
  6. Acceptance      — the pass/fail table against the plan's gates
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic output on cp1252 consoles

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import h5py
import numpy as np

from echoeye.config import load_scene
from echoeye.realism.awgn import thermal_floor_dbm
from echoeye.realism.config import load_realism
from echoeye.realism.hardware import expected_irr_db
from echoeye.realism.metrics import (
    mirror_pairs,
    sqnr_theory_db,
    subcarrier_masks,
)
from echoeye.realism.pipeline import run_s5_pipeline
from echoeye.realism.writer import DEFAULT_OUTPUT_DIR, sha256_file

RULE = "=" * 74


def station(title: str) -> None:
    print(f"\n{RULE}\n{title}\n{RULE}")


def main() -> int:
    scene = load_scene()
    realism = load_realism(scenario_id=scene["scenario_id"])
    parent = DEFAULT_OUTPUT_DIR / "iq.h5"

    station("1) INPUTS — the S4 contract file + provenance")
    print(f"parent file      : {parent.name}")
    print(f"scenario / seed  : {scene['scenario_id']} / {scene['seed']}")
    print(f"levels ladder    : {' -> '.join(realism['levels'])}")
    with h5py.File(parent, "r") as h5:
        print(f"parent capture   : {h5.attrs['capture_id']} (stage {h5.attrs['stage']})")
        print(f"parent records   : {h5.attrs['n_time']} x {h5.attrs['n_fft']} @ {h5.attrs['fs_hz']/1e6:.2f} MHz")
    print("parent sha256    :", sha256_file(parent)[:16], "...")

    station("2) LEVEL 1 — thermal noise (Noise Figure) + ADC SQNR")
    nf = float(realism["thermal"]["noise_figure_db"])
    bw = float(realism["thermal"]["bandwidth_hz"])
    floor = thermal_floor_dbm(bw, nf, realism["thermal"]["reference_temperature_k"])
    bits = int(realism["adc"]["bits"])
    print(f"noise figure     : {nf:g} dB over {bw/1e6:g} MHz")
    print(f"thermal floor    : {floor:.2f} dBm   (= -174 + 10·log10(B) + NF)")
    print(f"SQNR law         : 6.02·b + 1.76 = {sqnr_theory_db(bits):.2f} dB @ b={bits}")

    station("3) LEVEL 2 — IQ imbalance (image frequency) + CFO + SFO")
    alpha = float(realism["iq_imbalance"]["alpha"])
    beta = float(realism["iq_imbalance"]["beta"])
    print(f"IQ model         : r = {alpha:g}·s + {beta:g}·s*   (β=0 → no image)")
    print(f"expected IRR     : {expected_irr_db(alpha, beta):.2f} dB")
    print(f"CFO / SFO config : {realism['cfo']['delta_f_hz']:g} Hz / {realism['sfo']['eps_ppm']:g} ppm")

    station("4) LEVEL 3 — clutter hides the weak target; MTI restores it")
    cl = realism["clutter"]
    print(f"clutter budget   : SCR {cl['scr_db']:g} dB over "
          f"[{cl['delay_min_us']:g}, {cl['delay_max_us']:g}] µs "
          f"(continuum {cl['diffuse_fraction']*100:g}% + discrete)")
    print(f"MTI notch        : ±{realism['suppression']['notch_hz']:g} Hz "
          f"(clutter spread ≤ {cl['doppler_width_hz']:g} Hz → suppressed)")

    station("RUN — the ladder on the live record")
    tmp = Path(tempfile.mkdtemp(prefix="s5_demo_"))
    s = run_s5_pipeline(output_dir=tmp, iq_path=parent)
    m = {lvl: blk["measurements"] for lvl, blk in s["levels"].items()}
    print(f"parent pilot SNR : {s['parent_snr_db']:.2f} dB")
    print(f"L1 pilot SNR     : {m['L1']['snr_db']:.2f} dB  (drop = NF)")
    print(f"L1 SQNR measured : {m['L1']['measured_db']:.2f} dB")
    print(f"L2 IRR measured  : {m['L2']['irr_db']:.2f} dB  (expected {m['L2']['irr_expected_db']:.2f})")
    print(f"L2 CFO measured  : {m['L2']['cfo_measured_hz']:+.2f} Hz  (config {m['L2']['cfo_config_hz']:+g})")
    print(f"L2 SFO measured  : {m['L2']['sfo_measured_ppm']:.4f} ppm (config {m['L2']['sfo_config_ppm']:g})")
    print(f"L3 SCR @ target  : {m['L3']['scr_bin_before_db']:+.2f} dB → {m['L3']['scr_bin_after_db']:+.2f} dB after MTI")
    print(f"L3 IF @ target   : {m['L3']['if_db']:+.2f} dB (sideband {m['L3']['if_sideband_db']:+.2f} dB)")

    station("5) OUTPUTS — per-level contract files (SEC-1 provenance)")
    for lvl, f in s["files"].items():
        print(f"iq_{lvl}.h5 : {f['size_mb']:>7.2f} MB  capture {f['capture_id']}  "
              f"sha256 {f['sha256'][:12]}")
    with h5py.File(Path(s["files"]["L2"]["path"]), "r") as h5:
        print("health_flags     :", json.loads(h5.attrs["health_flags"]))
        print("provenance chain : parent_capture", h5.attrs["parent_capture_id"],
              "| sha256(parent_iq)", h5.attrs["sha256_parent_iq"][:12])
    print("metrics report   :", Path(s["metrics_json"]).name)

    station("6) ACCEPTANCE — the plan's gates")
    checks = [
        ("SNR drops by exactly NF", abs(m["L1"]["snr_db"] - (s["parent_snr_db"] - nf)) < 0.5),
        ("SQNR 6.02b+1.76 sane", 40 < m["L1"]["measured_db"] < sqnr_theory_db(bits) + 5),
        ("image frequency measured (IRR)", abs(m["L2"]["irr_db"] - m["L2"]["irr_expected_db"]) < 1.5),
        ("CFO measured", abs(m["L2"]["cfo_measured_hz"] - m["L2"]["cfo_config_hz"]) < 2.0),
        ("SFO measured", abs(m["L2"]["sfo_measured_ppm"] - m["L2"]["sfo_config_ppm"]) < 0.01),
        ("weak target hidden by clutter", not m["L3"]["target_visible_before"]),
        ("MTI restores the target", m["L3"]["target_visible_after"]),
        ("IF_dB > 0 (suppression)", m["L3"]["if_db"] > 0),
    ]
    ok = True
    for name, passed in checks:
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    print("\nVERDICT:", "ALL GATES GREEN — S5 ready for S6/S7/S8" if ok else "RED — fix before handover")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
