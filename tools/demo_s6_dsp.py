# -*- coding: utf-8 -*-
"""EchoEye | S6 demo — DSP: Synchronization & Channel Estimation: a 6-station tour.

Run:  python tools/demo_s6_dsp.py

Stations:
  1. Inputs          — the S5 contract records (iq_L1/L2.h5) + numerology
  2. Sync keys       — the per-row impairment datasets vs the plan equations
  3. Sync run        — SFO⁻¹ → CFO⁻¹ · residuals (S5's estimators) · timing
  4. Doppler law     — plan p.29 MEASURED: DC-pilot slope f_D+Δf → f_D
  5. Channel est     — Ĥ at the 1632 SRS pilots · LS vs parametric NMSE · τ̂
  6. Acceptance      — the pass/fail table vs the plan gates (NMSE<0.01 on L0)
  + writes the S6→S7 quality report: data/processed/s6_metrics.json
"""

from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic output on cp1252 consoles

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import yaml

from echoeye.dsp.channel_est import (
    channel_estimate_model,
    delay_from_phase_slope,
    demod_rows,
    doppler_from_phase,
    estimate_channel_pilots,
    nmse_aligned_db,
    nmse_db,
    oracle_channel,
    pilot_frequencies,
)
from echoeye.dsp.record import load_iq_level
from echoeye.dsp.report import write_s6_metrics
from echoeye.dsp.sync import sync_record, timing_delay_samples
from echoeye.realism.config import load_realism
from echoeye.realism.hardware import estimate_cfo_hz, estimate_sfo_ppm
from echoeye.realism.metrics import estimate_snr_db, subcarrier_masks
from echoeye.realism.writer import (
    DEFAULT_NR_CONFIG_PATH,
    DEFAULT_OUTPUT_DIR,
    sha256_file,
)

RULE = "=" * 74
ROWS = 1200                    # demo slice (contract files carry 10 000 rows)
CPI = 200                      # the documented slow-time window (0.2 s)


def station(title: str) -> None:
    print(f"\n{RULE}\n{title}\n{RULE}")


def main() -> int:
    nr = yaml.safe_load(DEFAULT_NR_CONFIG_PATH.read_text(encoding="utf-8"))
    fs = float(nr["fs_hz"])
    scs = float(nr["scs_khz"])
    scene_sid = load_scene_scenario()

    l0 = load_iq_level(DEFAULT_OUTPUT_DIR / "iq.h5", n_rows=ROWS)
    l1 = load_iq_level(DEFAULT_OUTPUT_DIR / "iq_L1.h5", n_rows=ROWS)
    l2 = load_iq_level(DEFAULT_OUTPUT_DIR / "iq_L2.h5", n_rows=ROWS)

    grid = np.load(DEFAULT_OUTPUT_DIR / "srs_grid.npy")
    beacon = grid[int(nr["srs"]["symbol_index"])].astype(np.complex128)
    beacon_time = np.fft.ifft(np.fft.ifftshift(beacon)) * np.sqrt(beacon.size)
    pilots = np.unique(np.load(DEFAULT_OUTPUT_DIR / "srs_pilot_positions.npy")[:, 1].astype(int))
    f_p = pilot_frequencies(pilots, beacon.size, scs)
    dc_bin = int(pilots[np.argmin(np.abs(f_p))])

    station("1) INPUTS — the S5 contract records + numerology")
    print(f"scenario         : {l2['scenario_id']}  mode {l2['mode']}  seed {l2['seed']}")
    print(f"records          : {ROWS} rows x {l2['n_fft']} bins @ {fs/1e6:.2f} MHz "
          f"(beacon symbol {l2['beacon_symbol']})")
    print(f"impairment level : L2 = {l2['impairments_level']}  (L0 parent + L1 thermal)")
    print(f"L2 capture       : {l2['capture_id']}  sha256 {sha256_file(l2['path'])[:12]}")
    print(f"pilots           : {pilots.size} (comb-2, DC bin {dc_bin} occupied)")

    station("2) SYNC KEYS — the stored per-row datasets vs the plan equations")
    df_cfg = float(l2["cfo_applied_hz"][0])
    eps = float(load_realism(scenario_id=scene_sid)["sfo"]["eps_ppm"]) * 1e-6
    keys_ok = bool(np.all(l2["cfo_applied_hz"] == df_cfg)
                   and np.allclose(l2["sfo_drift_samples"], eps * l2["t_sec"] * fs, atol=1e-9))
    print(f"cfo_applied_hz   : {df_cfg:+g} Hz per row "
          f"(constant, plan p.28)")
    print(f"sfo_drift_samples: δ_m = ε·t_m·fs → {l2['sfo_drift_samples'][-1]:.4f} samples @ t_end "
          f"(recomputed match: {'YES' if keys_ok else 'NO'})")
    print("φ0 (0.3 rad)     : NOT a stored dataset — unknowable on the wire; "
          "NMSE judges phase-aligned")

    station("3) SYNC RUN — SFO⁻¹ → CFO⁻¹ (reverse of the S5 apply order) + timing")
    synced = sync_record(l2["echo"], l2["t_sec"], l2["cfo_applied_hz"],
                         l2["sfo_drift_samples"], fs)
    w = slice(0, CPI)
    cfo_res = estimate_cfo_hz(synced[w], l2["t_sec"][w], l2["fd_hz"][w])
    cfo_pre = estimate_cfo_hz(l2["echo"][w], l2["t_sec"][w], l2["fd_hz"][w])
    sfo_res = estimate_sfo_ppm(synced, l2["t_sec"], beacon_time, l2["tau_s"], fs)
    sfo_pre = estimate_sfo_ppm(l2["echo"], l2["t_sec"], beacon_time, l2["tau_s"], fs)
    print(f"residual CFO     : {cfo_pre:+.2f} Hz → {cfo_res:+.2f} Hz  (gate |res| < 5 Hz)")
    print(f"residual SFO     : {sfo_pre:+.5f} ppm → {sfo_res:+.6f} ppm (gate |res| < 0.005 ppm)")
    timing = timing_delay_samples(l0["echo"], beacon_time)
    key_samples = np.mod(l0["tau_s"] * fs, l0["n_fft"])
    timing_err = np.abs(np.mod(timing - key_samples + l0["n_fft"] / 2.0, l0["n_fft"]) - l0["n_fft"] / 2.0)
    print(f"timing n̂₀ (plan): median |err| = {float(np.median(timing_err))*1e3:.2f} milli-samples "
          f"(argmax matched filter, coarse acquisition)")

    station("4) DOPPLER LAW — plan p.29 measured (CFO before ANY Doppler)")
    fd_key = float(np.median(l2["fd_hz"][w]))
    h_pre = demod_rows(l2["echo"][w])[:, dc_bin] / beacon[dc_bin]
    h_post = demod_rows(synced[w])[:, dc_bin] / beacon[dc_bin]
    fd_pre = doppler_from_phase(h_pre, l2["t_sec"][w])
    fd_post = doppler_from_phase(h_post, l2["t_sec"][w])
    print(f"key f_D (CPI)    : {fd_key:+.2f} Hz (median of the stored oracle)")
    print(f"slope BEFORE sync: {fd_pre:+.2f} Hz  (= f_D + Δf → the documented bias)")
    print(f"slope AFTER  sync: {fd_post:+.2f} Hz  (= f_D → the law satisfied)")

    station("5) CHANNEL EST — Ĥ at the SRS pilots · LS vs parametric · τ̂")
    def nmse_of(rec: dict, rows: np.ndarray, model: bool = False):
        if model:
            h_est, _a, _t = channel_estimate_model(rows, beacon, pilots, beacon.size, scs)
        else:
            h_est = estimate_channel_pilots(rows, beacon, pilots)
        h_or = oracle_channel(rec["tau_s"], rec["alpha_mag"], rec["alpha_phase_rad"],
                              pilots, beacon.size, scs)
        return nmse_aligned_db(h_est, h_or), nmse_db(h_est, h_or)

    n0_al, n0_raw = nmse_of(l0, l0["echo"])
    n1_al, n1_raw = nmse_of(l1, l1["echo"])
    n2s_al, n2s_raw = nmse_of(l2, synced)
    n2_raw_al, _ = nmse_of(l2, l2["echo"])          # WITHOUT sync — the failure mode
    m0_al, m0_raw = nmse_of(l0, l0["echo"], model=True)
    m1_al, _m1 = nmse_of(l1, l1["echo"], model=True)
    m2s_al, _m2 = nmse_of(l2, synced, model=True)
    tau_hat = delay_from_phase_slope(
        estimate_channel_pilots(l0["echo"], beacon, pilots), f_p)
    tau_err = float(np.median(np.abs(tau_hat - l0["tau_s"])))
    pos = np.load(DEFAULT_OUTPUT_DIR / "srs_pilot_positions.npy")
    _p, empty_inband = subcarrier_masks(pos, beacon.size, int(nr["srs"]["symbol_index"]))
    snr_pilot = estimate_snr_db(l0["echo"], pilots, empty_inband)
    print("record | NMSE snapshot-LS | NMSE parametric   (vs the answer-key oracle Ĥ)")
    print(f"L0 clean    | {n0_al:>14.2f} dB | {m0_al:>12.2f} dB   (LS floor = 1/SNR_pilot)")
    print(f"L1 thermal  | {n1_al:>14.2f} dB | {m1_al:>12.2f} dB")
    print(f"L2 synced   | {n2s_al:>14.2f} dB | {m2s_al:>12.2f} dB   (φ0 residual absorbed)")
    print(f"L2 NO sync  | {n2_raw_al:>14.2f} dB | (rotating phase — the documented FAIL)")
    print(f"physics     : SNR_pilot = {snr_pilot:.2f} dB → LS floor −{snr_pilot:.2f} dB "
          f"(measured {n0_al:.2f} ✓)")
    print(f"plan gate   : NMSE < 0.01 (= −20 dB) — LS CANNOT pass, parametric DOES")
    print(f"τ̂ vs key    : median |err| = {tau_err*1e9:.3f} ns  (bin = 1/BW ≈ 10.2 ns)")

    station("6) ACCEPTANCE — the plan gates (PLAN_COMPLETE p.5/p.13)")
    checks = [
        ("sync keys match plan equations", keys_ok),
        ("residual CFO < 5 Hz", abs(cfo_res) < 5.0),
        ("residual SFO < 0.005 ppm", abs(sfo_res) < 0.005),
        ("timing sub-sample (median err < 0.1 sample)", float(np.median(timing_err)) < 0.1),
        ("Doppler pre-sync biased by Δf (law measured)", abs(fd_pre - (fd_key + df_cfg)) < 5.0),
        ("Doppler post-sync = key (law satisfied)", abs(fd_post - fd_key) < 5.0),
        ("PLAN DoD: NMSE < 0.01 on L0 (parametric)", m0_al < 10.0 * np.log10(0.01)),
        ("NMSE < 0.01 on L1 (parametric)", m1_al < 10.0 * np.log10(0.01)),
        ("NMSE < 0.01 on L2-synced (parametric)", m2s_al < 10.0 * np.log10(0.01)),
        ("snapshot-LS floor = 1/SNR_pilot (physics, ±1.5 dB)", abs(n0_al + snr_pilot) < 1.5),
        ("correction improves vs un-corrected (plan)", n2_raw_al > -5.0 and n2s_al <= -10.0),
        ("τ̂ median error < 5 ns", tau_err < 5e-9),
    ]
    ok = True
    for name, passed in checks:
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    print("\nVERDICT:", "ALL GATES GREEN — S6 ready for S7 (RD maps)"
          if ok else "RED — fix before handover")

    report = write_s6_metrics({
        "stage": "S6-dsp",
        "scenario_id": l2["scenario_id"],
        "mode": str(l2["mode"]),
        "seed": int(l2["seed"]),
        "rows_demo": ROWS,
        "sync": {"residual_cfo_hz": cfo_res, "residual_cfo_pre_hz": cfo_pre,
                 "residual_sfo_ppm": sfo_res, "residual_sfo_pre_ppm": sfo_pre},
        "doppler_law": {"key_hz": fd_key, "pre_sync_hz": fd_pre, "post_sync_hz": fd_post,
                        "cfo_hz": df_cfg},
        "timing": {"median_err_samples": float(np.median(timing_err))},
        "nmse": {
            "L0": {"ls_aligned_db": n0_al, "model_aligned_db": m0_al, "snr_pilot_db": snr_pilot},
            "L1": {"ls_aligned_db": n1_al, "model_aligned_db": m1_al},
            "L2_synced": {"ls_aligned_db": n2s_al, "model_aligned_db": m2s_al},
            "L2_no_sync": {"ls_aligned_db": n2_raw_al},
        },
        "delay": {"tau_median_err_ns": tau_err * 1e9},
        "signal_health": {
            "snr_pilot_db": snr_pilot,
            "source": "S6-pilot-bins",
            "note": "SEC-3 feed: low SNR = DEGRADED quality, never an attack",
        },
        "gates": {name: bool(passed) for name, passed in checks},
        "plan_gate_linear": 0.01,
        "verdict": "ALL GATES GREEN" if ok else "RED",
    })
    print(f"\nquality report  : {report.name} (the S6→S7 handover artifact)")
    return 0 if ok else 1


def load_scene_scenario() -> str:
    from echoeye.config import load_scene
    return load_scene()["scenario_id"]


if __name__ == "__main__":
    raise SystemExit(main())
