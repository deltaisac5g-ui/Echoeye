"""S5 — the realism pipeline: S4's iq.h5 → per-level iq_{level}.h5 + metrics.

Stage order per the plan (S5 section, cumulative ladder):

    parent (S4, L0) ──L1──► thermal (F−1)·kTB + ADC/SQNR
                    ──L2──► IQ imbalance → CFO → SFO
                    ──L3──► clutter + suppression (IF before/after)

Each level starts from the PREVIOUS level's array — impairments compose the
way a real receiver chain does (thermal floor → analog front-end errors →
environment). The clean parent record is never mutated; each level's file
is written the moment that level's state exists (one pass, no snapshots).

Measurement discipline: every metric is estimated from the record itself
(pilot bins, mirror pilots, DC subcarrier, matched-filter profiles) with
the sanctioned truth (echo_gt / the parent's stored τ) as the reference —
the applied parameters are never used as inputs of their own estimator.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if __name__ == "__main__":
    # Direct execution: bootstrap the src layout BEFORE the package imports
    # below (same intent as synthesis.py / rejection.py).
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import h5py
import numpy as np
import yaml

from echoeye.config import load_scene
from echoeye.realism.awgn import (
    add_thermal_noise,
    measure_noise_power,
    thermal_floor_dbm,
)
from echoeye.realism.clutter import (
    clutter_power_for_target,
    generate_clutter,
    suppress_clutter,
    synth_clutter_rows,
)
from echoeye.realism.config import load_realism
from echoeye.realism.hardware import (
    apply_cfo,
    apply_iq_imbalance,
    apply_sfo,
    estimate_cfo_hz,
    estimate_sfo_ppm,
    expected_irr_db,
)
from echoeye.realism.metrics import (
    estimate_snr_db,
    fidelity_db,
    interference_factor_db,
    matched_filter_profiles,
    measure_image_rejection,
    mirror_pairs,
    quantize_adc,
    sqnr_measured_db,
    sqnr_theory_db,
    subcarrier_masks,
    target_contrast_db,
)
from echoeye.realism.writer import (
    DEFAULT_NR_CONFIG_PATH,
    DEFAULT_OUTPUT_DIR,
    REPO_ROOT,
    write_iq_level,
    write_metrics_json,
)

def _load_parent_iq(iq_path: Path, n_rows: int | None = None) -> dict:
    """Load the S4 record (optionally only its first ``n_rows``): datasets +
    provenance attrs, no mutation."""
    sl = slice(n_rows)
    with h5py.File(iq_path, "r") as h5:
        return {
            "echo": h5["echo"][sl].astype(np.complex128),
            "t_sec": h5["t_sec"][sl],
            "target_ids": h5["target_ids"][sl],
            "tau_s": h5["tau_s"][sl],
            "fd_hz": h5["fd_hz"][sl],
            "alpha_mag": h5["alpha_mag"][sl],
            "alpha_phase_rad": h5["alpha_phase_rad"][sl],
            "parent_capture_id": str(h5.attrs["capture_id"]),
            "mode": str(h5.attrs["mode"]),
        }


def _subset(n: int, size: int) -> np.ndarray:
    """Evenly spread, deterministic row indices (≤ size) across the record."""
    return np.unique(np.linspace(0, n - 1, min(size, n)).astype(int))


def run_s5_pipeline(
    mode: str | None = None,
    levels: tuple[str, ...] | None = None,
    n_rows: int | None = None,
    output_dir: str | Path | None = None,
    iq_path: str | Path | None = None,
) -> dict:
    """Run the full S5 ladder and write ``iq_{L1,L2,L3}.h5`` + metrics JSON.

    Returns the summary dict that also lands in ``s5_metrics.json``.
    """
    scene = load_scene()
    realism = load_realism(scenario_id=scene["scenario_id"])
    mode = mode or "const_v"

    nr_config = yaml.safe_load(DEFAULT_NR_CONFIG_PATH.read_text(encoding="utf-8"))
    fs_hz = float(nr_config["fs_hz"])
    scs_khz = float(nr_config["scs_khz"])
    beacon_symbol = int(nr_config["srs"]["symbol_index"])

    pilots_pos = np.load(REPO_ROOT / "data" / "processed" / "srs_pilot_positions.npy")
    grid = np.load(REPO_ROOT / "data" / "processed" / "srs_grid.npy")
    beacon_grid = grid[beacon_symbol].astype(np.complex128)
    beacon_time = np.fft.ifft(np.fft.ifftshift(beacon_grid)) * np.sqrt(beacon_grid.size)
    pilots, empty_inband = subcarrier_masks(pilots_pos, beacon_grid.size, beacon_symbol)
    pairs = mirror_pairs(pilots, beacon_grid.size)

    parent_path = Path(iq_path) if iq_path is not None else (
        Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    ) / ("iq.h5" if mode == "const_v" else f"iq_{mode}.h5")
    parent = _load_parent_iq(parent_path, n_rows)
    if parent["mode"] != mode:
        raise ValueError(f"parent iq.h5 mode {parent['mode']!r} != requested mode {mode!r}")

    echo = parent["echo"]
    t_sec = parent["t_sec"]
    tau_s = parent["tau_s"]
    fd_hz = parent["fd_hz"]
    dt = float(t_sec[1] - t_sec[0]) if t_sec.size > 1 else 0.0
    n_fft = echo.shape[1]

    subset = _subset(echo.shape[0], int(realism["metrics"]["subset_rows"]))

    # CPI window for slow-time metrics (config if_rows_cpi): short enough that
    # the moving target stays inside ONE range bin (no migration smear), long
    # enough that the slow-time notch resolves clutter from target Doppler.
    # The window START is where |fd| peaks over sliding windows — keeps the
    # target clear of the MTI notch (the classic blind-speed caveat).
    if_rows = min(int(realism["metrics"]["if_rows_cpi"]), echo.shape[0])
    score = np.convolve(np.abs(fd_hz), np.ones(if_rows) / if_rows, mode="valid")
    w0 = int(np.argmax(score))

    # --- reference powers (probed from the CLEAN parent, honest baselines) ---
    p_noise_bin = measure_noise_power(echo[subset], empty_inband)      # per-BIN noise probe
    p_noise_sample = p_noise_bin / n_fft                               # per-sample variance
    p_record = float(np.mean(np.abs(echo[subset]) ** 2))               # total record power
    p_target = max(p_record - p_noise_sample, 1e-30)                   # signal-only power
    snr_parent_db = estimate_snr_db(echo[subset], pilots, empty_inband)

    thermal = realism["thermal"]
    iq_cfg = realism["iq_imbalance"]
    cfo_cfg = realism["cfo"]
    sfo_cfg = realism["sfo"]
    cl_cfg = realism["clutter"]
    sup_cfg = realism["suppression"]
    requested = tuple(levels) if levels else tuple(realism["levels"])
    seed = int(scene["seed"])

    summary: dict = {
        "stage": "S5-realism",
        "tool_version": "echoeye-s5-realism-1.0",
        "scenario_id": scene["scenario_id"],
        "mode": mode,
        "seed": seed,
        "parent_capture_id": parent["parent_capture_id"],
        "thermal_floor_dbm": thermal_floor_dbm(
            thermal["bandwidth_hz"], thermal["noise_figure_db"],
            thermal["reference_temperature_k"]),
        "parent_snr_db": snr_parent_db,
        "levels": {},
        "files": {},
    }

    meta = {
        "t_sec": t_sec,
        "target_ids": parent["target_ids"][: echo.shape[0]],
        "tau_s": tau_s,
        "fd_hz": fd_hz,
        "alpha_mag": parent["alpha_mag"][: echo.shape[0]],
        "alpha_phase_rad": parent["alpha_phase_rad"][: echo.shape[0]],
        "cfo_applied_hz": np.full(echo.shape[0], float(cfo_cfg["delta_f_hz"])),
        "sfo_drift_samples": float(sfo_cfg["eps_ppm"]) * 1e-6 * t_sec * fs_hz,
    }

    # =====================================================================
    # Level 1 — thermal noise (NF) + ADC quantization
    # =====================================================================
    iq = add_thermal_noise(echo, p_noise_bin, thermal["noise_figure_db"], seed=seed)
    pre_adc = iq                                        # ADC's own input reference

    sqnr: dict = {}
    if realism["adc"]["enabled"]:
        bits = int(realism["adc"]["bits"])
        dither_rng = (np.random.default_rng(seed + 1) if realism["adc"]["dither"] else None)
        iq, _full_scale = quantize_adc(iq, bits, float(realism["adc"]["backoff_db"]), dither_rng)
        sqnr = {
            "bits": bits,
            "theory_db": sqnr_theory_db(bits),
            "measured_db": sqnr_measured_db(pre_adc[subset], iq[subset]),
        }

    meas_l1 = {
        "snr_db": estimate_snr_db(iq[subset], pilots, empty_inband),
        "snr_parent_db": snr_parent_db,
        "nf_applied_db": float(thermal["noise_figure_db"]),
        "noise_power_bin": measure_noise_power(iq[subset], empty_inband),
        "thermal_floor_dbm": summary["thermal_floor_dbm"],
        "fidelity_db": fidelity_db(echo[subset], iq[subset]),
        **sqnr,
    }
    summary["levels"]["L1"] = {
        "measurements": meas_l1,
        "applied": {
            "thermal_noise_figure_db": float(thermal["noise_figure_db"]),
            "thermal_bandwidth_hz": float(thermal["bandwidth_hz"]),
            "noise_excess_factor": 10.0 ** (float(thermal["noise_figure_db"]) / 10.0) - 1.0,
            "adc": {k: v for k, v in sqnr.items()} or None,
            "expected_snr_drop_db": float(thermal["noise_figure_db"]),
        },
    }
    if "L1" in requested:
        summary["files"]["L1"] = write_iq_level(
            "L1", iq, meta, scene, realism, nr_config, meas_l1,
            summary["levels"]["L1"]["applied"],
            parent["parent_capture_id"], parent_path, mode, output_dir)

    # =====================================================================
    # Level 2 — IQ imbalance → CFO → SFO (front-end impairments)
    # =====================================================================
    iq = apply_iq_imbalance(iq, iq_cfg["alpha"], iq_cfg["beta"])
    iq = apply_cfo(iq, t_sec, cfo_cfg["delta_f_hz"], fs_hz, cfo_cfg["phase0_rad"])
    iq = apply_sfo(iq, t_sec, float(sfo_cfg["eps_ppm"]) * 1e-6, fs_hz)

    # measurement order matters: ε̂ comes from the DELAY-domain drift (robust
    # to every other impairment), then the IRR fit corrects its delay model
    # with it — otherwise the SFO phase ramp masquerades as image leakage.
    sfo_meas = estimate_sfo_ppm(iq, t_sec, beacon_time, tau_s, fs_hz)
    tau_eff = tau_s[subset] + sfo_meas * 1e-6 * t_sec[subset]   # τ + drift (s)
    irr_meas = measure_image_rejection(iq[subset], beacon_grid, tau_eff, pairs, scs_khz)
    meas_l2 = {
        "irr_db": irr_meas["irr_db"],
        "irr_expected_db": expected_irr_db(iq_cfg["alpha"], iq_cfg["beta"]),
        "alpha_est": irr_meas["alpha_est"],
        "beta_est": irr_meas["beta_est"],
        "cfo_measured_hz": estimate_cfo_hz(
            iq[w0:w0 + if_rows], t_sec[w0:w0 + if_rows], fd_hz[w0:w0 + if_rows]),
        "cfo_config_hz": float(cfo_cfg["delta_f_hz"]),
        "sfo_measured_ppm": sfo_meas,
        "sfo_config_ppm": float(sfo_cfg["eps_ppm"]),
        "fidelity_db": fidelity_db(echo[subset], iq[subset]),
    }
    summary["levels"]["L2"] = {
        "measurements": meas_l2,
        "applied": {
            "iq_alpha": float(iq_cfg["alpha"]),
            "iq_beta": float(iq_cfg["beta"]),
            "cfo_delta_f_hz": float(cfo_cfg["delta_f_hz"]),
            "cfo_phase0_rad": float(cfo_cfg["phase0_rad"]),
            "sfo_eps_ppm": float(sfo_cfg["eps_ppm"]),
        },
    }
    if "L2" in requested:
        summary["files"]["L2"] = write_iq_level(
            "L2", iq, meta, scene, realism, nr_config, meas_l2,
            summary["levels"]["L2"]["applied"],
            parent["parent_capture_id"], parent_path, mode, output_dir)

    # =====================================================================
    # Level 3 — clutter (static + moving) and suppression (IF before/after)
    # =====================================================================
    discrete, continuum = generate_clutter(cl_cfg, seed, fs_hz)
    p_clutter = clutter_power_for_target(p_target, cl_cfg["scr_db"])
    frac_diffuse = float(cl_cfg["diffuse_fraction"])
    p_diffuse = p_clutter * frac_diffuse
    p_patches = p_clutter * (1.0 - frac_diffuse)
    iq = iq \
        + synth_clutter_rows(discrete, beacon_grid, t_sec, scs_khz, p_patches, fs_hz=fs_hz) \
        + synth_clutter_rows(continuum, beacon_grid, t_sec, scs_khz, p_diffuse, fs_hz=fs_hz)

    # interference factor: matched-filter power at the target bin,
    # before vs after the slow-time notch (plan law IF_dB = 10log10(Pb/Pa))
    # on the CPI window chosen above.
    prof_before = matched_filter_profiles(iq[w0:w0 + if_rows], beacon_time)
    sup = suppress_clutter(iq[w0:w0 + if_rows], sup_cfg["notch_hz"], dt)
    prof_after = matched_filter_profiles(sup, beacon_time)

    tau_ref = float(np.median(tau_s[w0:w0 + if_rows]))
    before = target_contrast_db(prof_before, tau_ref, n_fft, fs_hz)
    after = target_contrast_db(prof_after, tau_ref, n_fft, fs_hz)
    visibility_threshold = float(realism["metrics"]["visibility_threshold_db"])

    meas_l3 = {
        "n_discrete": len(discrete),
        "n_static": int(cl_cfg["n_static"]),
        "n_moving": int(cl_cfg["n_moving"]),
        "n_continuum": len(continuum),
        "p_clutter": p_clutter,
        "p_patches": p_patches,
        "p_continuum": p_diffuse,
        "scr_config_db": float(cl_cfg["scr_db"]),
        "scr_bin_before_db": before["scr_db"],
        "scr_bin_after_db": after["scr_db"],
        "if_db": interference_factor_db(before["p_bin"], after["p_bin"]),
        "if_sideband_db": interference_factor_db(before["p_side"], after["p_side"]),
        "visibility_threshold_db": visibility_threshold,
        "target_visible_before": bool(before["scr_db"] >= visibility_threshold),
        "target_visible_after": bool(after["scr_db"] >= visibility_threshold),
        "fidelity_db": fidelity_db(echo[subset], iq[subset]),
    }
    summary["levels"]["L3"] = {
        "measurements": meas_l3,
        "applied": {
            "clutter_scr_db": float(cl_cfg["scr_db"]),
            "delay_range_us": [float(cl_cfg["delay_min_us"]), float(cl_cfg["delay_max_us"])],
            "amplitude_shape": str(cl_cfg["amplitude_shape"]),
            "continuum_fraction": frac_diffuse,
            "continuum_doppler_width_hz": float(cl_cfg["doppler_width_hz"]),
            "notch_hz": float(sup_cfg["notch_hz"]),
            "cpi_window_rows": [int(w0), int(w0 + if_rows)],
            "patch_total_power_normalized": True,
        },
    }
    if "L3" in requested:
        summary["files"]["L3"] = write_iq_level(
            "L3", iq, meta, scene, realism, nr_config, meas_l3,
            summary["levels"]["L3"]["applied"],
            parent["parent_capture_id"], parent_path, mode, output_dir)

    summary["files"] = {k: {"path": str(v["path"]), "capture_id": v["capture_id"],
                            "sha256": v["sha256"], "size_mb": v["size_mb"]}
                        for k, v in summary["files"].items()}
    summary["metrics_json"] = str(write_metrics_json(summary, output_dir))
    return summary


if __name__ == "__main__":  # standalone: python src/echoeye/realism/pipeline.py
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Arabic output on cp1252 consoles

    s = run_s5_pipeline()
    print("=" * 60)
    print("EchoEye | S5 realism ladder -> data/processed/")
    print("=" * 60)
    print("parent_snr_db :", round(s["parent_snr_db"], 2))
    for lvl, blk in s["levels"].items():
        meas = {k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in blk["measurements"].items()}
        print(f"[{lvl}]", json.dumps(meas, default=str))
    for lvl, f in s["files"].items():
        print(f"iq_{lvl}.h5  : {f['size_mb']} MB  capture {f['capture_id']}  "
              f"sha256 {f['sha256'][:16]}")
    print("metrics json :", s["metrics_json"])
