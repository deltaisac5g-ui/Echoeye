# -*- coding: utf-8 -*-
"""E06 Phase 2 — physical rotor micro-Doppler experiment.

Pipeline:
    scene (rotor.enabled=true) → iq_rotor.h5 → S5 L1/L2/L3
    → STFT at the target range bin → features
    → rotor vs no-rotor + RPM / pitch / radius sweeps
    → metrics.json + figures + manifest.json + limitations.md

All outputs are SYNTHETIC. The physical tip Doppler (~1.9 kHz) exceeds the
1 kHz slow-time Nyquist (±500 Hz); the model reports the physical bound and
the experiment reports what the chain actually observes.

Run:
    python tools/run_e06_rotor.py --config experiments/E06/config.yaml
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from echoeye.channel.geometry import C_MPS
from echoeye.channel.synthesis import write_iq_h5
from echoeye.config import load_scene
from echoeye.dsp.record import load_iq_level
from echoeye.dsp.sync import sync_record
from echoeye.microdoppler.features import (
    DOMAIN_GAP_NOTE,
    build_features,
    write_features_parquet,
)
from echoeye.microdoppler.rotor import (
    blade_pass_frequency_hz,
    max_micro_doppler_hz,
    tip_velocity_mps,
)
from echoeye.microdoppler.stft import (
    FS_SLOW,
    spectrogram,
    spectral_bandwidth,
    spectral_centroid,
    spectral_entropy,
)
from echoeye.realism.pipeline import run_s5_pipeline

DEFAULT_CONFIG = ROOT / "experiments" / "E06" / "config.yaml"
DEFAULT_OUT = ROOT / "experiments" / "E06"
DEFAULT_DATA = ROOT / "data" / "processed" / "rotor"
NO_ROTOR_L2 = ROOT / "data" / "processed" / "iq_L2.h5"


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path: str | Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _scene(base: dict, params: dict) -> dict:
    scene = copy.deepcopy(base)
    rotor = scene["targets"][0]["rotor"]
    rotor.update({
        "blades": int(params["blades"]),
        "rpm": float(params["rpm"]),
        "radius_m": float(params["radius_m"]),
        "pitch_deg": float(params["pitch_deg"]),
        "enabled": True,
    })
    return scene


def _slow_time_from_synced(record: dict) -> tuple[np.ndarray, float, int]:
    """Synced slow-time at the median target range bin (same rule as S9 demo)."""
    fs_hz = float(record["fs_hz"])
    synced = sync_record(
        record["echo"], record["t_sec"],
        record["cfo_applied_hz"], record["sfo_drift_samples"], fs_hz,
    )
    tau_key = float(np.median(record["tau_s"]))
    bin_idx = int(round(tau_key * fs_hz))
    bin_idx = min(max(bin_idx, 0), synced.shape[1] - 1)
    return synced[:, bin_idx], tau_key, bin_idx


def _slow_time_from_l0(path: Path) -> tuple[np.ndarray, float, int]:
    with h5py.File(path, "r") as h5:
        echo = h5["echo"][:].astype(np.complex128)
        tau_s = np.asarray(h5["tau_s"][:], dtype=float)
        fs_hz = float(h5.attrs["fs_hz"])
    tau_key = float(np.median(tau_s))
    bin_idx = int(round(tau_key * fs_hz))
    bin_idx = min(max(bin_idx, 0), echo.shape[1] - 1)
    return echo[:, bin_idx], tau_key, bin_idx


def _modulation_hz(x: np.ndarray, fs_slow: float) -> float | None:
    """Fundamental blade-passing modulation of the slow-time magnitude.

    The body echo dominates the phase, so the centroid is the wrong probe.
    The rotor modulates the echo AMPLITUDE at f_BPF; for large tip excursions
    the 2nd/3rd harmonics can be stronger, so we return the LOWEST significant
    line rather than the global maximum. None = no line above the floor.
    """
    mag = np.abs(np.asarray(x))
    d = mag - mag.mean()
    if np.allclose(d, 0.0):
        return None
    n = 1 << int(np.ceil(np.log2(max(64, 8 * len(d)))))
    spectrum = np.abs(np.fft.rfft(d * np.hanning(len(d)), n=n))
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs_slow))
    mask = (freqs >= 10.0) & (freqs <= float(fs_slow) / 2.0)
    if not mask.any():
        return None
    band = spectrum[mask]
    band_freqs = freqs[mask]
    floor = float(np.median(band))
    min_peak = max(20.0 * floor, 0.02 * float(mag.mean()))

    peaks: list[tuple[float, float]] = []
    for i in range(1, len(band) - 1):
        if band[i] >= band[i - 1] and band[i] >= band[i + 1] and band[i] >= min_peak:
            peaks.append((float(band_freqs[i]), float(band[i])))
    if not peaks:
        return None
    strongest = max(power for _, power in peaks)
    # Keep lines within 10 dB of the strongest; return the lowest frequency.
    fundamental = [freq for freq, power in peaks if power >= 0.1 * strongest]
    return min(fundamental) if fundamental else None


def _analyse(x: np.ndarray, params: dict, cfg: dict) -> tuple[dict, tuple]:
    stft = cfg["stft"]
    f, t, S = spectrogram(
        x, fs_slow=float(stft["fs_slow"]),
        nperseg=int(stft["nperseg"]), overlap=int(stft["overlap"]),
        window=str(stft["window"]),
    )
    f_bpf = blade_pass_frequency_hz(int(params["blades"]), float(params["rpm"]))
    f_mud = max_micro_doppler_hz(
        float(params["rpm"]), float(params["radius_m"]), float(cfg["carrier_hz"]),
    )
    modulation = _modulation_hz(x, float(stft["fs_slow"]))
    metrics = {
        "params": {
            "blades": int(params["blades"]),
            "rpm": float(params["rpm"]),
            "radius_m": float(params["radius_m"]),
            "pitch_deg": float(params["pitch_deg"]),
        },
        "n_samples": int(len(x)),
        "centroid_hz": round(spectral_centroid(f, S), 3),
        "bandwidth_hz": round(spectral_bandwidth(f, S), 3),
        "entropy": round(spectral_entropy(S), 4),
        "f_bpf_theoretical_hz": round(f_bpf, 3),
        "f_bpf_measured_hz": None if modulation is None else round(modulation, 3),
        "f_bpf_measurement_note": (
            "lowest significant magnitude-modulation line (fundamental); "
            "harmonics can dominate for large tip excursions; None = below floor"
        ),
        "v_tip_mps": round(tip_velocity_mps(float(params["rpm"]), float(params["radius_m"])), 3),
        "f_mud_max_theoretical_hz": round(f_mud, 3),
        "aliasing": bool(f_mud > float(stft["fs_slow"]) / 2.0),
    }
    return metrics, (f, t, S)


def _feature_row(
    S: np.ndarray, f: np.ndarray, sample_id: str, recording_id: str,
    label: str, params: dict, cfg: dict, data_dir: Path,
) -> dict:
    return build_features(
        S=S, f_axis=f, sample_id=sample_id, recording_id=recording_id,
        label=label, split="test", out_dir=data_dir,
        nperseg=int(cfg["stft"]["nperseg"]), overlap=int(cfg["stft"]["overlap"]),
        fc_hz=float(cfg["carrier_hz"]), fs_slow=float(cfg["stft"]["fs_slow"]),
        f_bpf_hz=blade_pass_frequency_hz(int(params["blades"]), float(params["rpm"])),
        rotor_blades=int(params["blades"]), rotor_rpm=float(params["rpm"]),
        blade_radius_m=float(params["radius_m"]), pitch_deg=float(params["pitch_deg"]),
        window=str(cfg["stft"]["window"]),
    )


def _synth_case(
    base_scene: dict, params: dict, n_rows: int, out_dir: Path,
    rotor: bool, output_name: str, scene_path: Path | None = None,
) -> Path:
    scene = _scene(base_scene, params) if rotor else copy.deepcopy(base_scene)
    if not rotor:
        scene["targets"][0]["rotor"]["enabled"] = False
    summary = write_iq_h5(
        mode="const_v", n_rows=n_rows, rotor=rotor, output_dir=out_dir,
        scene=scene, output_name=output_name, scene_path=scene_path,
    )
    return Path(summary["path"])


def _plot_spectrogram(path: Path, no_rotor: tuple, rotor: tuple) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f_n, t_n, S_n = no_rotor
    f_r, t_r, S_r = rotor
    vmax = 10.0 * np.log10(float(S_n.max()) + np.finfo(float).eps)
    vmin = vmax - 50.0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (f, t, S), title in (
        (axes[0], no_rotor, "no rotor"),
        (axes[1], rotor, "physical rotor"),
    ):
        mesh = ax.pcolormesh(t, f, 10.0 * np.log10(S + np.finfo(float).eps),
                             shading="auto", vmin=vmin, vmax=vmax, cmap="magma")
        ax.set_title(title)
        ax.set_xlabel("time (s)")
        ax.set_ylim(-FS_SLOW / 2, FS_SLOW / 2)
    axes[0].set_ylabel("Doppler (Hz)")
    fig.colorbar(mesh, ax=axes, label="power (dB)")
    fig.suptitle("E06 — rotor vs no-rotor at the target range bin (SYNTHETIC)")
    fig.text(0.99, 0.005, "SYNTHETIC", ha="right", va="bottom", fontsize=8, color="0.45")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_sweep(path: Path, cases: list[dict], key: str, baseline_bw: float,
                title: str, xlabel: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [c["params"][key] for c in cases]
    bws = [c["bandwidth_hz"] for c in cases]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(xs, bws, "o-", label="rotor")
    ax.axhline(baseline_bw, color="tab:orange", linestyle="--", label="no rotor")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("spectral bandwidth (Hz)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.text(0.99, 0.005, "SYNTHETIC", ha="right", va="bottom", fontsize=8, color="0.45")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_modulation(path: Path, cases: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [c["params"]["rpm"] for c in cases]
    measured = [c["f_bpf_measured_hz"] for c in cases]
    theory = [c["f_bpf_theoretical_hz"] for c in cases]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(xs, theory, "k--", label="theory f_BPF")
    ax.plot(xs, [np.nan if v is None else v for v in measured], "o-", label="measured modulation")
    ax.set_xlabel("RPM")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title("E06 — rotor modulation vs RPM")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.text(0.99, 0.005, "SYNTHETIC", ha="right", va="bottom", fontsize=8, color="0.45")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_limitations(path: Path) -> None:
    path.write_text(
        "# E06 Phase 2 — Limitations (SYNTHETIC)\n\n"
        "- **Model:** point scatterers at the blade tip(s); one tip scatterer per blade by default.\n"
        "  Blade flex, aeroelasticity, blade-root blockage, and body shadowing are not modelled.\n"
        "- **RCS:** `rcs_sqm` is the constant scene value (0.05 m²) and is split equally over the\n"
        "  blade scatterers; the body echo is kept at the full scene RCS. This is a documented\n"
        "  simplification, not a calibrated RCS budget.\n"
        "- **Aliasing:** the physical tip Doppler is about ±1.89 kHz, but the S2 slow-time grid is\n"
        "  fs_slow = 1000 Hz (Nyquist ±500 Hz). The third harmonic and the tip extreme alias. The\n"
        "  metrics report the physical bound and the observed features separately.\n"
        "- **Range bin:** features use the median target delay bin (same rule as the Phase 1 demo);\n"
        "  target migration across bins over the CPI is not compensated.\n"
        "- **Noise:** the noise variance is derived from the BODY echo only, so the rotor/no-rotor\n"
        "  ablation uses exactly the same noise realisation and level. The total signal power grows\n"
        "  when blades are added, but the receiver-noise model is held fixed for a fair ablation.\n"
        "- **Sweeps:** RPM/pitch/radius sweeps use a 2 s L0 record to isolate the rotor parameter;\n"
        "  the main ablation uses the full 10 s L2 record (thermal + IQ/CFO/SFO impairments).\n"
        "- **Runtime:** wall-clock runtime is written to `run_log.json` and excluded from the\n"
        "  reproducibility manifest; it is not part of the scientific result.\n"
        "- **Scope:** only the official single-target `const_v` scenario. Multi-target rotor support\n"
        "  is rejected explicitly.\n"
        "- **Not included:** Sionna RT, PX4/Gazebo, KTH, or any measured data. Those belong to\n"
        "  later phases; this experiment is SYNTHETIC and must be labelled as such.\n"
        f"- **Domain gap:** {DOMAIN_GAP_NOTE}\n",
        encoding="utf-8",
    )


def _write_readme(path: Path) -> None:
    path.write_text(
        "# E06 — Phase 2 rotor micro-Doppler\n\n"
        "**Source: SYNTHETIC** (5G-NR simulator; not measured data).\n\n"
        "```bash\n"
        "python tools/run_e06_rotor.py --config experiments/E06/config.yaml\n"
        "```\n\n"
        "Artifacts:\n"
        "- `scene_rotor.yaml` — the exact scene used for the rotor record (`enabled: true`)\n"
        "- `metrics.json` — ablation + RPM/pitch/radius sweeps\n"
        "- `figures/` — spectrogram ablation, BW sweeps, modulation vs RPM\n"
        "- `manifest.json` — sha256 of inputs, outputs, and code\n"
        "- `run_log.json` — wall-clock runtime (excluded from the manifest)\n"
        "- `limitations.md` — aliasing, RCS split, noise model, scope\n"
        "- `phase1_snapshot/` — the Phase 1 toy-rotor E06 evidence\n\n"
        "Data: `data/processed/rotor/` (`iq_rotor.h5`, `iq_L1..L3.h5`, `s5_metrics.json`,\n"
        "`features_rotor.parquet`, `spectrograms/`).\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--skip-main", action="store_true",
                        help="reuse an existing rotor L2 record instead of rebuilding")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base_scene = load_scene(ROOT / "configs" / "scene.yaml")
    cfg["carrier_hz"] = float(base_scene["nr"]["fc_hz"])
    cfg["scenario_seed"] = int(base_scene["seed"])
    cfg["config_path"] = rel(args.config)

    out_dir = args.out
    data_dir = args.data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    shutil.rmtree(data_dir / "spectrograms", ignore_errors=True)

    rotor_params = dict(cfg["rotor"])
    rotor_params["enabled"] = True
    rotor_scene = _scene(base_scene, rotor_params)
    rotor_scene_path = out_dir / "scene_rotor.yaml"
    rotor_scene_path.write_text(yaml.safe_dump(rotor_scene, sort_keys=False), encoding="utf-8")
    t0 = time.time()

    # ---------------- main record + S5 ladder ----------------
    if not args.skip_main:
        print("[E06] building iq_rotor.h5 (full record)…")
        rotor_iq = _synth_case(
            base_scene, rotor_params, int(cfg["main"]["n_rows"] or 0) or None,
            data_dir, rotor=True, output_name="iq_rotor.h5",
            scene_path=rotor_scene_path,
        )
        print(f"[E06] rotor record: {rel(rotor_iq)}")
        print("[E06] running S5 ladder L1→L3…")
        run_s5_pipeline(
            mode="const_v", iq_path=rotor_iq, output_dir=data_dir,
            levels=("L1", "L2", "L3"),
        )
    main_rotor_path = data_dir / "iq_L2.h5"
    if not main_rotor_path.is_file():
        raise FileNotFoundError(f"missing rotor L2 record: {main_rotor_path}")

    # ---------------- main A: L2 rotor vs L2 no-rotor ----------------
    print("[E06] main A — rotor vs no-rotor on L2…")
    rotor_rec = load_iq_level(main_rotor_path)
    x_rotor, tau_r, bin_r = _slow_time_from_synced(rotor_rec)
    rotor_metrics, rotor_spec = _analyse(x_rotor, rotor_params, cfg)

    if not NO_ROTOR_L2.is_file():
        raise FileNotFoundError(f"missing Phase 1 no-rotor L2 record: {NO_ROTOR_L2}")
    no_rec = load_iq_level(NO_ROTOR_L2)
    x_no, tau_n, bin_n = _slow_time_from_synced(no_rec)
    no_params = dict(rotor_params)
    no_metrics, no_spec = _analyse(x_no, no_params, cfg)

    main = {
        "rotor": rotor_metrics,
        "no_rotor": no_metrics,
        "bw_ratio": round(rotor_metrics["bandwidth_hz"] / no_metrics["bandwidth_hz"], 3),
        "entropy_delta": round(rotor_metrics["entropy"] - no_metrics["entropy"], 4),
        "centroid_delta_hz": round(rotor_metrics["centroid_hz"] - no_metrics["centroid_hz"], 3),
        "target_bin_index": {"rotor": int(bin_r), "no_rotor": int(bin_n)},
        "target_range_excess_m": {
            "rotor": round(tau_r * C_MPS, 3),
            "no_rotor": round(tau_n * C_MPS, 3),
        },
        "rotor_l2_path": rel(main_rotor_path),
        "no_rotor_l2_path": rel(NO_ROTOR_L2),
    }

    feature_rows = [
        _feature_row(rotor_spec[2], rotor_spec[0], "E06-A-rotor-L2", "rotor-L2",
                     "rotor", rotor_params, cfg, data_dir),
        _feature_row(no_spec[2], no_spec[0], "E06-A-norotor-L2", "norotor-L2",
                     "no_rotor", no_params, cfg, data_dir),
    ]

    # ---------------- sweeps (L0, 2 s) ----------------
    sweep_n = int(cfg["sweeps"]["n_rows"])
    base_sweep_params = dict(rotor_params)
    with tempfile.TemporaryDirectory(prefix="e06_sweeps_") as tmp:
        tmp = Path(tmp)
        no_path = _synth_case(base_scene, base_sweep_params, sweep_n, tmp,
                              rotor=False, output_name="iq_no.h5")
        x_no_sweep, _, _ = _slow_time_from_l0(no_path)
        no_sweep_metrics, _ = _analyse(x_no_sweep, base_sweep_params, cfg)
        feature_rows.append(
            _feature_row(_analyse(x_no_sweep, base_sweep_params, cfg)[1][2],
                         _analyse(x_no_sweep, base_sweep_params, cfg)[1][0],
                         "E06-B-norotor-L0", "norotor-L0", "no_rotor",
                         base_sweep_params, cfg, data_dir)
        )

        def run_sweep(name: str, key: str, values: list) -> list[dict]:
            cases = []
            for value in values:
                params = dict(base_sweep_params)
                params[key] = value
                path = _synth_case(base_scene, params, sweep_n, tmp,
                                   rotor=True, output_name=f"iq_{name}_{value}.h5")
                x, _, _ = _slow_time_from_l0(path)
                metrics, spec = _analyse(x, params, cfg)
                cases.append(metrics)
                feature_rows.append(
                    _feature_row(spec[2], spec[0], f"E06-{name}-{value}",
                                 f"rotor-L0-{name}", "rotor", params, cfg, data_dir)
                )
            return cases

        rpm_cases = run_sweep("rpm", "rpm", cfg["sweeps"]["rpm"])
        pitch_cases = run_sweep("pitch", "pitch_deg", cfg["sweeps"]["pitch_deg"])
        radius_cases = run_sweep("radius", "radius_m", cfg["sweeps"]["radius_m"])

    # ---------------- figures ----------------
    figs = out_dir / "figures"
    fig_paths = []
    p = figs / "fig_spectrogram_ablation.png"
    _plot_spectrogram(p, no_spec, rotor_spec)
    fig_paths.append(p)
    p = figs / "fig_bw_vs_rpm.png"
    _plot_sweep(p, rpm_cases, "rpm", no_sweep_metrics["bandwidth_hz"],
                "E06 — bandwidth vs RPM (L0, 2 s)", "RPM")
    fig_paths.append(p)
    p = figs / "fig_bw_vs_pitch.png"
    _plot_sweep(p, pitch_cases, "pitch_deg", no_sweep_metrics["bandwidth_hz"],
                "E06 — bandwidth vs blade pitch (L0, 2 s)", "pitch (deg)")
    fig_paths.append(p)
    p = figs / "fig_bw_vs_radius.png"
    _plot_sweep(p, radius_cases, "radius_m", no_sweep_metrics["bandwidth_hz"],
                "E06 — bandwidth vs blade radius (L0, 2 s)", "radius (m)")
    fig_paths.append(p)
    p = figs / "fig_modulation_vs_rpm.png"
    _plot_modulation(p, rpm_cases)
    fig_paths.append(p)

    # ---------------- metrics + features ----------------
    metrics = {
        "experiment": cfg["experiment"],
        "source": "SYNTHETIC",
        "scenario_id": cfg["scenario_id"],
        "seed": cfg["seed"],
        "config": cfg,
        "main": main,
        "sweeps": {
            "baseline_no_rotor": no_sweep_metrics,
            "rpm": rpm_cases,
            "pitch_deg": pitch_cases,
            "radius_m": radius_cases,
        },
        "theory": {
            "f_bpf_hz": blade_pass_frequency_hz(
                int(rotor_params["blades"]), float(rotor_params["rpm"])),
            "v_tip_mps": tip_velocity_mps(
                float(rotor_params["rpm"]), float(rotor_params["radius_m"])),
            "f_mud_max_hz": max_micro_doppler_hz(
                float(rotor_params["rpm"]), float(rotor_params["radius_m"]),
                float(cfg["carrier_hz"])),
            "aliasing": bool(max_micro_doppler_hz(
                float(rotor_params["rpm"]), float(rotor_params["radius_m"]),
                float(cfg["carrier_hz"])) > float(cfg["stft"]["fs_slow"]) / 2.0),
        },
        "artifacts": {
            "scene_rotor": rel(rotor_scene_path),
            "rotor_iq": rel(data_dir / "iq_rotor.h5"),
            "rotor_levels": [rel(data_dir / f"iq_{lvl}.h5") for lvl in ("L1", "L2", "L3")],
            "s5_metrics": rel(data_dir / "s5_metrics.json"),
            "features": rel(data_dir / "features_rotor.parquet"),
            "figures": [rel(p) for p in fig_paths],
        },
        "domain_gap": DOMAIN_GAP_NOTE,
    }
    runtime_s = round(time.time() - t0, 2)
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "run_log.json").write_text(
        json.dumps({
            "experiment": cfg["experiment"],
            "runtime_s": runtime_s,
            "note": "wall-clock metadata; excluded from the reproducibility manifest",
        }, indent=2),
        encoding="utf-8",
    )

    features_path = data_dir / "features_rotor.parquet"
    write_features_parquet(feature_rows, features_path)

    _write_limitations(out_dir / "limitations.md")
    _write_readme(out_dir / "README.md")

    # ---------------- manifest ----------------
    inputs = [
        args.config, rotor_scene_path, ROOT / "configs" / "scene.yaml",
        ROOT / "data" / "processed" / "echo_gt_const_v.parquet",
        ROOT / "data" / "processed" / "trajectory_const_v.parquet",
        ROOT / "configs" / "nr_config.yaml",
        ROOT / "data" / "processed" / "tx_samples.npy",
        ROOT / "data" / "processed" / "srs_grid.npy",
        ROOT / "data" / "processed" / "iq.h5",
        NO_ROTOR_L2,
    ]
    outputs = [
        data_dir / "iq_rotor.h5", data_dir / "iq_L1.h5",
        data_dir / "iq_L2.h5", data_dir / "iq_L3.h5",
        data_dir / "s5_metrics.json", features_path, metrics_path,
        *fig_paths, out_dir / "limitations.md", out_dir / "README.md",
        *sorted((data_dir / "spectrograms").glob("*.npy")),
    ]
    code = [
        ROOT / "src" / "echoeye" / "channel" / "synthesis.py",
        ROOT / "src" / "echoeye" / "microdoppler" / "rotor.py",
        ROOT / "src" / "echoeye" / "microdoppler" / "features.py",
        ROOT / "src" / "echoeye" / "microdoppler" / "stft.py",
        Path(__file__).resolve(),
    ]
    manifest = {
        "experiment": cfg["experiment"],
        "source": "SYNTHETIC",
        "scenario_id": cfg["scenario_id"],
        "seed": cfg["seed"],
        "config_sha256": sha256(args.config),
        "inputs": {rel(p): sha256(p) for p in inputs if Path(p).is_file()},
        "outputs": {rel(p): sha256(p) for p in outputs if Path(p).is_file()},
        "code": {rel(p): sha256(p) for p in code if Path(p).is_file()},
        "domain_gap": DOMAIN_GAP_NOTE,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nE06 complete — SYNTHETIC")
    print(f"  BW: rotor={rotor_metrics['bandwidth_hz']:.2f} Hz  "
          f"no-rotor={no_metrics['bandwidth_hz']:.2f} Hz  "
          f"ratio={main['bw_ratio']:.2f}x")
    print(f"  f_muD,max (physical) = {metrics['theory']['f_mud_max_hz']:.1f} Hz "
          f"(aliasing={metrics['theory']['aliasing']})")
    print(f"  metrics : {rel(metrics_path)}")
    print(f"  features: {rel(features_path)}")
    print(f"  figures : {rel(figs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
