"""S4 M6 — the final rejection gate: measurements are JUDGED, not trusted.

The answer key (echo_gt, M4) is the truth; any measurement taken from
``iq.h5`` must pass this gate with a DOCUMENTED verdict. Nothing is
accepted silently — every check returns ACCEPTED/REJECTED with a reason.

Checks provided (all deterministic, all reference scene.yaml via load_scene):
- ``verify_delay``          — measured τ vs key τ, tolerance ±0.5 sample
                              (the fractional-delay measurement resolution).
                              A monostatic ``cτ/2`` measurement is off by
                              HALF the true delay → automatically REJECTED
                              (the forbidden-formula guard, enforced here).
- ``verify_doppler``        — measured fD vs key fD, tolerance ±2 Hz.
                              A monostatic ``2v/λ`` estimate is off by
                              hundreds of Hz → automatically REJECTED.
- ``verify_iq_provenance``  — the iq.h5 attrs must exist and their stored
                              sha256 values must match the input files on
                              disk (tx_samples / scene / srs_grid /
                              trajectory / echo_gt). A tampered or
                              provenance-stripped file is REJECTED.
- ``verify_iq_measurements``— delay probes + Doppler window measured from
                              the stored echo and judged against the key.
- ``final_rejection_report``— the M6 report: every check, every verdict.

Tolerances (documented, from the M5 measurement noise):
- delay:  ±0.5 sample (parabolic matched-filter resolution ~0.1 sample)
- doppler: ±2 Hz (DC-pilot phase-slope fit margin; measured error < 0.1 Hz)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if __name__ == "__main__":
    # Direct execution: bootstrap the src layout BEFORE the package imports below
    # (same intent as synthesis.py / echo_gt.py).
    sys.path.insert(0, str(_REPO_ROOT / "src"))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Arabic output on cp1252 consoles

import h5py
import numpy as np
import pandas as pd
import yaml

from echoeye.channel.geometry import C_MPS

TOL_DELAY_SAMPLES = 0.5
TOL_DOPPLER_HZ = 2.0

REQUIRED_IQ_ATTRS = (
    "stage", "scenario_id", "mode", "sensor_id", "capture_id",
    "impairments_level", "seed", "fs_hz", "n_fft", "beacon_symbol",
    "sha256_tx_samples", "sha256_srs_grid", "sha256_scene",
    "sha256_trajectory", "sha256_echo_gt", "health_flags",
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


def measure_delay_samples(echo_row: np.ndarray, beacon_grid: np.ndarray) -> float:
    """Matched-filter delay estimate in samples (parabolic-refined peak).

    ``echo_row`` is the stored beacon-symbol echo (n_fft,); the estimate is
    relative to the body start (the stored echo has no CP).
    """
    clean = np.fft.ifft(np.fft.ifftshift(beacon_grid)) * np.sqrt(beacon_grid.size)
    corr = np.abs(np.correlate(echo_row.astype(np.complex128), clean, mode="full"))
    peak = int(np.argmax(corr))
    lags = np.arange(-beacon_grid.size + 1, beacon_grid.size)
    if 0 < peak < corr.size - 1:
        y0, y1, y2 = corr[peak - 1], corr[peak], corr[peak + 1]
        delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30)
    else:
        delta = 0.0
    return float(lags[peak] + delta)


def measure_doppler_hz(echo_block: np.ndarray, t_sec: np.ndarray) -> float:
    """Doppler from the DC-subcarrier phase slope (Hz) over a block of rows.

    The DC bin's delay phase is e^0 = 1 → its phase is the pure carrier
    phase −2πfc·τ(t), whose slope IS the Doppler. Full-band correlation is
    NOT used here: its phase crosses Dirichlet-kernel nulls (π-jumps) as τ
    moves — documented in tools/demo_s4_iq.py station 4.
    """
    spec = np.fft.fft(echo_block.astype(np.complex128), axis=1)
    phases = np.unwrap(np.angle(spec[:, 0]))
    t = np.asarray(t_sec, dtype=float)
    slope = np.polyfit(t - t[0], phases - phases[0], 1)[0]
    return float(slope / (2.0 * np.pi))


def verify_delay(measured_tau_s: float, key_tau_s: float, fs_hz: float) -> dict:
    """Judge a delay measurement against the key. ±0.5 sample tolerance.

    Note: a monostatic ``cτ/2`` measurement equals half the true bistatic
    delay — for any τ > 1 sample this is automatically REJECTED here.
    """
    diff_samples = (float(measured_tau_s) - float(key_tau_s)) * float(fs_hz)
    ok = abs(diff_samples) <= TOL_DELAY_SAMPLES
    if ok:
        reason = f"within ±{TOL_DELAY_SAMPLES} sample tolerance (off by {diff_samples:+.3f} samples)"
    else:
        reason = (
            f"delay off by {diff_samples:+.2f} samples (> ±{TOL_DELAY_SAMPLES}) — "
            f"measured {float(measured_tau_s)*1e9:.2f} ns vs key {float(key_tau_s)*1e9:.2f} ns"
        )
    return {"verdict": "ACCEPTED" if ok else "REJECTED", "reason": reason,
            "diff_samples": diff_samples}


def verify_doppler(measured_hz: float, key_fd_hz: float) -> dict:
    """Judge a Doppler measurement against the key. ±2 Hz tolerance.

    Note: a monostatic ``2v/λ`` estimate ignores the bistatic geometry and
    lands hundreds of Hz away from the key → automatically REJECTED here.
    """
    diff = float(measured_hz) - float(key_fd_hz)
    ok = abs(diff) <= TOL_DOPPLER_HZ
    if ok:
        reason = f"within ±{TOL_DOPPLER_HZ} Hz tolerance (off by {diff:+.3f} Hz)"
    else:
        reason = f"doppler off by {diff:+.2f} Hz (> ±{TOL_DOPPLER_HZ}) — measured {float(measured_hz):+.2f} Hz vs key {float(key_fd_hz):+.2f} Hz"
    return {"verdict": "ACCEPTED" if ok else "REJECTED", "reason": reason, "diff_hz": diff}


def verify_iq_provenance(iq_path: str | Path, repo_root: Path | None = None) -> dict:
    """Judge the iq.h5 provenance: attrs present + stored hashes vs disk.

    Any missing attr or hash mismatch → REJECTED with the exact mismatch
    listed. This is the tamper guard for the data-contract file itself.
    """
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    iq_path = Path(iq_path)
    checks = []

    def _fail(reason: str) -> dict:
        return {"verdict": "REJECTED", "reason": reason, "checks": checks}

    if not iq_path.is_file():
        return _fail(f"iq file not found: {iq_path}")

    with h5py.File(iq_path, "r") as h5:
        missing = [a for a in REQUIRED_IQ_ATTRS if a not in h5.attrs]
        if missing:
            checks.append({"check": "attrs-present", "verdict": "REJECTED",
                           "reason": f"missing provenance attrs: {missing}"})
            return _fail("provenance attrs missing — file provenance-stripped or forged")

        mode = h5.attrs["mode"]
        expected_hashes = {
            "sha256_tx_samples": root / "data" / "processed" / "tx_samples.npy",
            "sha256_srs_grid": root / "data" / "processed" / "srs_grid.npy",
            "sha256_scene": root / "configs" / "scene.yaml",
            "sha256_trajectory": root / "data" / "processed" / f"trajectory_{mode}.parquet",
            "sha256_echo_gt": root / "data" / "processed" / f"echo_gt_{mode}.parquet",
        }
        for attr, path in expected_hashes.items():
            stored = h5.attrs[attr]
            if not Path(path).is_file():
                checks.append({"check": attr, "verdict": "REJECTED",
                               "reason": f"input file missing on disk: {path.name}"})
                continue
            actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            ok = stored == actual
            checks.append({"check": attr, "verdict": "ACCEPTED" if ok else "REJECTED",
                           "reason": "matches file on disk" if ok else
                                     f"hash mismatch — file changed after capture (stored {stored[:12]} vs disk {actual[:12]})"})

    bad = [c for c in checks if c["verdict"] == "REJECTED"]
    if bad:
        return {"verdict": "REJECTED",
                "reason": "; ".join(c["reason"] for c in bad), "checks": checks}
    return {"verdict": "ACCEPTED",
            "reason": f"all {len(checks)} input hashes match the files on disk",
            "checks": checks}


def verify_iq_measurements(
    iq_path: str | Path,
    scene: dict | None = None,
    delay_probe_rows: tuple[int, ...] = (0, 2500, 5000, 7500, 9999),
    doppler_window: tuple[int, int] = (2000, 2400),
) -> dict:
    """Measure delay/Doppler from the stored echo and judge vs the key."""
    if scene is None:
        from echoeye.config import load_scene

        scene = load_scene()
    # waveform sample rate — from nr_config (the documented deviation-aware value)
    nr_cfg = yaml.safe_load((_REPO_ROOT / "configs" / "nr_config.yaml").read_text(encoding="utf-8"))
    fs_hz = float(nr_cfg["fs_hz"])
    iq_path = Path(iq_path)

    mode = "const_v"
    try:
        with h5py.File(iq_path, "r") as h5:
            mode = h5.attrs["mode"]
    except OSError:
        return {"verdict": "REJECTED", "reason": f"cannot open iq file: {iq_path}", "checks": []}

    key = pd.read_parquet(_REPO_ROOT / "data" / "processed" / f"echo_gt_{mode}.parquet")
    grid = np.load(_REPO_ROOT / "data" / "processed" / "srs_grid.npy")
    beacon = grid[13].astype(np.complex128)  # the SRS beacon symbol (locked decision)

    checks = []
    with h5py.File(iq_path, "r") as h5:
        t = h5["t_sec"][()]
        echo = h5["echo"]
        n_time = t.size

        # delay probes
        for r in delay_probe_rows:
            if r >= n_time:
                continue
            tt = float(t[r])
            krow = key[np.isclose(key["t_sec"], tt, atol=1e-9)]
            if krow.empty:
                checks.append({"check": f"delay@row{r}", "verdict": "REJECTED",
                               "reason": f"no answer-key row for t={tt:.3f}s — wrong scenario?"})
                continue
            est_tau = measure_delay_samples(echo[r].astype(np.complex128), beacon) / fs_hz
            res = verify_delay(est_tau, float(krow["tau_s"].iloc[0]), fs_hz)
            checks.append({"check": f"delay@row{r} (t={tt:.2f}s)", **res,
                           "measured_ns": est_tau * 1e9, "key_ns": float(krow["tau_s"].iloc[0]) * 1e9})

        # doppler window
        w0, w1 = doppler_window
        if w1 < n_time:
            block = echo[w0:w1].astype(np.complex128)
            fd_meas = measure_doppler_hz(block, t[w0:w1])
            # fair reference: the key's own phase slope over the same window
            # (x-axis = TIME — fitting against tau gives −fc, not the Doppler)
            fc = float(scene["nr"]["fc_hz"])
            tau_win = key_by_time_tau(key, t[w0:w1])
            phi_key = -2.0 * np.pi * fc * tau_win
            t_win = t[w0:w1]
            slope_key = np.polyfit(t_win - t_win[0], phi_key - phi_key[0], 1)[0]
            fd_key = slope_key / (2.0 * np.pi)
            res = verify_doppler(fd_meas, fd_key)
            checks.append({"check": f"doppler@rows{w0}-{w1}", **res,
                           "measured_hz": fd_meas, "key_hz": fd_key})

    bad = [c for c in checks if c["verdict"] == "REJECTED"]
    return {"verdict": "ACCEPTED" if not bad else "REJECTED",
            "reason": "all measurement checks within tolerance" if not bad else
                      "; ".join(c["reason"] for c in bad),
            "checks": checks}


def key_by_time_tau(key: pd.DataFrame, times: np.ndarray) -> np.ndarray:
    """Key tau_s aligned to the given times (single-target scenarios)."""
    merged = pd.merge(pd.DataFrame({"t_sec": times}), key[["t_sec", "tau_s"]],
                      on="t_sec", how="left")
    if merged["tau_s"].isna().any():
        raise ValueError("answer key missing rows for the requested times")
    return merged["tau_s"].to_numpy()


def final_rejection_report(iq_path: str | Path, scene: dict | None = None) -> dict:
    """The M6 report: provenance + measurements, one combined verdict."""
    prov = verify_iq_provenance(iq_path)
    meas = verify_iq_measurements(iq_path, scene=scene)
    overall = "ACCEPTED" if prov["verdict"] == "ACCEPTED" and meas["verdict"] == "ACCEPTED" else "REJECTED"
    return {"overall": overall,
            "provenance": prov,
            "measurements": meas,
            "reason": "all gates passed" if overall == "ACCEPTED" else
                      f"provenance: {prov['reason']} | measurements: {meas['reason']}"}


if __name__ == "__main__":  # standalone: python src/echoeye/channel/rejection.py
    from echoeye.config import load_scene

    report = final_rejection_report(_REPO_ROOT / "data" / "processed" / "iq.h5", load_scene())
    print("=" * 60)
    print("EchoEye | S4-M6 final rejection report — iq.h5")
    print("=" * 60)
    print("OVERALL:", report["overall"])
    print("provenance :", report["provenance"]["verdict"], "—", report["provenance"]["reason"])
    for c in report["measurements"]["checks"]:
        print(f"  {c['check']:24s} {c['verdict']:8s} {c['reason'][:70]}")
    print("measurements:", report["measurements"]["verdict"])
