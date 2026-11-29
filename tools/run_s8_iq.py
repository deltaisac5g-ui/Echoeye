"""Run S7->S8 on a supplied S5 IQ level and write auditable artifacts.

Example (from the repository root):
    python tools/run_s8_iq.py --level L2 --method os

The script evaluates six non-overlapping 200 ms CPIs. Ground-truth range and
Doppler come from the independent tau_s/fd_hz oracle datasets in the IQ file.
The truth gate is used ONLY for evaluation/association, never by CFAR.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from echoeye.detection.cfar import run_cfar
from echoeye.dsp.channel_est import channel_estimate_model
from echoeye.dsp.range_doppler import C_MPS, range_doppler_map
from echoeye.dsp.record import load_iq_level
from echoeye.dsp.sync import sync_record


def _nearest(axis: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(np.asarray(axis, dtype=float) - value)))


def run(level: str, method: str, pfa: float) -> dict:
    level = level.upper()
    if level not in {"L1", "L2", "L3"}:
        raise ValueError("level must be L1, L2, or L3")

    processed = ROOT / "data" / "processed"
    rec = load_iq_level(processed / f"iq_{level}.h5", n_rows=1200)
    nr = yaml.safe_load((ROOT / "configs" / "nr_config.yaml").read_text(encoding="utf-8"))
    grid = np.load(processed / "srs_grid.npy")
    beacon = grid[int(nr["srs"]["symbol_index"])].astype(np.complex128)
    pilots = np.unique(np.load(processed / "srs_pilot_positions.npy")[:, 1].astype(int))

    rows = rec["echo"]
    if "cfo_applied_hz" in rec and "sfo_drift_samples" in rec:
        rows = sync_record(rows, rec["t_sec"], rec["cfo_applied_hz"],
                           rec["sfo_drift_samples"], float(nr["fs_hz"]))

    n_cpi = 200
    n_blocks = min(6, rows.shape[0] // n_cpi)
    if n_blocks < 1:
        raise ValueError("IQ record does not contain a complete 200-row CPI")
    # CPI duration in ms — n_cpi is a ROW count; ms come from the record's
    # own slow-time grid (all numbers carry units).
    cpi_ms = n_cpi * float(np.median(np.diff(np.asarray(rec["t_sec"], dtype=float)))) * 1e3

    rows_out: list[dict] = []
    all_detections: list[dict] = []
    errors_range: list[float] = []
    errors_doppler: list[float] = []
    errors_velocity: list[float] = []
    hit_blocks = 0
    total_det = 0
    total_fp_cells = 0
    total_non_target_cells = 0
    total_truth_cells = 0
    total_tp_cells = 0

    lam = C_MPS / float(nr["fc_hz"])
    for block in range(n_blocks):
        sl = slice(block * n_cpi, (block + 1) * n_cpi)
        H, _alpha_hat, _tau_hat = channel_estimate_model(
            rows[sl], beacon, pilots, beacon.size, float(nr["scs_khz"])
        )
        rd = range_doppler_map(
            H, rec["t_sec"][sl], 60e3, float(nr["fc_hz"]), bistatic=True
        )
        truth_range = float(C_MPS * np.median(rec["tau_s"][sl]))
        truth_fd = float(np.median(rec["fd_hz"][sl]))
        truth_velocity = truth_fd * lam / 2.0
        ir = _nearest(rd.range_m, truth_range)
        idop = _nearest(rd.doppler_hz, truth_fd)

        result = run_cfar(np.abs(rd.map) ** 2, method=method, pfa=pfa)
        # One-bin oracle cell neighborhood is the independent target-cell mask.
        truth_mask = np.zeros(rd.map.shape, dtype=bool)
        truth_mask[max(0, idop - 1):idop + 2,
                   max(0, ir - 1):ir + 2] = True
        truth_mask &= result.valid_cells
        det = result.detections & result.valid_cells
        tp = int(np.count_nonzero(det & truth_mask))
        fp = int(np.count_nonzero(det & ~truth_mask))
        ntruth = int(np.count_nonzero(truth_mask))
        nnon = int(np.count_nonzero(result.valid_cells & ~truth_mask))
        total_tp_cells += tp
        total_fp_cells += fp
        total_truth_cells += ntruth
        total_non_target_cells += nnon
        total_det += int(np.count_nonzero(det))

        # Evaluation-only association: among detections in +/-2 bins of the
        # oracle cell, choose the strongest. CFAR itself never sees this gate.
        gate = np.zeros(rd.map.shape, dtype=bool)
        gate[max(0, idop - 2):idop + 3,
             max(0, ir - 2):ir + 3] = True
        candidates = np.argwhere(det & gate)
        estimate_range = estimate_fd = estimate_velocity = None
        if candidates.size:
            powers = np.abs(rd.map[candidates[:, 0], candidates[:, 1]]) ** 2
            r_idx, d_idx = candidates[int(np.argmax(powers))][1], candidates[int(np.argmax(powers))][0]
            estimate_range = float(rd.range_m[r_idx])
            estimate_fd = float(rd.doppler_hz[d_idx])
            estimate_velocity = estimate_fd * lam / 2.0
            errors_range.append(estimate_range - truth_range)
            errors_doppler.append(estimate_fd - truth_fd)
            errors_velocity.append(estimate_velocity - truth_velocity)
            hit_blocks += 1

        rows_out.append({
            "block": block,
            "start_row": block * n_cpi,
            "truth_range_m": truth_range,
            "truth_doppler_hz": truth_fd,
            "truth_radial_velocity_mps": truth_velocity,
            "truth_range_bin": ir,
            "truth_doppler_bin": idop,
            "target_cells_detected": tp,
            "target_truth_cells": ntruth,
            "false_positive_cells_target_present_map": fp,
            "valid_non_target_cells": nnon,
            "detections": int(np.count_nonzero(det)),
            "associated_estimated_range_m": estimate_range,
            "associated_estimated_doppler_hz": estimate_fd,
            "associated_estimated_velocity_mps": estimate_velocity,
            "range_error_m": None if estimate_range is None else estimate_range - truth_range,
            "doppler_error_hz": None if estimate_fd is None else estimate_fd - truth_fd,
            "velocity_error_mps": None if estimate_velocity is None else estimate_velocity - truth_velocity,
            "range_resolution_m": float(rd.delta_range_m),
            "doppler_resolution_hz": float(rd.delta_doppler_hz),
        })

        rr, cc = np.nonzero(det)
        for d, r in zip(rr.tolist(), cc.tolist()):
            all_detections.append({
                "block": block,
                "range_bin": r,
                "doppler_bin": d,
                "range_m": float(rd.range_m[r]),
                "doppler_hz": float(rd.doppler_hz[d]),
                "radial_velocity_mps": float(rd.doppler_hz[d] * lam / 2.0),
                "power_linear": float(np.abs(rd.map[d, r]) ** 2),
                "cfar_method": method,
            })

    rmse = lambda values: float(np.sqrt(np.mean(np.square(values)))) if values else None
    report = {
        "stage": "S8 real-IQ validation",
        "level": level,
        "capture_id": str(rec.get("capture_id", "unknown")),
        "mode": str(rec.get("mode", "unknown")),
        "method": method,
        "design_pfa": float(pfa),
        "cpi_ms": round(cpi_ms, 6),
        "blocks_evaluated": n_blocks,
        "blocks_with_oracle_gated_detection": hit_blocks,
        "detection_block_rate": hit_blocks / n_blocks,
        "cellwise_pd_in_oracle_truth_mask": total_tp_cells / total_truth_cells if total_truth_cells else None,
        "false_positive_fraction_on_target_present_maps": total_fp_cells / total_non_target_cells if total_non_target_cells else None,
        "total_detections": total_det,
        "conditional_oracle_gated_range_rmse_m": rmse(errors_range),
        "conditional_oracle_gated_doppler_rmse_hz": rmse(errors_doppler),
        "conditional_oracle_gated_radial_velocity_rmse_mps": rmse(errors_velocity),
        "interpretation": {
            "pfa_note": "This is NOT a noise-only empirical Pfa. A dedicated no-target IQ recording is required for that.",
            "rmse_note": "RMSE is conditional on oracle-gated association within +/-2 bins; it is an evaluation metric, not a blind tracker result.",
            "truth_note": "Truth range is c*tau for this bistatic scenario; truth Doppler is the stored fd_hz oracle. The truth mask is built independently of CFAR outputs.",
        },
        "blocks": rows_out,
    }

    out = ROOT / "results" / "s8"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"real_iq_{level}_{method}_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    # CSV is deliberately used here as a portable candidate export. The
    # library pipeline still emits Parquet when pyarrow is installed.
    import csv
    csv_path = out / f"real_iq_{level}_{method}_detections.csv"
    if all_detections:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_detections[0]))
            writer.writeheader()
            writer.writerows(all_detections)
    else:
        csv_path.write_text("block,range_bin,doppler_bin,range_m,doppler_hz,radial_velocity_mps,power_linear,cfar_method\n", encoding="utf-8")

    print(json.dumps({k: v for k, v in report.items() if k != "blocks"}, indent=2))
    print(f"Report: {out / f'real_iq_{level}_{method}_report.json'}")
    print(f"Detections CSV: {csv_path}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", default="L2", choices=["L1", "L2", "L3"])
    parser.add_argument("--method", default="os", choices=["ca", "os"])
    parser.add_argument("--pfa", type=float, default=1e-4)
    args = parser.parse_args()
    run(args.level, args.method, args.pfa)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
