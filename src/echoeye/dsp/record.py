"""S6 — DSP 0/2: the IQ record reader.

One sanctioned loader for the S4/S5 contract files (``iq.h5`` and its
per-level extensions ``iq_{L1,L2,L3}.h5``): the S4 datasets, the S5
per-row impairment datasets, and the provenance attrs downstream stages
key on. S7/S8 consume the SAME helper — the record schema stays in ONE
place, mirroring how ``load_scene`` owns scene.yaml for S1.

No mutation, no interpretation: raw datasets + attrs, sliced by row.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

# The S4 contract datasets + the S5 additions (writer.py's own tuple, kept
# in sync by that module's tests — duplicated here only as documentation).
# dl_m (the bistatic path excess) is included because S7 uses it as the
# physically-correct range axis (the rescue-guide rule "x: ΔL×c bistatic").
S4_DATASETS = ("t_sec", "target_ids", "tau_s", "fd_hz", "alpha_mag", "alpha_phase_rad", "dl_m")
S5_DATASETS = ("cfo_applied_hz", "sfo_drift_samples")


def load_iq_level(path: str | Path, n_rows: int | None = None) -> dict:
    """Load one IQ record (optionally its first ``n_rows``) — no mutation.

    Returns the echo block as complex128, every meta dataset, and the
    provenance/numerology attrs S6 must respect (fs_hz, n_fft,
    beacon_symbol, mode, capture lineage).
    """
    iq_path = Path(path)
    if not iq_path.is_file():
        raise FileNotFoundError(
            f"IQ record not found: {iq_path} — regenerate it from the S4/S5 "
            "pipeline (HANDOVER_S5 §7) before running the DSP stages")
    sl = slice(n_rows)
    with h5py.File(iq_path, "r") as h5:
        rec: dict = {
            "echo": h5["echo"][sl].astype(np.complex128),
            "t_sec": h5["t_sec"][sl],
            "tau_s": h5["tau_s"][sl],
            "fd_hz": h5["fd_hz"][sl],
            "alpha_mag": h5["alpha_mag"][sl],
            "alpha_phase_rad": h5["alpha_phase_rad"][sl],
        }
        # dl_m is the S4 bistatic path excess — optional on legacy records
        # (added to S4_DATASETS for S7's range axis; older records predate
        # it). Read defensively so the loader stays the single source.
        if "dl_m" in h5:
            rec["dl_m"] = h5["dl_m"][sl]
        if "target_ids" in h5:
            rec["target_ids"] = h5["target_ids"][sl]
        for key in S5_DATASETS:                     # the S5 extensions
            if key in h5:
                rec[key] = h5[key][sl]
        for attr in ("fs_hz", "n_fft", "beacon_symbol", "dt_sec", "mode",
                     "scenario_id", "capture_id", "impairments_level", "seed"):
            if attr in h5.attrs:
                rec[attr] = h5.attrs[attr]
    rec["path"] = iq_path
    return rec
