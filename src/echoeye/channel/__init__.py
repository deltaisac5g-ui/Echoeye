"""S4 — Bistatic channel: geometry, Doppler, link budget, echo synthesis.

Passive bistatic radar: the 5G tower (Tx) illuminates, we (Rx) listen.
The echo travels Tx→target→Rx — two DIFFERENT legs — so the measured
delay comes from the excess path ΔL over the direct Tx→Rx line.

Monostatic shortcuts are FORBIDDEN here (governing rules):
- ``R = cτ/2`` — the legs differ, there is no factor 2
- ``fD = 2v/λ`` — Doppler is geometry-dependent: fD = −(1/λ)·vᵀ(u_t + u_r)

Stage progress:
- M1 geometry  : compute_geometry — ΔL(t), τ(t) per row
- M2 Doppler   : compute_doppler — fD(t) per row
- M3 link      : fspl_db, compute_link, make_noise — echo strength + SNR
- M4 answer key: build_echo_gt, write_echo_gt_files — echo_gt_{mode}.parquet
- M5 echo synthesis onto the S3 waveform (iq.h5) — waiting on S3 delivery
"""

from echoeye.channel.geometry import C_MPS, GEOMETRY_COLUMNS, compute_geometry
from echoeye.channel.doppler import DOPPLER_COLUMNS, compute_doppler
from echoeye.channel.link import LINK_COLUMNS, compute_link, fspl_db, make_noise, noise_variance
from echoeye.channel.echo_gt import ECHO_GT_COLUMNS, build_echo_gt, write_echo_gt_files
from echoeye.channel.synthesis import (
    echo_grid,
    synth_echo_multi_row,
    synth_echo_row,
    write_iq_h5,
)

__all__ = [
    "C_MPS",
    "GEOMETRY_COLUMNS",
    "compute_geometry",
    "DOPPLER_COLUMNS",
    "compute_doppler",
    "LINK_COLUMNS",
    "fspl_db",
    "compute_link",
    "make_noise",
    "noise_variance",
    "ECHO_GT_COLUMNS",
    "build_echo_gt",
    "write_echo_gt_files",
    "echo_grid",
    "synth_echo_multi_row",
    "synth_echo_row",
    "write_iq_h5",
]
