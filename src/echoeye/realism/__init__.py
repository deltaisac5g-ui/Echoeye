"""EchoEye S5 — Impairments, Clutter & Realism package.

Turns the clean S4 receiver record into the four documented realism levels
and measures every effect from the record itself:

    L0  clean parent (iq.h5, S4-M5)          — the untouched reference
    L1  + thermal AWGN (Noise Figure) + ADC  — awgn.py, metrics.SQNR
    L2  + IQ imbalance (image frequency)     — hardware.py, metrics.IRR
        + CFO + SFO
    L3  + clutter (static + moving) with     — clutter.py, metrics.IF_dB
        suppression (IF before/after)

The S5 rules (mirroring the S4 gate discipline):
- ``load_realism()`` is the ONLY sanctioned reader of ``configs/realism.yaml``.
- scene.yaml remains the source of truth; the realism file must carry the
  same ``scenario_id``.
- randomness is allowed ONLY through the scene seed — same seed, same file
  bit-for-bit (``track_times=False`` provenance, SEC-1).
- CFO/SFO/IQ are config constants, never drawn from RNG (plan p.28).
- clutter delays live on the BISTATIC bin map — ``cτ/2`` stays forbidden.
- fractional delays are frequency-domain ramps — ``integer roll`` stays
  forbidden (the S4 handover rule inherited here).
"""

from echoeye.realism.config import RealismError, load_realism
from echoeye.realism.pipeline import run_s5_pipeline

__all__ = ("RealismError", "load_realism", "run_s5_pipeline")
