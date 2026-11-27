"""S3 — 5G NR waveform layer: OFDM modulation + SRS pilot generation.

Sanity-loopback scope (master plan, SIM-02): mod/demod round trip with
EVM ≈ 0 — NOT a claim of a "full 5G signal" (py3gpp block replacement is
Phase 2+ per the governing rules).

Governing rules enforced here:
- every number comes from ``configs/scene.yaml`` via ``echoeye.config.load_scene``
  — no hard-coded physics in this package
- the delivered waveform is an **SRS beacon** (one active symbol per slot,
  locked decision 2026-11-16) — documented deviation from a full data grid
- long CP applied at symbol 0 only — documented deviation from TS 38.211
  Table 5.3.1-2 (spec: symbols 0 and 7 for μ=1); locked with the delivered
  artifacts so S4 consumes exactly the samples that were audited
"""

from echoeye.nr.waveform import (
    CP_LONG_SAMPLES,
    CP_NORMAL_SAMPLES,
    N_SYM,
    SRS_COMB,
    SRS_N_RB,
    SRS_SYMBOL_INDEX,
    generate,
    loopback_evm,
    ofdm_demodulate,
    ofdm_modulate,
    srs_low_papr_sequence,
)

__all__ = [
    "CP_LONG_SAMPLES",
    "CP_NORMAL_SAMPLES",
    "N_SYM",
    "SRS_COMB",
    "SRS_N_RB",
    "SRS_SYMBOL_INDEX",
    "generate",
    "loopback_evm",
    "ofdm_demodulate",
    "ofdm_modulate",
    "srs_low_papr_sequence",
]
