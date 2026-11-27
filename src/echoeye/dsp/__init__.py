"""EchoEye S6+S7 — DSP package: synchronization, channel estimation, RD maps.

Consumes the S5 contract records and hands S7/S8 wire-honest estimates:

    iq_L2.h5 ──sync.py──► SFO⁻¹→CFO⁻¹ corrected rows (record.py loader)
             ──channel_est.py──► Ĥ at the 1632 SRS pilots + NMSE gate
             ──range_doppler.py──► Range–Doppler map (axes metres/hertz)

The S6 rules (the gate discipline inherited from S1–S5):
- correction keys are the per-row datasets the S5 writer stored
  (``cfo_applied_hz`` / ``sfo_drift_samples``) — never the realism.yaml
  parameters directly (``load_realism()`` stays its only reader);
- the CFO φ0 is NOT a dataset: the constant common phase is unknowable on
  the wire and NMSE is judged phase-aligned (documented nuisance);
- plan law p.29 pinned by tests: CFO correction precedes ANY Doppler
  derivation — the un-corrected DC-pilot slope reads f_D + Δf exactly;
- integer roll stays forbidden — every delay op is a fractional
  frequency-domain ramp (the S4 handover rule);
- the oracle philosophy: estimators read the record only; the answer key
  (τ, α, φ) is rebuilt solely by the tests for the NMSE judgment.

The S7 rules (the SAME discipline, extended to the map stage):
- the map consumes S6's Ĥ — the parametric estimate from
  ``channel_estimate_model`` (the H(f, t) block the plan names);
- axes are METRES and HERTZ — never raw bins (rescue guide R2);
- the Doppler read off the map's peak must agree with the S6 oracle fd_hz
  (the p.29 law carried one stage further: the map carries Doppler where
  the law put it, it does not re-derive it);
- windows are mandatory on BOTH axes (the plan's "جهّز windowing" task);
- the CPI trade-off (50/100/200 ms) is measured, not asserted — the
  smearing numbers go into the report S8 inherits.
"""

from echoeye.dsp.channel_est import (
    channel_estimate_model,
    delay_from_phase_slope,
    demod_rows,
    doppler_from_phase,
    estimate_channel_pilots,
    fit_channel_model,
    nmse_aligned_db,
    nmse_db,
    oracle_channel,
    phase_align_gain,
    pilot_frequencies,
)
from echoeye.dsp.range_doppler import (
    C_MPS,
    RangeDopplerMap,
    apply_window_2d,
    doppler_axis,
    doppler_to_velocity,
    hann_window,
    measure_smearing,
    oracle_range_doppler,
    range_axis,
    range_doppler_map,
)
from echoeye.dsp.rd_report import write_s7_metrics
from echoeye.dsp.record import load_iq_level
from echoeye.dsp.report import write_s6_metrics
from echoeye.dsp.sync import correct_cfo, correct_sfo, sync_record, timing_delay_samples

__all__ = (
    # S6 — sync & channel estimation
    "correct_cfo",
    "correct_sfo",
    "sync_record",
    "timing_delay_samples",
    "load_iq_level",
    "demod_rows",
    "pilot_frequencies",
    "estimate_channel_pilots",
    "oracle_channel",
    "fit_channel_model",
    "channel_estimate_model",
    "nmse_db",
    "phase_align_gain",
    "nmse_aligned_db",
    "delay_from_phase_slope",
    "doppler_from_phase",
    "write_s6_metrics",
    # S7 — range-Doppler
    "C_MPS",
    "RangeDopplerMap",
    "range_axis",
    "doppler_axis",
    "doppler_to_velocity",
    "hann_window",
    "apply_window_2d",
    "range_doppler_map",
    "oracle_range_doppler",
    "measure_smearing",
    "write_s7_metrics",
)
