"""S6 acceptance tests — DSP: synchronization & channel estimation.

Oracle philosophy (S2/S4/S5 style): the answer key (τ, α, φ, f_D) is read
ONLY here, in the tests, to rebuild the oracle channel and judge the
wire-side estimators — the ``echoeye.dsp`` package itself never touches it.

Covered (plan S6 gates — PLAN_COMPLETE p.5 DoD table + p.13 role sheet):
- THE PLAN DoD GATE: ``NMSE < 0.01 on L0`` — passes via the parametric
  fit (−49 dB), while the snapshot-LS baseline carries the MEASURED
  physics floor NMSE = 1/SNR_pilot (−19.0 dB — the gate is unreachable
  by ANY single-snapshot estimator; the test pins that law)
- the plan's timing equation: n̂₀ = argmax|Σ r·s*| sub-sample vs the key
- inverse math: correct_cfo / correct_sfo are the EXACT inverses of the S5
  hardware operators (round trips with φ0 passed explicitly)
- sync on the live record: residuals measured with S5's OWN estimators
  (CFO < 5 Hz, SFO < 0.005 ppm) — apples-to-apples, never self-judged
- plan law p.29 MEASURED: the DC-pilot Doppler slope reads f_D + Δf before
  correction and f_D after — the bias is computed, not asserted
- channel estimation: loopback Ĥ ≡ oracle Ĥ (mathematical identity) and
  NMSE vs oracle: L0 ≤ −15 dB · L1 ≤ −10 dB · L2-after-sync ≤ −10 dB
- the failure mode documented by measurement: L2 WITHOUT sync fails the
  gate (≈ 0 dB) — a time-VARYING phase error cannot be absorbed by the
  one aligned scalar (the documented φ0 nuisance)
- τ̂ from the pilot phase slope matches the stored τ well inside a range
  bin · the stored correction keys match the plan equations · the SRS
  pilot geometry (1632 pilots, DC occupied, comb-2) pinned as contract
- the S6→S7 quality-report contract (s6_metrics.json required keys)
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from echoeye.channel.synthesis import synth_echo_row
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
    pilot_frequencies,
)
from echoeye.dsp.record import load_iq_level
from echoeye.dsp.report import write_s6_metrics
from echoeye.dsp.sync import correct_cfo, correct_sfo, sync_record, timing_delay_samples
from echoeye.realism.config import load_realism
from echoeye.realism.hardware import apply_cfo, apply_sfo, estimate_cfo_hz, estimate_sfo_ppm
from echoeye.realism.pipeline import run_s5_pipeline
from echoeye.realism.writer import (
    DEFAULT_NR_CONFIG_PATH,
    DEFAULT_OUTPUT_DIR,
    sha256_file,
)

N_ROWS = 600                      # CPI-sized slice keeps the suite fast (S5 pattern)
CPI_ROWS = 200                    # the documented slow-time window (0.2 s)


# ---------------------------------------------------------------------------
# Shared fixtures — one ladder run, one record load, the S3 beacon
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def nr() -> dict:
    return yaml.safe_load(DEFAULT_NR_CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def realism() -> dict:
    scene = pytest.importorskip("echoeye.config").load_scene()
    return load_realism(scenario_id=scene["scenario_id"])


@pytest.fixture(scope="module")
def beacon() -> np.ndarray:
    grid = np.load(DEFAULT_OUTPUT_DIR / "srs_grid.npy")
    sym = int(yaml.safe_load(DEFAULT_NR_CONFIG_PATH.read_text(encoding="utf-8"))["srs"]["symbol_index"])
    return grid[sym].astype(np.complex128)


@pytest.fixture(scope="module")
def beacon_time(beacon) -> np.ndarray:
    """The TIME-domain beacon — what delay estimators correlate against
    (exactly how pipeline.py builds it from the centered grid)."""
    return np.fft.ifft(np.fft.ifftshift(beacon)) * np.sqrt(beacon.size)


@pytest.fixture(scope="module")
def pilots() -> np.ndarray:
    pos = np.load(DEFAULT_OUTPUT_DIR / "srs_pilot_positions.npy")
    return np.unique(pos[:, 1].astype(int))


@pytest.fixture(scope="module")
def f_pilots(beacon, pilots, nr) -> np.ndarray:
    return pilot_frequencies(pilots, beacon.size, float(nr["scs_khz"]))


@pytest.fixture(scope="module")
def s5(tmp_path_factory) -> dict:
    """One shared ladder run over a 600-row slice of the live S4 record."""
    return run_s5_pipeline(n_rows=N_ROWS, output_dir=tmp_path_factory.mktemp("s6"),
                           iq_path=DEFAULT_OUTPUT_DIR / "iq.h5")


@pytest.fixture(scope="module")
def parent() -> dict:
    """L0 — the first N_ROWS rows of the S4 parent record."""
    return load_iq_level(DEFAULT_OUTPUT_DIR / "iq.h5", n_rows=N_ROWS)


@pytest.fixture(scope="module")
def l1(s5) -> dict:
    return load_iq_level(Path(s5["files"]["L1"]["path"]))


@pytest.fixture(scope="module")
def l2(s5) -> dict:
    return load_iq_level(Path(s5["files"]["L2"]["path"]))


@pytest.fixture(scope="module")
def synced_l2(l2, nr) -> np.ndarray:
    """The S6 sync pass on the L2 slice — stored keys ONLY, φ̂0 = 0."""
    return sync_record(l2["echo"], l2["t_sec"], l2["cfo_applied_hz"],
                       l2["sfo_drift_samples"], float(nr["fs_hz"]))


# ---------------------------------------------------------------------------
# Inverse math — the exact S5 round trips
# ---------------------------------------------------------------------------

def test_correct_cfo_is_exact_inverse_of_apply_cfo():
    """apply_cfo(Δf, φ0) → correct_cfo(Δf, φ0) returns the original record."""
    rng = np.random.default_rng(42)
    rows = rng.standard_normal((8, 256)) + 1j * rng.standard_normal((8, 256))
    t = np.arange(8) * 1e-3
    impaired = apply_cfo(rows, t, -300.0, 122.88e6, phase0_rad=0.3)
    fixed = correct_cfo(impaired, t, -300.0, 122.88e6, phase0_rad=0.3)
    assert np.allclose(fixed, rows, atol=1e-9)


def test_correct_sfo_is_exact_inverse_of_apply_sfo():
    """apply_sfo(ε) → correct_sfo(ε·t·fs) returns the original record."""
    rng = np.random.default_rng(7)
    rows = rng.standard_normal((8, 256)) + 1j * rng.standard_normal((8, 256))
    t = np.arange(8) * 1e-3
    eps, fs = 0.05e-6, 122.88e6
    impaired = apply_sfo(rows, t, eps, fs)
    fixed = correct_sfo(impaired, eps * t * fs)
    assert np.allclose(fixed, rows, atol=1e-9)


def test_sync_record_reverses_the_full_s5_clock_chain():
    """S5 order IQ→CFO→SFO ⇒ S6 order SFO⁻¹→CFO⁻¹ — the composed inverse.

    The chain is built EXACTLY as the S5 pipeline applies it (CFO first,
    SFO last) — the inverse peels back-to-front; the reverse construction
    would not commute and would leave a residual fast-time ramp.
    """
    rng = np.random.default_rng(11)
    rows = rng.standard_normal((6, 128)) + 1j * rng.standard_normal((6, 128))
    t = np.arange(6) * 1e-3
    eps, fs, df, phi0 = 0.05e-6, 122.88e6, -300.0, 0.3
    impaired = apply_sfo(apply_cfo(rows, t, df, fs, phase0_rad=phi0), t, eps, fs)
    fixed = sync_record(impaired, t, df, eps * t * fs, fs, phase0_rad=phi0)
    assert np.allclose(fixed, rows, atol=1e-9)


def test_sync_is_identity_at_zero_impairments():
    """Δf = 0 and δ = 0 leave the record untouched — bit-for-bit."""
    rng = np.random.default_rng(3)
    rows = rng.standard_normal((5, 64)) + 1j * rng.standard_normal((5, 64))
    t = np.arange(5) * 1e-3
    out = sync_record(rows, t, 0.0, np.zeros_like(t), 122.88e6)
    assert np.array_equal(out, rows)


# ---------------------------------------------------------------------------
# The correction keys themselves — oracle recompute of the stored datasets
# ---------------------------------------------------------------------------

def test_l2_stored_keys_match_the_plan_equations(l2, realism, nr):
    """cfo_applied_hz = Δf config · sfo_drift_samples = ε·t_m·fs (recomputed)."""
    df_cfg = float(realism["cfo"]["delta_f_hz"])
    assert np.all(l2["cfo_applied_hz"] == df_cfg)
    eps = float(realism["sfo"]["eps_ppm"]) * 1e-6
    expected = eps * l2["t_sec"] * float(nr["fs_hz"])
    assert np.allclose(l2["sfo_drift_samples"], expected, atol=1e-9)


# ---------------------------------------------------------------------------
# Sync quality on the live record — S5's own estimators judge the residual
# ---------------------------------------------------------------------------

def test_l2_sync_residual_cfo_below_gate(l2, synced_l2, nr):
    """Residual CFO measured with S5's estimator: < 5 Hz after sync."""
    fs = float(nr["fs_hz"])
    w = slice(0, CPI_ROWS)
    before = estimate_cfo_hz(l2["echo"][w], l2["t_sec"][w], l2["fd_hz"][w])
    after = estimate_cfo_hz(synced_l2[w], l2["t_sec"][w], l2["fd_hz"][w])
    assert abs(before + 300.0) < 10.0        # sanity: the estimator SEES the config CFO
    assert abs(after) < 5.0                  # the actual S6 gate


def test_l2_sync_residual_sfo_below_gate(l2, synced_l2, nr, beacon_time):
    """Residual SFO measured with S5's estimator: < 0.005 ppm after sync."""
    fs = float(nr["fs_hz"])
    before = estimate_sfo_ppm(l2["echo"], l2["t_sec"], beacon_time, l2["tau_s"], fs)
    after = estimate_sfo_ppm(synced_l2, l2["t_sec"], beacon_time, l2["tau_s"], fs)
    assert abs(before - 0.05) < 0.01         # sanity (S5 measured 0.049986)
    assert abs(after) < 0.005                # the actual S6 gate


# ---------------------------------------------------------------------------
# Plan law p.29 — measured, not asserted: CFO before ANY Doppler derivation
# ---------------------------------------------------------------------------

def test_doppler_slope_biased_by_cfo_before_correction(l2, synced_l2, beacon, pilots, f_pilots, nr):
    """DC-pilot phase slope: f_D + Δf before sync · f_D after sync."""
    dc_bin = int(pilots[np.argmin(np.abs(f_pilots))])
    assert abs(f_pilots[np.argmin(np.abs(f_pilots))]) < 1e-6   # comb-2 offset 0 → DC IS a pilot
    w = slice(0, CPI_ROWS)
    fd_key = float(np.median(l2["fd_hz"][w]))
    df_cfg = float(l2["cfo_applied_hz"][0])

    h_pre = demod_rows(l2["echo"][w])[:, dc_bin] / beacon[dc_bin]
    fd_pre = doppler_from_phase(h_pre, l2["t_sec"][w])
    assert abs(fd_pre - (fd_key + df_cfg)) < 5.0               # the documented bias

    h_post = demod_rows(synced_l2[w])[:, dc_bin] / beacon[dc_bin]
    fd_post = doppler_from_phase(h_post, l2["t_sec"][w])
    assert abs(fd_post - fd_key) < 5.0                         # the law satisfied


# ---------------------------------------------------------------------------
# Channel estimation — loopback identity and the NMSE gates
# ---------------------------------------------------------------------------

def test_channel_estimation_loopback_is_the_oracle_itself(beacon, pilots, nr):
    """synth_echo_row(τ, α, φ) → Ĥ_est ≡ Ĥ_oracle (the estimator's exact model)."""
    tau, mag, phase = 1.7e-6, 0.37, 1.1
    row = synth_echo_row(beacon, tau, mag, phase, float(nr["scs_khz"]))
    h_est = estimate_channel_pilots(row[None, :], beacon, pilots)[0]
    h_or = oracle_channel(np.array([tau]), np.array([mag]), np.array([phase]),
                          pilots, beacon.size, float(nr["scs_khz"]))[0]
    assert np.allclose(h_est, h_or, atol=1e-9)


def test_nmse_law_and_alignment_properties():
    """NMSE = 10log10(P_err/P_ref) · alignment absorbs ONLY the constant."""
    rng = np.random.default_rng(0)
    ref = rng.standard_normal(1000) + 1j * rng.standard_normal(1000)
    assert nmse_db(ref, ref) == float("-inf")
    noise = 0.1 * (rng.standard_normal(1000) + 1j * rng.standard_normal(1000))
    expected = 10.0 * np.log10(float(np.mean(np.abs(noise) ** 2)) / float(np.mean(np.abs(ref) ** 2)))
    assert nmse_db(ref + noise, ref) == pytest.approx(expected, abs=0.1)
    # a constant phase rotation is fully absorbed by the aligned scalar…
    # (the LS fit c leaves only float-rounding dust — deep below any gate)
    assert nmse_aligned_db(1j * ref, ref) < -200.0
    # …but a time-varying rotation is NOT (the no-sync failure mode below).
    t = np.arange(1000) * 1e-3
    rotating = np.exp(1j * 2.0 * np.pi * 300.0 * t) * ref
    assert nmse_aligned_db(rotating, ref) > -5.0


def test_l0_nmse_vs_oracle_below_gate(parent, beacon, pilots, nr):
    """L0 clean parent: SNR ≈ 19 dB → NMSE ≈ −19 dB · gate ≤ −15 dB."""
    h_est = estimate_channel_pilots(parent["echo"], beacon, pilots)
    h_or = oracle_channel(parent["tau_s"], parent["alpha_mag"],
                          parent["alpha_phase_rad"], pilots, beacon.size, float(nr["scs_khz"]))
    assert nmse_aligned_db(h_est, h_or) <= -15.0


def test_l1_nmse_vs_oracle_below_gate(l1, beacon, pilots, nr):
    """L1 after the front end: SNR ≈ 14 dB → NMSE ≈ −14 dB · gate ≤ −10 dB."""
    h_est = estimate_channel_pilots(l1["echo"], beacon, pilots)
    h_or = oracle_channel(l1["tau_s"], l1["alpha_mag"],
                          l1["alpha_phase_rad"], pilots, beacon.size, float(nr["scs_khz"]))
    assert nmse_aligned_db(h_est, h_or) <= -10.0


def test_nmse_degrades_by_the_noise_figure_from_l0_to_l1(parent, l1, beacon, pilots, nr, realism):
    """The NF must SHOW in the estimate: NMSE_L1 − NMSE_L0 ≈ NF (±3 dB)."""
    h_or_l0 = oracle_channel(parent["tau_s"], parent["alpha_mag"],
                             parent["alpha_phase_rad"], pilots, beacon.size, float(nr["scs_khz"]))
    h_or_l1 = oracle_channel(l1["tau_s"], l1["alpha_mag"],
                             l1["alpha_phase_rad"], pilots, beacon.size, float(nr["scs_khz"]))
    n_l0 = nmse_aligned_db(estimate_channel_pilots(parent["echo"], beacon, pilots), h_or_l0)
    n_l1 = nmse_aligned_db(estimate_channel_pilots(l1["echo"], beacon, pilots), h_or_l1)
    nf = float(realism["thermal"]["noise_figure_db"])
    assert (n_l1 - n_l0) == pytest.approx(nf, abs=3.0)


def test_l2_after_sync_nmse_below_gate(l2, synced_l2, beacon, pilots, nr):
    """Synced L2 ≈ L1 (clock errors rotate/delay, no power change) · ≤ −10 dB."""
    h_est = estimate_channel_pilots(synced_l2, beacon, pilots)
    h_or = oracle_channel(l2["tau_s"], l2["alpha_mag"],
                          l2["alpha_phase_rad"], pilots, beacon.size, float(nr["scs_khz"]))
    assert nmse_aligned_db(h_est, h_or) <= -10.0


def test_l2_without_sync_fails_the_nmse_gate(l2, beacon, pilots, nr):
    """THE documented failure mode: un-corrected L2 decorrelates (~0 dB).

    The plan law p.29 measured from the other side — this is why the sync
    pass MUST precede channel estimation, and why HANDOVER_S5 §5 warned S6.
    """
    h_est = estimate_channel_pilots(l2["echo"], beacon, pilots)
    h_or = oracle_channel(l2["tau_s"], l2["alpha_mag"],
                          l2["alpha_phase_rad"], pilots, beacon.size, float(nr["scs_khz"]))
    assert nmse_aligned_db(h_est, h_or) > -5.0


# ---------------------------------------------------------------------------
# The delay-domain view — τ̂ from the pilot phase slope
# ---------------------------------------------------------------------------

def test_delay_from_phase_slope_matches_the_stored_tau(parent, beacon, pilots, f_pilots):
    """τ̂ vs the answer key: median error well inside half a range bin."""
    h_est = estimate_channel_pilots(parent["echo"], beacon, pilots)
    tau_hat = delay_from_phase_slope(h_est, f_pilots)
    err = np.abs(tau_hat - parent["tau_s"])
    assert float(np.median(err)) < 0.005e-6       # bin resolution 1/BW ≈ 10.2 ns


# ---------------------------------------------------------------------------
# The plan's timing equation and DoD gate (PLAN_COMPLETE p.5 / p.13)
# ---------------------------------------------------------------------------

def test_timing_delay_samples_matches_the_stored_tau(parent, beacon_time, nr):
    """timing n̂₀ = argmax|Σ r·s*| — the plan's equation, vs the answer key.

    The stored τ maps to samples via τ·fs on the circular branch; the
    matched-filter peak (parabolically refined) must agree SUB-SAMPLE —
    this estimator is the coarse ACQUISITION (~0.05 sample at 19 dB SNR);
    the fine estimate is the pilot phase-slope τ̂ (0.0009 samples, tested
    above in the delay-domain block).
    """
    n_fft = int(nr["n_fft"])
    est = timing_delay_samples(parent["echo"], beacon_time)
    key = np.mod(parent["tau_s"] * float(nr["fs_hz"]), n_fft)
    err = np.abs(np.mod(est - key + n_fft / 2.0, n_fft) - n_fft / 2.0)
    assert float(np.median(err)) < 0.1            # sub-sample agreement


def test_timing_zero_delay_locks_on_zero(beacon_time):
    """A pristine beacon row correlates exactly at sample 0."""
    est = timing_delay_samples(beacon_time[None, :], beacon_time)
    assert abs(est[0] % beacon_time.size) < 1e-6


def test_phase_align_gain_absorbs_exactly_one_constant():
    """c = ⟨est,ref⟩/‖ref‖² recovers a constant gain+phase EXACTLY — and a
    time-varying rotation is NOT a constant (|c| collapses), which is why
    the un-corrected L2 cannot be rescued by alignment alone."""
    from echoeye.dsp.channel_est import phase_align_gain

    rng = np.random.default_rng(9)
    ref = rng.standard_normal(500) + 1j * rng.standard_normal(500)
    c0 = 0.7 * np.exp(1j * 1.234)                 # gain AND phase nuisance
    assert phase_align_gain(c0 * ref, ref) == pytest.approx(c0, abs=1e-12)
    t = np.arange(500) * 1e-3
    rotating = np.exp(1j * 2.0 * np.pi * 300.0 * t) * ref
    assert abs(phase_align_gain(rotating, ref)) < 0.1


def test_snapshot_ls_nmse_floor_is_1_over_snr(parent, beacon, pilots, nr):
    """PHYSICS LAW, measured: snapshot-LS NMSE = 1/SNR_pilot on L0.

    The floor follows the PILOT-BIN SNR measured from the record itself
    (S5's estimator — 18.99 dB here, NOT the scene's per-sample 15 dB
    config: the FFT bins carry the processing gain). This is why the
    plan's DoD gate (NMSE < 0.01 = −20 dB) is UNREACHABLE by any
    single-snapshot estimator — and why the parametric fit exists.
    """
    from echoeye.realism.metrics import estimate_snr_db, subcarrier_masks

    pos = np.load(DEFAULT_OUTPUT_DIR / "srs_pilot_positions.npy")
    _p, empty_inband = subcarrier_masks(pos, beacon.size, int(nr["srs"]["symbol_index"]))
    snr_pilot_db = estimate_snr_db(parent["echo"], pilots, empty_inband)
    h_est = estimate_channel_pilots(parent["echo"], beacon, pilots)
    h_or = oracle_channel(parent["tau_s"], parent["alpha_mag"],
                          parent["alpha_phase_rad"], pilots, beacon.size, float(nr["scs_khz"]))
    got = nmse_aligned_db(h_est, h_or)
    assert got == pytest.approx(-snr_pilot_db, abs=1.5)
    assert got > -20.0                            # the gate LS cannot pass


def test_model_fit_nmse_l0_below_the_plan_gate(parent, beacon, pilots, nr):
    """THE PLAN DoD GATE: NMSE < 0.01 (linear) on L0 via the parametric fit."""
    h_model, _alpha, _tau = channel_estimate_model(
        parent["echo"], beacon, pilots, beacon.size, float(nr["scs_khz"]))
    h_or = oracle_channel(parent["tau_s"], parent["alpha_mag"],
                          parent["alpha_phase_rad"], pilots, beacon.size, float(nr["scs_khz"]))
    assert nmse_aligned_db(h_model, h_or) < 10.0 * np.log10(0.01)


def test_model_fit_nmse_l1_and_synced_l2_below_the_plan_gate(
    l1, l2, synced_l2, beacon, pilots, nr
):
    """The gate holds across the realism ladder (L1 · L2-after-sync)."""
    h_or_l1 = oracle_channel(l1["tau_s"], l1["alpha_mag"],
                             l1["alpha_phase_rad"], pilots, beacon.size, float(nr["scs_khz"]))
    h_model_l1, _a, _t = channel_estimate_model(
        l1["echo"], beacon, pilots, beacon.size, float(nr["scs_khz"]))
    assert nmse_aligned_db(h_model_l1, h_or_l1) < 10.0 * np.log10(0.01)

    h_or_l2 = oracle_channel(l2["tau_s"], l2["alpha_mag"],
                             l2["alpha_phase_rad"], pilots, beacon.size, float(nr["scs_khz"]))
    h_model_l2, _a2, _t2 = channel_estimate_model(
        synced_l2, beacon, pilots, beacon.size, float(nr["scs_khz"]))
    assert nmse_aligned_db(h_model_l2, h_or_l2) < 10.0 * np.log10(0.01)


def test_model_fit_beats_the_snapshot_ls(parent, beacon, pilots, nr):
    """The fit integrates pilot noise coherently — strictly below LS."""
    h_ls = estimate_channel_pilots(parent["echo"], beacon, pilots)
    h_model, _a, _t = channel_estimate_model(
        parent["echo"], beacon, pilots, beacon.size, float(nr["scs_khz"]))
    h_or = oracle_channel(parent["tau_s"], parent["alpha_mag"],
                          parent["alpha_phase_rad"], pilots, beacon.size, float(nr["scs_khz"]))
    assert nmse_aligned_db(h_model, h_or) < nmse_aligned_db(h_ls, h_or) - 20.0


def test_model_fit_on_noiseless_loopback_is_the_oracle(beacon, pilots, nr):
    """No noise → the parametric fit recovers (α, τ) exactly → NMSE −inf."""
    tau, mag, phase = 0.83e-6, 0.51, -0.7
    row = synth_echo_row(beacon, tau, mag, phase, float(nr["scs_khz"]))
    h_model, alpha_hat, tau_hat = channel_estimate_model(
        row[None, :], beacon, pilots, beacon.size, float(nr["scs_khz"]))
    h_or = oracle_channel(np.array([tau]), np.array([mag]), np.array([phase]),
                          pilots, beacon.size, float(nr["scs_khz"]))
    assert abs(alpha_hat[0] - mag * np.exp(1j * phase)) < 1e-9
    assert abs(float(tau_hat[0]) - tau) < 1e-12
    assert nmse_db(h_model, h_or) < -200.0


# ---------------------------------------------------------------------------
# The S6→S7 quality-report contract (plan p.28 handover row)
# ---------------------------------------------------------------------------

def test_s6_metrics_report_contract(tmp_path):
    """The report enforces the plan's gates structure — missing keys fail."""
    from echoeye.dsp.report import TOOL_VERSION

    with pytest.raises(ValueError, match="required keys"):
        write_s6_metrics({"stage": "S6-dsp"}, output_dir=tmp_path)
    summary = {
        "stage": "S6-dsp", "scenario_id": "S-0001", "mode": "const_v", "seed": 42,
        "gates": {"plan_nmse_l0_below_0p01": True},
        "nmse": {"L0": {"ls_aligned_db": -19.0, "model_aligned_db": -50.0}},
    }
    path = write_s6_metrics(summary, output_dir=tmp_path)
    import json

    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["tool_version"] == TOOL_VERSION
    assert body["nmse"]["L0"]["model_aligned_db"] == pytest.approx(-50.0)


# ---------------------------------------------------------------------------
# Contracts — the numerology the user locked, the loader, the SRS geometry
# ---------------------------------------------------------------------------

def test_s6_numerology_contract(nr):
    """fs = 122.88 MHz · N_FFT = 4096 · CP = 288 · SCS = 30 kHz · SRS sym 13."""
    assert float(nr["fs_hz"]) == 122.88e6
    assert int(nr["n_fft"]) == 4096
    assert int(nr["cp_normal_samples"]) == 288
    assert float(nr["scs_khz"]) == 30.0
    srs = nr["srs"]
    assert int(srs["symbol_index"]) == 13
    assert int(srs["comb"]) == 2
    assert int(srs["pilot_count"]) == 1632


def test_srs_pilot_geometry(beacon, pilots):
    """1632 unit-modulus pilots and the DC subcarrier IS one (comb offset 0)."""
    assert pilots.size == 1632
    assert 2048 in set(pilots.tolist())
    assert np.all(np.abs(beacon[pilots]) == pytest.approx(1.0))


def test_record_loader_surfaces_the_s6_contract(l2, nr):
    """load_iq_level exposes the attrs and datasets the DSP stages key on."""
    assert l2["fs_hz"] == pytest.approx(float(nr["fs_hz"]))
    assert l2["n_fft"] == int(nr["n_fft"])
    assert l2["beacon_symbol"] == int(nr["srs"]["symbol_index"])
    assert {"cfo_applied_hz", "sfo_drift_samples"} <= set(l2.keys())
    assert l2["echo"].shape[0] == l2["t_sec"].size == N_ROWS


def test_record_loader_missing_file_guides_regeneration(tmp_path):
    """A missing record fails loudly and points at the regeneration path."""
    with pytest.raises(FileNotFoundError, match="HANDOVER_S5"):
        load_iq_level(tmp_path / "nope.h5")


# ---------------------------------------------------------------------------
# The S1→S6 chain — every handover link verified, not narrated
# ---------------------------------------------------------------------------

def test_s1_to_s6_provenance_chain(s5, l2, nr):
    """THE CHAIN, link by link: S1 scene → S3 numerology → S4 parent →
    S5 level file (SEC-1 lineage) → S6 (the keys S6 corrects with)."""
    scene = pytest.importorskip("echoeye.config").load_scene()
    # S1 — the seed and scenario EVERY stage inherits
    assert int(l2["seed"]) == int(scene["seed"])
    assert l2["scenario_id"] == scene["scenario_id"]
    # S3 — the numerology the DSP math is keyed on (user-locked constants)
    assert int(l2["n_fft"]) == int(nr["n_fft"]) == 4096
    assert float(l2["fs_hz"]) == float(nr["fs_hz"]) == 122.88e6
    # S4 → S5 — the SEC-1 provenance chain inside the level file
    parent_path = DEFAULT_OUTPUT_DIR / "iq.h5"
    with h5py.File(parent_path, "r") as h5:
        parent_capture = str(h5.attrs["capture_id"])
    with h5py.File(l2["path"], "r") as h5:
        assert str(h5.attrs["sha256_parent_iq"]) == sha256_file(parent_path)
        assert str(h5.attrs["parent_capture_id"]) == parent_capture
    # the level capture_id IS the lineage hash of (parent, level, seed)
    expected = hashlib.sha256(
        f"{parent_capture}|L2|{int(scene['seed'])}".encode()).hexdigest()[:16]
    assert l2["capture_id"] == expected


def test_s2_trajectory_grid_feeds_the_record(parent):
    """S2 link: the record's time grid IS the trajectory's 1 ms grid."""
    pd = pytest.importorskip("pandas")
    traj = pd.read_parquet(DEFAULT_OUTPUT_DIR / "trajectory_const_v.parquet")
    times = np.unique(traj["t_sec"].to_numpy())[: parent["t_sec"].size]
    assert times.size == parent["t_sec"].size
    assert np.allclose(times, parent["t_sec"], atol=1e-9)


# ---------------------------------------------------------------------------
# Input guards — the loud-failure discipline of every earlier stage
# ---------------------------------------------------------------------------

def test_correct_cfo_with_a_row_varying_cfo_vector():
    """The per-row Δf contract is general: a VARYING vector round-trips too."""
    rng = np.random.default_rng(5)
    rows = rng.standard_normal((6, 128)) + 1j * rng.standard_normal((6, 128))
    t = np.arange(6) * 1e-3
    fs, n = 122.88e6, 128
    df = np.linspace(-300.0, -50.0, 6)
    impaired = rows * np.exp(1j * (2.0 * np.pi * df[:, None] * t[:, None]
                                   + 2.0 * np.pi * np.outer(df, np.arange(n) / fs)))
    fixed = correct_cfo(impaired, t, df, fs)
    assert np.allclose(fixed, rows, atol=1e-9)


def test_pilot_estimate_rejects_empty_beacon_bins(beacon):
    """Dividing by an empty pilot bin must fail loudly (the plan's warning
    against dividing by unknown symbols — here: never divide by zero)."""
    with pytest.raises(ValueError, match="empty"):
        estimate_channel_pilots(beacon[None, :], beacon, np.array([0, 2]))


def test_nmse_and_doppler_input_guards():
    """Shape mismatches and sparse windows fail loudly, never silently."""
    with pytest.raises(ValueError, match="shape"):
        nmse_db(np.ones(4, dtype=complex), np.ones(5, dtype=complex))
    with pytest.raises(ValueError, match="dense"):
        doppler_from_phase(np.ones(2, dtype=complex), np.arange(2) * 1e-3)
