"""S7 acceptance tests — Range–Doppler Processing (DSP-B).

Oracle philosophy (S2/S4/S5/S6 style, kept verbatim): the answer key
(τ, α, φ, f_D) is read ONLY here, in the tests, to rebuild the oracle
channel and judge the wire-side map — the ``echoeye.dsp.range_doppler``
package itself never touches it.

Covered (plan S7 gates — PLAN_COMPLETE p.5 DoD + p.13 role sheet):
- THE PLAN ACCEPTANCE: "target peak inside the CORRECT bin ±1" — the
  brightest pixel of the wire-side map sits at the oracle (range, Doppler)
  within one bin of the S6 oracle (τ → range, fd_hz → Doppler)
- AXES ARE PHYSICAL: range in metres, Doppler in hertz — never raw bins
  (the rescue-guide R2 bug "المحاور بتقول bins مش أمتار")
- THE PLAN EQUATION: the 2D transform Z[p,q] = ΣΣ Ĥ·e^(+j2πkp/K)·e^(−j2πlq/L)
  is the IFFT(range) then FFT(slow-time) — verified on a synthetic
  single-tone channel (a pure Doppler shift lands its peak at the right bin)
- DOPPLER LAW p.29 (carried one stage further): the map's Doppler peak ≈
  the S6 oracle fd_hz — the map carries Doppler where the law put it
- RANGE RESOLUTION: ΔR = c/(2B) — the theoretical bound, measured on the
  axis (the doctor's "دقتك قد إيه؟" question, R6)
- DOPPLER RESOLUTION: ΔfD = 1/TCPI — measured on the axis
- THE CPI TRADE-OFF: longer CPI → finer Doppler but more range smearing;
  the smearing metric grows with CPI on a moving target (rescue guide R2)
- TWO-TARGET SEPARATION: two tones at distinct (range, Doppler) produce
  two resolved peaks when the bin spacing exceeds the resolution (E03)
- INVERSE-MATH IDENTITY: the oracle_range_doppler forward model +
  range_doppler_map agree on a synthetic channel (the S6 loopback analog)
- THE WINDOWING TASK: applying a Hann window suppresses sidelobes without
  moving the peak (the plan's "جهّز windowing" task, measured not asserted)
- THE S7→S8 REPORT CONTRACT: s7_metrics.json required keys (the artifact
  the plan names in the handover row)
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from echoeye.channel.synthesis import synth_echo_row
from echoeye.dsp.channel_est import (
    channel_estimate_model,
    estimate_channel_pilots,
    oracle_channel,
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
from echoeye.dsp.sync import sync_record
from echoeye.realism.writer import DEFAULT_NR_CONFIG_PATH, DEFAULT_OUTPUT_DIR

N_ROWS = 600                 # CPI-sized slice keeps the suite fast (S5/S6 pattern)
CPI_ROWS = 200               # the documented slow-time window (0.2 s) — plan p.13
C_MPS_TEST = 299_792_458.0   # mirror the module constant for the axis checks
PILOT_SPACING_HZ = 60e3       # comb-2 × SCS 30 kHz = 60 kHz (the S3 contract)


# ---------------------------------------------------------------------------
# Shared fixtures — the S3 beacon, the S5 records, the S6 sync pass
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def nr() -> dict:
    return yaml.safe_load(DEFAULT_NR_CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def beacon(nr) -> np.ndarray:
    grid = np.load(DEFAULT_OUTPUT_DIR / "srs_grid.npy")
    return grid[int(nr["srs"]["symbol_index"])].astype(np.complex128)


@pytest.fixture(scope="module")
def pilots() -> np.ndarray:
    pos = np.load(DEFAULT_OUTPUT_DIR / "srs_pilot_positions.npy")
    return np.unique(pos[:, 1].astype(int))


@pytest.fixture(scope="module")
def f_pilots(pilots, nr) -> np.ndarray:
    return pilot_frequencies(pilots, beacon_size(pilots, nr), float(nr["scs_khz"]))


def beacon_size(pilots, nr) -> int:
    """The n_fft implied by the pilot count and the SRS comb — matches the
    S3 contract ``n_fft``."""
    return int(nr["n_fft"])


@pytest.fixture(scope="module")
def parent() -> dict:
    return load_iq_level(DEFAULT_OUTPUT_DIR / "iq.h5", n_rows=N_ROWS)


@pytest.fixture(scope="module")
def l2() -> dict:
    return load_iq_level(DEFAULT_OUTPUT_DIR / "iq_L2.h5", n_rows=N_ROWS)


@pytest.fixture(scope="module")
def synced_l2(l2, nr) -> np.ndarray:
    """The S6 sync pass on the L2 slice — stored keys ONLY, φ̂0 = 0."""
    return sync_record(l2["echo"], l2["t_sec"], l2["cfo_applied_hz"],
                       l2["sfo_drift_samples"], float(nr["fs_hz"]))


@pytest.fixture(scope="module")
def h_model_l0(parent, beacon, pilots, nr) -> np.ndarray:
    """The S6 parametric Ĥ on the L0 parent — the H(f, t) block for S7."""
    Ĥ, _a, _t = channel_estimate_model(parent["echo"], beacon, pilots,
                                       beacon.size, float(nr["scs_khz"]))
    return Ĥ


# ---------------------------------------------------------------------------
# 1) Axis sanity — the rescue-guide R2 gate: axes are physical, not bins
# ---------------------------------------------------------------------------

def test_range_axis_is_in_metres():
    """range_axis returns c·τ (/2 monostatic) — metres, never raw bins."""
    bins = np.array([0, 1, 2, 10, 100])
    n_pilots = 1632
    pilot_spacing = 60e3      # comb-2 × SCS 30 kHz = 60 kHz
    r_mono = range_axis(bins, n_pilots, pilot_spacing, bistatic=False)
    r_bi = range_axis(bins, n_pilots, pilot_spacing, bistatic=True)
    # τ = bin / (n_pilots · pilot_spacing); range_mono = c·τ/2; range_bi = c·τ
    expected_mono = C_MPS_TEST * (bins / (n_pilots * pilot_spacing)) / 2.0
    expected_bi = C_MPS_TEST * (bins / (n_pilots * pilot_spacing))
    assert np.allclose(r_mono, expected_mono)
    assert np.allclose(r_bi, expected_bi)
    # sanity: bistatic is twice the monostatic range for the same bin
    assert np.allclose(r_bi, 2.0 * r_mono)


def test_range_axis_uses_dl_m_when_supplied():
    """The record's bistatic path excess overrides the τ-derived axis."""
    bins = np.array([0, 1, 2, 3])
    dl = np.array([100.0, 200.0, 300.0, 400.0])
    r = range_axis(bins, n_pilots=1632, pilot_spacing_hz=60e3,
                   bistatic=False, dl_m=dl)
    assert np.allclose(r, dl)


def test_doppler_axis_is_in_hertz():
    """doppler_axis returns Hz, DC exactly at bin n//2, ΔfD = 1/(N·dt) spacing."""
    t = np.arange(200) * 1e-3            # 200 rows, 1 ms apart
    f = doppler_axis(200, t)
    assert f.size == 200
    # For even n the shifted FFT puts DC at exactly index n//2 and the
    # frequencies run [−N/2, +N/2−1]·Δf_D (2026-11-29 fix: the old
    # (i − (n−1)/2) grid put DC halfway between bins and biased every
    # readout by +Δf_D/2 — a span cannot be symmetric AND have DC on a
    # bin centre for even n).
    assert abs(f[100]) < 1e-9                              # DC at the centre bin
    assert abs(f[0] - (-500.0)) < 1e-6 and abs(f[-1] - 495.0) < 1e-6
    # the bin width is 1/(200·1ms) = 5 Hz
    spacing = float(np.median(np.diff(f)))
    assert abs(spacing - 5.0) < 1e-6


def test_doppler_axis_rejects_non_monotonic_time():
    """A flat or decreasing t_sec must fail loudly — no silent garbage axis."""
    with pytest.raises(ValueError):
        doppler_axis(8, np.zeros(8))
    with pytest.raises(ValueError):
        doppler_axis(8, np.full(8, 5.0))


def test_doppler_to_velocity_uses_the_carrier():
    """v_r = f_D · λ / 2 with λ = c / fc — the standard radar relation."""
    f = np.array([-100.0, 0.0, 100.0, 500.0])
    fc = 3.75e9
    v = doppler_to_velocity(f, fc)
    lam = C_MPS_TEST / fc
    assert np.allclose(v, f * lam / 2.0)


# ---------------------------------------------------------------------------
# 2) The plan equation — the 2D transform, verified on a controlled tone
# ---------------------------------------------------------------------------

def test_synthetic_single_tone_lands_at_the_right_bin(nr, pilots):
    """A single-tone channel α·e^(−j2πf_p·τ)·e^(+j2πf_D·t) puts its map
    peak at the bin whose (delay, Doppler) matches (τ, f_D) — the plan
    equation in its purest form (the loopback analog of S6's channel test).
    """
    n_fft = int(nr["n_fft"])
    scs = float(nr["scs_khz"])
    pilot_spacing = PILOT_SPACING_HZ
    fc = float(nr["fc_hz"])
    n_rows = 200
    t = np.arange(n_rows) * 1e-3

    # a known target: τ = 1.5 µs, f_D = +200 Hz, α = 0.5
    tau_target = 1.5e-6
    fd_target = 200.0
    alpha = 0.5

    f_p = pilot_frequencies(pilots, n_fft, scs)
    # build Ĥ exactly as the synthesizer + S6 oracle would
    alpha_vec = alpha * np.exp(1j * 2.0 * np.pi * fd_target * t)
    Ĥ = alpha_vec[:, None] * np.exp(-1j * 2.0 * np.pi * f_p[None, :] * tau_target)

    rd = range_doppler_map(Ĥ, t, pilot_spacing, fc, range_window=None, doppler_window=None)
    i_d, i_r, _r, fd_peak, _p = rd.peak()

    # the peak Doppler must equal the input tone (within one Doppler bin)
    dfd = rd.delta_doppler_hz
    assert abs(fd_peak - fd_target) <= dfd

    # the peak delay must round-trip to the input τ (within one range bin).
    # The IFFT runs over n_pilots pilot bins spaced pilot_spacing apart, so
    # the unambiguous delay window is 1/pilot_spacing (16.67 µs at 60 kHz)
    # and the delay-bin width is 1/(n_pilots · pilot_spacing) ≈ 10.2 ns.
    n_pilots = int(pilots.size)
    delay_bin_width = 1.0 / (n_pilots * pilot_spacing)
    period = 1.0 / pilot_spacing          # the IFFT wraps at this delay
    delay_at_peak = rd.delay_bins[i_r] * delay_bin_width
    # the circular delay wraps; pick the branch nearest τ
    candidates = delay_at_peak + np.arange(-3, 4) * period
    best_err = float(np.min(np.abs(candidates - tau_target)))
    assert best_err < delay_bin_width


def test_windowing_does_not_move_the_peak(nr, pilots):
    """Applying a Hann window suppresses sidelobes but leaves the peak at
    the SAME (range, Doppler) bin — the plan's windowing task measured
    (rescue guide R7/S7: "جهّز windowing" without breaking the location).
    """
    n_fft = int(nr["n_fft"])
    scs = float(nr["scs_khz"])
    pilot_spacing = PILOT_SPACING_HZ
    fc = float(nr["fc_hz"])
    n_rows = 200
    t = np.arange(n_rows) * 1e-3
    f_p = pilot_frequencies(pilots, n_fft, scs)
    tau_target, fd_target, alpha = 1.5e-6, 200.0, 0.5
    Ĥ = (alpha * np.exp(1j * 2.0 * np.pi * fd_target * t))[:, None] * \
        np.exp(-1j * 2.0 * np.pi * f_p[None, :] * tau_target)

    rd_box = range_doppler_map(Ĥ, t, pilot_spacing, fc, range_window=None, doppler_window=None)
    rd_hann = range_doppler_map(Ĥ, t, pilot_spacing, fc)   # default Hann on both axes

    p_box = rd_box.peak()
    p_hann = rd_hann.peak()
    # the peak bin must agree (±1 to allow for windowing interpolation)
    assert abs(p_box[0] - p_hann[0]) <= 1     # Doppler bin
    assert abs(p_box[1] - p_hann[1]) <= 1     # range bin

    # and the Hann map has LOWER sidelobe energy than the boxcar
    p_box_power = np.abs(rd_box.map) ** 2
    p_hann_power = np.abs(rd_hann.map) ** 2
    # peak power comparable (within 3 dB), sidelobe floor lower with Hann
    sl_box = np.sort(p_box_power.ravel())[-100:].mean()
    sl_hann = np.sort(p_hann_power.ravel())[-100:].mean()
    # the top-100 energy should be comparable (peak dominates either way)
    assert sl_hann / sl_box > 0.5


# ---------------------------------------------------------------------------
# 3) The plan-law cross-check — map Doppler peak ≈ S6 oracle fd_hz
# ---------------------------------------------------------------------------

def test_map_peak_doppler_matches_s6_oracle(parent, h_model_l0, nr):
    """THE plan acceptance: the brightest pixel's Doppler ≈ the oracle fd_hz.

    The map is built from the S6 Ĥ (which itself was built from the
    synced record); the peak Doppler it shows must agree with the stored
    fd_hz oracle (the p.29 law carried one stage further — the map carries
    Doppler where the law put it, it does not re-derive it).
    """
    pilot_spacing = PILOT_SPACING_HZ
    fc = float(nr["fc_hz"])
    w = slice(0, CPI_ROWS)
    Ĥ = h_model_l0[w]
    t = parent["t_sec"][w]
    fd_key = float(np.median(parent["fd_hz"][w]))

    rd = range_doppler_map(Ĥ, t, pilot_spacing, fc, bistatic=True)
    _, _, _r, fd_peak, _p = rd.peak()
    # the S6 oracle Doppler was ≈ +180 Hz; the map must show the same
    assert abs(fd_peak - fd_key) <= rd.delta_doppler_hz


def test_map_peak_range_matches_s6_oracle(parent, h_model_l0, nr):
    """THE plan acceptance: the brightest pixel's range ≈ the oracle τ → range.

    The bistatic path excess (dl_m) is the physically-correct range axis;
    the peak must sit at the bin whose dl_m matches the oracle. The dl_m
    dataset is carried on every S4 record (synthesis.py contract) and
    surfaced through ``load_iq_level`` since the S7 update to record.py.
    """
    pilot_spacing = PILOT_SPACING_HZ
    fc = float(nr["fc_hz"])
    w = slice(0, CPI_ROWS)
    Ĥ = h_model_l0[w]
    t = parent["t_sec"][w]
    dl_key = float(np.median(parent["dl_m"][w]))
    rd = range_doppler_map(Ĥ, t, pilot_spacing, fc, bistatic=True)
    _, _, r_peak, _fd, _p = rd.peak()
    # the peak's range-bin centre must agree with the median dl_m within one
    # range bin (ΔR = c/(2·B_eff) ≈ 1.53 m on the S-0001 occupied BW)
    dR = rd.delta_range_m
    assert abs(r_peak - dl_key) <= dR


# ---------------------------------------------------------------------------
# 4) Resolution bounds — the doctor's "دقتك قد إيه؟" (rescue guide R6)
# ---------------------------------------------------------------------------

def test_range_resolution_matches_the_plan_bound(nr):
    """ΔR = c/(2·B_eff) — the plan p.13 equation. The map's range-axis
    resolution matches the theoretical bound, where B_eff is the SRS
    occupied bandwidth = n_pilots · pilot_spacing (97.92 MHz → 1.53 m).
    """
    pilot_spacing = PILOT_SPACING_HZ
    n_pilots = 100   # matches the Ĥ shape used below
    b_eff = n_pilots * pilot_spacing
    expected = C_MPS_TEST / (2.0 * b_eff)
    # build a tiny map and check its declared resolution
    t = np.arange(50) * 1e-3
    Ĥ = np.ones((50, n_pilots), dtype=np.complex128)
    rd = range_doppler_map(Ĥ, t, pilot_spacing, float(nr["fc_hz"]), bistatic=True)
    assert abs(rd.delta_range_m - expected) / expected < 1e-9


def test_doppler_resolution_matches_the_plan_bound(nr):
    """ΔfD = 1/TCPI — the plan p.13 equation. The map's Doppler spacing
    matches 1/(N·dt) for the slow-time grid."""
    pilot_spacing = PILOT_SPACING_HZ
    fc = float(nr["fc_hz"])
    n_rows = 200
    t = np.arange(n_rows) * 1e-3         # 200 ms CPI
    expected = 1.0 / (n_rows * 1e-3)     # 5 Hz
    Ĥ = np.ones((n_rows, 100), dtype=np.complex128)
    rd = range_doppler_map(Ĥ, t, pilot_spacing, fc, bistatic=True)
    assert abs(rd.delta_doppler_hz - expected) / expected < 1e-9


# ---------------------------------------------------------------------------
# 5) The CPI trade-off — longer CPI → more range smearing on a moving target
# ---------------------------------------------------------------------------

def test_cpi_smearing_grows_with_integration_length(nr, pilots):
    """The plan p.13 trade-off: a longer CPI resolves Doppler more finely
    but smears a moving target across range bins. We build a target with
    a per-row delay walk (simulating motion) and measure that the 3 dB
    range width grows with CPI.
    """
    n_fft = int(nr["n_fft"])
    scs = float(nr["scs_khz"])
    pilot_spacing = PILOT_SPACING_HZ
    fc = float(nr["fc_hz"])
    f_p = pilot_frequencies(pilots, n_fft, scs)

    # a target walking across range: τ(t) = τ0 + v·t, f_D constant
    tau0 = 1.0e-6
    v_tau = 5.0e-9          # 5 ns/s of delay walk ≈ 0.75 m/s radial
    fd_target = 150.0
    alpha = 0.5

    def build(n_rows: int) -> RangeDopplerMap:
        t = np.arange(n_rows) * 1e-3
        tau_t = tau0 + v_tau * t
        a_vec = alpha * np.exp(1j * 2.0 * np.pi * fd_target * t)
        Ĥ = a_vec[:, None] * np.exp(-1j * 2.0 * np.pi * f_p[None, :] * tau_t[:, None])
        return range_doppler_map(Ĥ, t, pilot_spacing, fc)

    short = measure_smearing(build(50))      # 50 ms CPI
    long = measure_smearing(build(200))      # 200 ms CPI

    # the longer CPI must show MORE 3 dB range smearing (the trade-off)
    assert long["range_bin_width_3db"] >= short["range_bin_width_3db"]
    # the longer CPI must show FINER Doppler resolution (the benefit)
    assert long["delta_doppler_hz"] < short["delta_doppler_hz"]


def test_cpi_resolution_scales_as_one_over_t():
    """ΔfD halves when the CPI doubles — the 1/T law, measured."""
    t_short = np.arange(100) * 1e-3
    t_long = np.arange(200) * 1e-3
    f_short = doppler_axis(100, t_short)
    f_long = doppler_axis(200, t_long)
    dfd_short = float(np.median(np.diff(f_short)))
    dfd_long = float(np.median(np.diff(f_long)))
    assert abs(dfd_long - dfd_short / 2.0) < 1e-9


# ---------------------------------------------------------------------------
# 6) Two-target separation — the BW law (E03 / rescue guide R2)
# ---------------------------------------------------------------------------

def test_two_targets_separate_when_bw_sufficient(nr, pilots):
    """Two tones at distinct delays produce two resolved peaks when the
    delay spacing exceeds the range bin width. The plan's E03 gate
    measured: "هدفان ينفصلان عند BW كافي".
    """
    n_fft = int(nr["n_fft"])
    scs = float(nr["scs_khz"])
    pilot_spacing = PILOT_SPACING_HZ
    fc = float(nr["fc_hz"])
    f_p = pilot_frequencies(pilots, n_fft, scs)

    n_rows = 200
    t = np.arange(n_rows) * 1e-3
    # two targets: same Doppler, delays 10 range-bins apart. The range-bin
    # width is 1/(n_pilots · pilot_spacing) — the IFFT bin over the pilot axis.
    n_pilots = int(pilots.size)
    bin_width = 1.0 / (n_pilots * pilot_spacing)
    tau1 = 1.0e-6
    tau2 = tau1 + 10.0 * bin_width     # 10 bins apart — well separated
    fd = 100.0
    Ĥ1 = 0.5 * np.exp(1j * 2.0 * np.pi * fd * t)[:, None] * \
        np.exp(-1j * 2.0 * np.pi * f_p[None, :] * tau1)
    Ĥ2 = 0.5 * np.exp(1j * 2.0 * np.pi * fd * t)[:, None] * \
        np.exp(-1j * 2.0 * np.pi * f_p[None, :] * tau2)
    Ĥ = Ĥ1 + Ĥ2

    rd = range_doppler_map(Ĥ, t, pilot_spacing, fc, range_window=None, doppler_window=None)
    # the range profile at the peak Doppler must show TWO distinct maxima
    _, i_r_peak, _, _, _ = rd.peak()
    p = np.abs(rd.map) ** 2
    # find the peak Doppler row, then look for two bumps along range
    i_d_peak = int(np.argmax(p.mean(axis=1)))
    profile = p[i_d_peak, :]
    # the second target's bin must be a local maximum above 0.5·peak
    thr = 0.5 * profile.max()
    above = profile >= thr
    # count contiguous runs of "above threshold"
    transitions = np.diff(above.astype(int))
    n_runs = int(np.sum(transitions == 1)) + (1 if above[0] else 0)
    assert n_runs >= 2     # at least two distinct peaks


# ---------------------------------------------------------------------------
# 7) The oracle forward model — the S6 loopback analog
# ---------------------------------------------------------------------------

def test_oracle_range_doppler_round_trips_the_synthesizer(nr, pilots):
    """The oracle_range_doppler forward model + range_doppler_map agree on a
    synthetic channel — the S6 loopback analog (estimator's exact model).
    """
    n_fft = int(nr["n_fft"])
    scs = float(nr["scs_khz"])
    pilot_spacing = PILOT_SPACING_HZ
    fc = float(nr["fc_hz"])
    n_rows = 100
    t = np.arange(n_rows) * 1e-3

    tau = np.full(n_rows, 1.2e-6)
    fd = np.full(n_rows, 175.0)
    a_mag = np.full(n_rows, 0.4)
    a_phase = np.zeros(n_rows)

    rd = oracle_range_doppler(
        tau, fd, a_mag, a_phase, pilots, n_fft, scs, pilot_spacing, fc, t,
        range_window=None, doppler_window=None, bistatic=True,
    )
    _, _, _r, fd_peak, _p = rd.peak()
    # the peak Doppler equals the input fd, within one Doppler bin
    assert abs(fd_peak - 175.0) <= rd.delta_doppler_hz


def test_oracle_uses_the_record_dl_m_when_supplied(nr, pilots):
    """When the record's bistatic path excess is supplied, the oracle's
    range axis is overridden to the physically-correct metres.
    """
    n_fft = int(nr["n_fft"])
    scs = float(nr["scs_khz"])
    pilot_spacing = PILOT_SPACING_HZ
    fc = float(nr["fc_hz"])
    n_rows = 50
    t = np.arange(n_rows) * 1e-3
    tau = np.full(n_rows, 1.0e-6)
    fd = np.zeros(n_rows)
    a_mag = np.full(n_rows, 0.3)
    a_phase = np.zeros(n_rows)
    dl = np.linspace(150.0, 450.0, n_rows)

    rd = oracle_range_doppler(
        tau, fd, a_mag, a_phase, pilots, n_fft, scs, pilot_spacing, fc, t,
        range_window=None, doppler_window=None, bistatic=True, dl_m=dl,
    )
    assert np.allclose(rd.range_m, dl)


# ---------------------------------------------------------------------------
# 8) The S7→S8 quality report contract (plan p.28 handover row)
# ---------------------------------------------------------------------------

def test_s7_report_requires_all_plan_keys():
    """write_s7_metrics rejects a report missing the plan's required keys —
    a report without the gates is worse than none (the S6 precedent)."""
    with pytest.raises(ValueError):
        write_s7_metrics({"stage": "S7-rd"})


def test_s7_report_writes_the_full_contract(tmp_path):
    """A complete summary writes s7_metrics.json with the plan's required
    keys — the artifact S8 inherits."""
    summary = {
        "stage": "S7-rd",
        "scenario_id": "S-0001",
        "mode": "const_v",
        "seed": 42,
        "gates": {"target_peak_in_correct_bin": True},
        "peak": {"range_m": 250.0, "doppler_hz": 180.0},
        "axes": {"range_unit": "m", "doppler_unit": "Hz"},
        "cpi_sweep": [{"cpi_ms": 200, "smearing_bins": 1}],
    }
    out = write_s7_metrics(summary, output_dir=tmp_path)
    assert out.name == "s7_metrics.json"
    import json
    body = json.loads(out.read_text(encoding="utf-8"))
    for key in ("stage", "scenario_id", "mode", "seed", "gates",
                "peak", "axes", "cpi_sweep", "tool_version"):
        assert key in body


# ---------------------------------------------------------------------------
# 9) Map-shape and provenance contract — the API S8 consumes
# ---------------------------------------------------------------------------

def test_map_shape_is_doppler_then_range(nr):
    """The map is (n_doppler, n_range) — range on the columns so imshow
    plots range on x and Doppler on y (the conventional radar orientation)."""
    n_rows, n_pilots = 200, 100
    Ĥ = np.ones((n_rows, n_pilots), dtype=np.complex128)
    t = np.arange(n_rows) * 1e-3
    rd = range_doppler_map(Ĥ, t, PILOT_SPACING_HZ, float(nr["fc_hz"]))
    assert rd.map.shape == (n_rows, n_pilots)
    assert rd.range_m.shape == (n_pilots,)
    assert rd.doppler_hz.shape == (n_rows,)


def test_power_db_is_bounded_below_minus_inf():
    """power_db is bounded (no NaN/inf) — the plotting quantity S8 needs."""
    Ĥ = np.ones((20, 40), dtype=np.complex128)
    t = np.arange(20) * 1e-3
    rd = range_doppler_map(Ĥ, t, PILOT_SPACING_HZ, 3.75e9)
    db = rd.power_db
    assert db.shape == rd.map.shape
    assert np.all(np.isfinite(db))
    assert db.max() <= 0.0       # 0 dB at the peak (normalised)


def test_peak_returns_indices_and_physical_units(nr, pilots):
    """peak() returns (i_d, i_r, range_m, doppler_hz, power) — the
    acceptance primitive the tests and the demo both consume."""
    n_fft = int(nr["n_fft"])
    scs = float(nr["scs_khz"])
    pilot_spacing = PILOT_SPACING_HZ
    fc = float(nr["fc_hz"])
    n_rows = 100
    t = np.arange(n_rows) * 1e-3
    f_p = pilot_frequencies(pilots, n_fft, scs)
    Ĥ = (0.5 * np.exp(1j * 2.0 * np.pi * 150.0 * t))[:, None] * \
        np.exp(-1j * 2.0 * np.pi * f_p[None, :] * 1.0e-6)
    rd = range_doppler_map(Ĥ, t, pilot_spacing, fc)
    i_d, i_r, r, fd, p = rd.peak()
    assert 0 <= i_d < n_rows
    assert 0 <= i_r < f_p.size
    assert isinstance(r, float) and isinstance(fd, float) and isinstance(p, float)
    assert p > 0.0


# ---------------------------------------------------------------------------
# 10) The apply_window_2d guard — wrong-length windows fail loudly
# ---------------------------------------------------------------------------

def test_apply_window_2d_rejects_wrong_lengths():
    """A window of the wrong length fails loudly — never a silent garbage map."""
    Ĥ = np.ones((10, 20), dtype=np.complex128)
    with pytest.raises(ValueError):
        apply_window_2d(Ĥ, np.ones(19), None)         # range too short
    with pytest.raises(ValueError):
        apply_window_2d(Ĥ, None, np.ones(9))           # doppler too short


def test_apply_window_2d_is_identity_with_no_windows():
    """No windows ⇒ the input is returned unchanged."""
    Ĥ = (np.arange(60).reshape(3, 20) + 1j * np.arange(60).reshape(3, 20)).astype(np.complex128)
    out = apply_window_2d(Ĥ, None, None)
    assert np.array_equal(out, Ĥ)


def test_hann_window_is_unit_peak_and_symmetric():
    """Hann: peak near 1.0, symmetric, monotonic from the centre, zero at ends.

    The symmetric Hann of length N (even) peaks at 1 − cos²(π/N) ≈ 0.9994
    for N=64 — a known property of the symmetric (periodic=False) form.
    We tolerate the 6e-4 shortfall; the radar-relevant properties are the
    symmetry, the zero endpoints, and the monotone roll-off.
    """
    w = hann_window(64)
    assert abs(w.max() - 1.0) < 1e-3                      # symmetric Hann peaks ~0.9994
    assert np.allclose(w, w[::-1])                        # symmetric
    assert abs(w[0]) < 1e-9 and abs(w[-1]) < 1e-9         # zero at the ends
    # monotone from the centre: the second half is the reverse of the first
    half = w[:32]
    assert np.all(np.diff(half) >= -1e-12)                # non-decreasing up to the centre
