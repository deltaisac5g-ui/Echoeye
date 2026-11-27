"""S5 acceptance tests — Impairments, Clutter & Realism.

Oracle philosophy (S2/S4 style): expected values are recomputed here from
the plan's equations, independently of the implementation, and judged
against measured quantities that never read the applied parameters.

Covered (plan S5 gates):
- L1: pilot SNR drops by EXACTLY the Noise Figure · SQNR law 6.02·b + 1.76
- L2: IQ image frequency VISIBLE at β≠0 (IRR ≈ 10·log10(|α/β|²)) and ABSENT
  at β=0 (bit-for-bit identity + spectrum-level image ratio) · CFO and SFO
  measured within tolerance
- L3: the weak target DISAPPEARS under clutter and the MTI notch restores
  it · IF_dB = 10·log10(P_before/P_after) > 0
- data contract: per-level iq_{level}.h5 with SEC-1 provenance (sensor_id /
  capture_id lineage / sha256 chain / health_flags) · same seed →
  bit-identical files · realism.yaml rejects the classic YAML traps
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from echoeye.realism.awgn import thermal_floor_dbm
from echoeye.realism.clutter import suppress_clutter
from echoeye.realism.config import RealismError, load_realism
from echoeye.realism.hardware import apply_iq_imbalance, expected_irr_db
from echoeye.realism.metrics import (
    SQNR_BITS_COEFF,
    SQNR_OFFSET_DB,
    mirror_pairs,
    sqnr_theory_db,
    subcarrier_masks,
)
from echoeye.realism.pipeline import run_s5_pipeline
from echoeye.realism.writer import (
    DEFAULT_NR_CONFIG_PATH,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_REALISM_PATH,
    sha256_file,
)

N_ROWS = 600                      # CPI-sized slice keeps the suite fast


@pytest.fixture(scope="module")
def realism():
    scene = pytest.importorskip("echoeye.config").load_scene()
    return load_realism(scenario_id=scene["scenario_id"])


@pytest.fixture(scope="module")
def s5(tmp_path_factory):
    """One shared ladder run over a 600-row slice of the live S4 record."""
    return run_s5_pipeline(n_rows=N_ROWS, output_dir=tmp_path_factory.mktemp("s5"),
                           iq_path=DEFAULT_OUTPUT_DIR / "iq.h5")


@pytest.fixture(scope="module")
def beacon():
    grid = np.load(DEFAULT_OUTPUT_DIR / "srs_grid.npy")
    sym = int(yaml.safe_load(DEFAULT_NR_CONFIG_PATH.read_text(encoding="utf-8"))["srs"]["symbol_index"])
    return grid[sym].astype(np.complex128)


# ---------------------------------------------------------------------------
# Level 1 — thermal noise + SQNR
# ---------------------------------------------------------------------------

def test_thermal_floor_matches_plan_equation(realism):
    """N_dBm = -174 + 10·log10(B) + NF (the plan's S4 link equation)."""
    th = realism["thermal"]
    expected = -174.0 + 10.0 * np.log10(th["bandwidth_hz"]) + th["noise_figure_db"]
    got = thermal_floor_dbm(th["bandwidth_hz"], th["noise_figure_db"],
                            th["reference_temperature_k"])
    assert abs(got - expected) < 0.5
    assert abs(got - (-89.0)) < 1.0          # 100 MHz, NF=5 → ≈ −89 dBm


def test_sqnr_theory_law():
    """The plan's law, exact: SQNR = 6.02·b + 1.76."""
    assert sqnr_theory_db(12) == pytest.approx(6.02 * 12 + 1.76)
    assert sqnr_theory_db(8) == pytest.approx(6.02 * 8 + 1.76)
    assert (SQNR_BITS_COEFF, SQNR_OFFSET_DB) == (6.02, 1.76)


def test_l1_snr_drops_exactly_by_nf(s5, realism):
    """Adding an NF-dB front end must degrade the measured pilot SNR by NF."""
    nf = float(realism["thermal"]["noise_figure_db"])
    drop = s5["levels"]["L1"]["measurements"]["snr_parent_db"] \
        - s5["levels"]["L1"]["measurements"]["snr_db"]
    assert drop == pytest.approx(nf, abs=0.5)


def test_l1_sqnr_measured_sane(s5, realism):
    """The quantizer's measured SQNR sits in a physical 12-bit window."""
    bits = int(realism["adc"]["bits"])
    m = s5["levels"]["L1"]["measurements"]
    assert m["bits"] == bits
    assert m["theory_db"] == pytest.approx(sqnr_theory_db(bits))
    assert 40.0 < m["measured_db"] <= m["theory_db"] + 5.0


# ---------------------------------------------------------------------------
# Level 2 — IQ imbalance / CFO / SFO
# ---------------------------------------------------------------------------

def test_iq_imbalance_beta0_is_identity():
    """β = 0 (balanced receiver) leaves the record untouched — bit-for-bit."""
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(64) + 1j * rng.standard_normal(64))
    out = apply_iq_imbalance(x, alpha=1.0, beta=0.0)
    assert np.array_equal(out, x)


def test_image_path_power_measured_and_vanishes_at_beta0(beacon):
    """The image path is MEASURABLE at β≠0 and EXACTLY vanishes at β=0.

    The comb mirrors are occupied, so the direct observable is the
    impaired-minus-clean record: r_imp − r_clean = β·s*  →  its power ratio
    against the clean record is |β/α|² = −26.02 dB. The wire-side LS
    estimator (measure_image_rejection) recovers the same IRR from the
    impaired row alone.
    """
    from echoeye.realism.metrics import measure_image_rejection, mirror_pairs, subcarrier_masks

    pilots_pos = np.load(DEFAULT_OUTPUT_DIR / "srs_pilot_positions.npy")
    pilots, _empty = subcarrier_masks(pilots_pos, beacon.size, 13)
    pairs = mirror_pairs(pilots, beacon.size)
    n_fft = beacon.size
    f_k = (np.arange(n_fft) - n_fft / 2.0) * 30e3
    tau = 1.48055e-7                                   # a real key delay
    row = np.fft.ifft(np.fft.ifftshift(beacon * np.exp(-1j * 2 * np.pi * f_k * tau))) * np.sqrt(n_fft)

    clean = apply_iq_imbalance(row, 1.0, 0.0)
    impaired = apply_iq_imbalance(row, 1.0, 0.05)
    diff = impaired - clean
    p_clean = float(np.mean(np.abs(clean) ** 2))
    p_diff = float(np.mean(np.abs(diff) ** 2))
    ratio_db = 10.0 * np.log10(p_clean / p_diff)
    assert ratio_db == pytest.approx(expected_irr_db(1.0, 0.05), abs=0.5)   # −26.02 dB

    est = measure_image_rejection(impaired[None, :], beacon,
                                  np.array([tau]), pairs, 30.0)
    assert est["irr_db"] == pytest.approx(expected_irr_db(1.0, 0.05), abs=1.5)

    # β = 0 → the image path contributes NOTHING (bit-for-bit identity)
    assert np.array_equal(apply_iq_imbalance(row, 1.0, 0.0), row)


def test_l2_irr_matches_expected(s5):
    """The wire-side IRR estimate lands on 10·log10(|α/β|²) = 26.02 dB."""
    m = s5["levels"]["L2"]["measurements"]
    assert m["irr_expected_db"] == pytest.approx(expected_irr_db(1.0, 0.05))
    assert m["irr_db"] == pytest.approx(m["irr_expected_db"], abs=1.5)
    assert m["irr_db"] > 10.0                          # an image is clearly present


def test_l2_cfo_measured(s5):
    m = s5["levels"]["L2"]["measurements"]
    assert m["cfo_measured_hz"] == pytest.approx(m["cfo_config_hz"], abs=2.0)


def test_l2_sfo_measured(s5):
    m = s5["levels"]["L2"]["measurements"]
    assert m["sfo_measured_ppm"] == pytest.approx(m["sfo_config_ppm"], abs=0.01)


# ---------------------------------------------------------------------------
# Level 3 — clutter hides the weak target, MTI restores it
# ---------------------------------------------------------------------------

def test_l3_weak_target_hidden_by_clutter(s5):
    """SCR at the target bin is BELOW the visibility threshold before MTI."""
    m = s5["levels"]["L3"]["measurements"]
    assert m["target_visible_before"] is False
    assert m["scr_bin_before_db"] < m["visibility_threshold_db"]


def test_l3_mti_restores_the_target(s5):
    """After the notch the same bin clears the threshold — the flip."""
    m = s5["levels"]["L3"]["measurements"]
    assert m["target_visible_after"] is True
    assert m["scr_bin_after_db"] >= m["visibility_threshold_db"]


def test_l3_if_law_positive(s5):
    """IF_dB = 10·log10(P_before/P_after) — positive at the target bin and
    large on the clutter-only side bins."""
    m = s5["levels"]["L3"]["measurements"]
    assert m["if_db"] > 0.0
    assert m["if_sideband_db"] > 10.0


def test_suppress_clutter_kills_dc_passes_target():
    """Unit check of the notch: a 0 Hz component dies, 183 Hz survives."""
    rng = np.random.default_rng(7)
    n_rows, dt = 256, 1e-3
    slow = np.arange(n_rows)
    clutter_tone = np.exp(1j * 0.0 * slow)[:, None] * (1 + 0j)          # 0 Hz
    target_tone = np.exp(1j * 2 * np.pi * 183.0 * slow * dt)[:, None]   # 183 Hz
    rows = np.hstack([clutter_tone * 100.0, target_tone])
    out = suppress_clutter(rows, notch_hz=10.0, dt_sec=dt)
    assert np.mean(np.abs(out[:, 0])) < 1e-6 * 100.0                    # clutter gone
    assert np.mean(np.abs(out[:, 1])) > 0.9                             # target intact


def test_levels_are_cumulative(s5):
    """The ladder degrades monotonically: L3 strictly worse than L2 than L1."""
    fid = {lvl: s5["levels"][lvl]["measurements"]["fidelity_db"]
           for lvl in ("L1", "L2", "L3")}
    assert fid["L3"] < fid["L2"] < fid["L1"]


# ---------------------------------------------------------------------------
# Data contract — SEC-1 provenance + reproducibility
# ---------------------------------------------------------------------------

def test_provenance_sec1_attrs(s5):
    """Every level file carries the SEC-1 provenance chain and health flags."""
    parent_path = DEFAULT_OUTPUT_DIR / "iq.h5"
    with h5py.File(parent_path, "r") as hp:
        parent_capture = str(hp.attrs["capture_id"])
    for lvl in ("L1", "L2", "L3"):
        with h5py.File(Path(s5["files"][lvl]["path"]), "r") as h5:
            for attr in ("stage", "scenario_id", "sensor_id", "capture_id",
                         "parent_capture_id", "impairments_level", "seed",
                         "sha256_parent_iq", "sha256_scene", "sha256_realism",
                         "health_flags", "sample_start_utc", "channel_id"):
                assert attr in h5.attrs, f"iq_{lvl}.h5 missing SEC-1 attr {attr}"
            assert str(h5.attrs["parent_capture_id"]) == parent_capture
            assert h5.attrs["impairments_level"] == lvl
            flags = json.loads(h5.attrs["health_flags"])
            assert f"impairments-{lvl}" in flags
            assert "synthetic-data" in flags
            # the tamper chain: stored parent hash == the file on disk
            assert h5.attrs["sha256_parent_iq"] == sha256_file(parent_path)
            assert h5.attrs["sha256_realism"] == sha256_file(DEFAULT_REALISM_PATH)


def test_metrics_group_and_json_contract(s5):
    """The measurements land in the file's metrics group and the JSON report."""
    with h5py.File(Path(s5["files"]["L3"]["path"]), "r") as h5:
        assert "metrics" in h5
        assert "if_db" in h5["metrics"].attrs
        assert "cfo_applied_hz" in h5 and "sfo_drift_samples" in h5
    report = json.loads(Path(s5["metrics_json"]).read_text(encoding="utf-8"))
    assert report["stage"] == "S5-realism"
    for lvl in ("L1", "L2", "L3"):
        assert lvl in report["levels"]
        assert "measurements" in report["levels"][lvl]


def test_seed_reproducibility_bit_identical(tmp_path):
    """Same scene seed → the SAME file bit-for-bit (the reproducibility law)."""
    kw = dict(n_rows=240, iq_path=DEFAULT_OUTPUT_DIR / "iq.h5")
    r1 = run_s5_pipeline(output_dir=tmp_path / "a", **kw)
    r2 = run_s5_pipeline(output_dir=tmp_path / "b", **kw)
    for lvl in ("L1", "L2", "L3"):
        assert r1["files"][lvl]["sha256"] == r2["files"][lvl]["sha256"], \
            f"iq_{lvl}.h5 not bit-identical across runs — a wall-clock or RNG leak"
        assert r1["files"][lvl]["capture_id"] == r2["files"][lvl]["capture_id"]


# ---------------------------------------------------------------------------
# Config contract — the YAML traps
# ---------------------------------------------------------------------------

def test_realism_config_rejects_string_numbers(tmp_path):
    bad = DEFAULT_REALISM_PATH.read_text(encoding="utf-8").replace(
        "noise_figure_db: 5.0", "noise_figure_db: 5")
    bad = bad.replace("bandwidth_hz: 1.0e+08", "bandwidth_hz: 1e8")  # unsigned → TEXT
    p = tmp_path / "bad_realism.yaml"
    p.write_text(bad, encoding="utf-8")
    with pytest.raises(RealismError, match="explicit sign"):
        load_realism(p)


def test_realism_scenario_mismatch_rejected():
    with pytest.raises(RealismError, match="does not match"):
        load_realism(scenario_id="S-9999")


def test_levels_must_be_ascending(tmp_path):
    raw = yaml.safe_load(DEFAULT_REALISM_PATH.read_text(encoding="utf-8"))
    raw["levels"] = ["L2", "L1"]
    p = tmp_path / "bad_levels.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(RealismError, match="ascending"):
        load_realism(p)
