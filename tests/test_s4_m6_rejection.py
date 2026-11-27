"""S4 M6 acceptance tests — the final rejection gate (negative tests).

Philosophy (plan rule: "كل هجوم يُرفض بسبب موثق"): nothing is accepted
silently. Every test here either proves a CORRECT measurement is accepted
or proves a specific WRONG measurement is REJECTED with a documented
reason — including the two forbidden monostatic shortcuts (cτ/2 and 2v/λ),
provenance tampering, provenance stripping, and scenario confusion.
"""

import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from echoeye.channel.geometry import C_MPS
from echoeye.channel.rejection import (
    TOL_DELAY_SAMPLES,
    TOL_DOPPLER_HZ,
    final_rejection_report,
    verify_delay,
    verify_doppler,
    verify_iq_measurements,
    verify_iq_provenance,
)
from echoeye.config import load_scene

REAL_IQ = Path("data/processed/iq.h5")


@pytest.fixture(scope="module")
def scene():
    return load_scene()


@pytest.fixture(scope="module")
def key():
    return pd.read_parquet("data/processed/echo_gt_const_v.parquet")


# ---------------------------------------------------------------------------
# Positive: correct measurements are ACCEPTED
# ---------------------------------------------------------------------------

def test_real_iq_delays_accepted(scene):
    """The shipped iq.h5's delay measurements pass the gate at 5 probes."""
    res = verify_iq_measurements(REAL_IQ, scene=scene,
                                 doppler_window=(2000, 2400))
    delay_checks = [c for c in res["checks"] if c["check"].startswith("delay")]
    assert len(delay_checks) == 5
    assert all(c["verdict"] == "ACCEPTED" for c in delay_checks)


def test_real_iq_doppler_accepted(scene):
    res = verify_iq_measurements(REAL_IQ, scene=scene,
                                 doppler_window=(2000, 2400))
    dop = [c for c in res["checks"] if c["check"].startswith("doppler")]
    assert len(dop) == 1 and dop[0]["verdict"] == "ACCEPTED"


def test_real_iq_provenance_accepted():
    res = verify_iq_provenance(REAL_IQ)
    assert res["verdict"] == "ACCEPTED"


def test_real_iq_overall_report_accepted(scene):
    """The M6 report on the shipped iq.h5: everything ACCEPTED."""
    report = final_rejection_report(REAL_IQ, scene=scene)
    assert report["overall"] == "ACCEPTED"


# ---------------------------------------------------------------------------
# Negative: delay rejections
# ---------------------------------------------------------------------------

def test_reject_delay_plus_10_samples(key):
    row = key.iloc[0]
    res = verify_delay(float(row["tau_s"]) + 10.0 / 122.88e6, float(row["tau_s"]), 122.88e6)
    assert res["verdict"] == "REJECTED" and "samples" in res["reason"]


def test_reject_delay_minus_10_samples(key):
    row = key.iloc[0]
    res = verify_delay(float(row["tau_s"]) - 10.0 / 122.88e6, float(row["tau_s"]), 122.88e6)
    assert res["verdict"] == "REJECTED"


def test_reject_delay_just_beyond_tolerance(key):
    """+0.6 samples — just outside ±0.5 → REJECTED (the boundary bites)."""
    row = key.iloc[0]
    res = verify_delay(float(row["tau_s"]) + 0.6 / 122.88e6, float(row["tau_s"]), 122.88e6)
    assert res["verdict"] == "REJECTED"


def test_accept_delay_just_inside_tolerance(key):
    """+0.4 samples — inside ±0.5 → ACCEPTED (boundary is fair both ways)."""
    row = key.iloc[0]
    res = verify_delay(float(row["tau_s"]) + 0.4 / 122.88e6, float(row["tau_s"]), 122.88e6)
    assert res["verdict"] == "ACCEPTED"


def test_reject_monostatic_ct_over_2(key, scene):
    """🚩 THE flagship rejection: a cτ/2 measurement is HALF the bistatic
    delay → automatically REJECTED by the gate (forbidden-formula guard)."""
    row = key.iloc[0]
    fs = 122.88e6
    monostatic_tau = float(row["tau_s"]) / 2.0
    res = verify_delay(monostatic_tau, float(row["tau_s"]), fs)
    assert res["verdict"] == "REJECTED"
    # the error must be substantial — half the true delay in samples
    true_samples = float(row["tau_s"]) * fs
    assert abs(res["diff_samples"]) == pytest.approx(true_samples / 2.0, rel=1e-6)


def test_reject_wrong_scenario_delay(key):
    """A measurement taken with the WRONG scenario's geometry (crossing
    target's τ judged against const_v's key) is REJECTED."""
    crossing = pd.read_parquet("data/processed/echo_gt_crossing.parquet")
    wrong_tau = float(crossing[crossing.t_sec == 5.0]["tau_s"].iloc[0])
    right_tau = float(key[key.t_sec == 5.0]["tau_s"].iloc[0])
    res = verify_delay(wrong_tau, right_tau, 122.88e6)
    assert res["verdict"] == "REJECTED"
    assert abs(res["diff_samples"]) > 10  # completely different geometry


# ---------------------------------------------------------------------------
# Negative: doppler rejections
# ---------------------------------------------------------------------------

def test_reject_doppler_sign_flip(key):
    """+fD measured as −fD (the classic sign error) → REJECTED."""
    row = key.iloc[2200]
    key_fd = float(row["fd_hz"])
    res = verify_doppler(-key_fd, key_fd)
    assert res["verdict"] == "REJECTED"
    assert abs(res["diff_hz"]) == pytest.approx(2 * abs(key_fd), rel=1e-6)


def test_reject_monostatic_2v_over_lambda(key, scene):
    """🚩 A monostatic 2v/λ estimate ignores the bistatic geometry →
    hundreds of Hz away from the key → REJECTED by the gate."""
    row = key.iloc[0]
    v = scene["targets"][0]["v0_mps"]
    speed = float(np.linalg.norm(v))
    lam = C_MPS / scene["nr"]["fc_hz"]
    monostatic_fd = 2.0 * speed / lam
    res = verify_doppler(monostatic_fd, float(row["fd_hz"]))
    assert res["verdict"] == "REJECTED"
    assert abs(res["diff_hz"]) > 100


def test_accept_doppler_within_tolerance(key):
    row = key.iloc[2200]
    key_fd = float(row["fd_hz"])
    res = verify_doppler(key_fd + 1.0, key_fd)
    assert res["verdict"] == "ACCEPTED"


# ---------------------------------------------------------------------------
# Negative: provenance rejections
# ---------------------------------------------------------------------------

def _minimal_iq(path: Path, *, with_attrs: bool, break_hash: bool = False):
    """Craft a minimal iq-like h5 for provenance attacks (no real files touched)."""
    with h5py.File(path, "w") as h5:
        h5.create_dataset("echo", data=np.zeros((4, 4096), dtype=np.complex64))
        h5.create_dataset("t_sec", data=np.arange(4) * 1e-3)
        if with_attrs:
            real_sha = hashlib.sha256(
                Path("data/processed/tx_samples.npy").read_bytes()
            ).hexdigest()
            attrs = {
                "stage": "S4-M5", "scenario_id": "S-0001", "mode": "const_v",
                "sensor_id": "EchoEye-PBR-001", "capture_id": "0" * 16,
                "impairments_level": "L0", "seed": 42, "fs_hz": 122.88e6,
                "n_fft": 4096, "beacon_symbol": 13,
                "sha256_tx_samples": ("deadbeef" + real_sha[8:]) if break_hash else real_sha,
                "sha256_srs_grid": hashlib.sha256(
                    Path("data/processed/srs_grid.npy").read_bytes()).hexdigest(),
                "sha256_scene": hashlib.sha256(
                    Path("configs/scene.yaml").read_bytes()).hexdigest(),
                "sha256_trajectory": hashlib.sha256(
                    Path("data/processed/trajectory_const_v.parquet").read_bytes()).hexdigest(),
                "sha256_echo_gt": hashlib.sha256(
                    Path("data/processed/echo_gt_const_v.parquet").read_bytes()).hexdigest(),
                "health_flags": '["synthetic-data"]',
            }
            for k, v in attrs.items():
                h5.attrs[k] = v


def test_reject_tampered_input_hash(tmp_path):
    """A stored hash that doesn't match the file on disk → REJECTED with
    the mismatch named (the tamper guard for the contract file)."""
    fake = tmp_path / "fake_iq.h5"
    _minimal_iq(fake, with_attrs=True, break_hash=True)
    res = verify_iq_provenance(fake)
    assert res["verdict"] == "REJECTED"
    assert "hash mismatch" in res["reason"]


def test_reject_missing_provenance(tmp_path):
    """A provenance-stripped iq file → REJECTED (nothing accepted silently)."""
    fake = tmp_path / "naked_iq.h5"
    _minimal_iq(fake, with_attrs=False)
    res = verify_iq_provenance(fake)
    assert res["verdict"] == "REJECTED"
    assert "provenance attrs missing" in res["reason"]


def test_reject_missing_iq_file(tmp_path):
    res = verify_iq_provenance(tmp_path / "nope.h5")
    assert res["verdict"] == "REJECTED"


# ---------------------------------------------------------------------------
# Tolerance constants are part of the contract
# ---------------------------------------------------------------------------

def test_tolerance_contract():
    assert TOL_DELAY_SAMPLES == 0.5
    assert TOL_DOPPLER_HZ == 2.0
