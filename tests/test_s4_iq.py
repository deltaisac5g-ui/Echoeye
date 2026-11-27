"""S4 M5 acceptance tests — echo synthesis onto the S3 waveform → iq.h5.

Oracles are independent: expected echoes are recomputed inside this module
from the documented model (α = √σ/(Rt·Rr)·e^(−j2πfc·τ), per-subcarrier
delay ramp e^(−j2πf_k·τ)), and DELAY / DOPPLER are MEASURED from the
synthesized signal (matched filter + phase slope) and judged against the
echo_gt answer key — the same judgment S6/S7 will apply later.
"""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from echoeye.channel.link import make_noise
from echoeye.channel.synthesis import IQ_DTYPE, synth_echo_row, write_iq_h5
from echoeye.config import load_scene
from echoeye.nr.waveform import generate as gen_waveform

N_PILOTS = 1632
N_FFT = 4096


@pytest.fixture(scope="module")
def scene():
    return load_scene()


@pytest.fixture(scope="module")
def beacon(scene):
    """The delivered S3 beacon grid (centered) — from the shipped artifacts."""
    gen_waveform(scene=scene)  # regenerate shipped artifacts (deterministic)
    grid = np.load("data/processed/srs_grid.npy")
    return grid[13].astype(np.complex128)


@pytest.fixture(scope="module")
def key(scene):
    return pd.read_parquet("data/processed/echo_gt_const_v.parquet")


def _freq_delay(beacon_grid, tau_s, scs_khz=30.0):
    """Oracle: per-subcarrier delay ramp — the documented fractional delay."""
    f_k = (np.arange(beacon_grid.size) - beacon_grid.size / 2.0) * scs_khz * 1e3
    return beacon_grid * np.exp(-1j * 2.0 * np.pi * f_k * float(tau_s))


def _measure_delay(echo, beacon_grid, cp_samples=288):
    """Matched-filter delay estimate in samples (parabolic-refined)."""
    clean = np.fft.ifft(np.fft.ifftshift(beacon_grid)) * np.sqrt(beacon_grid.size)
    corr = np.abs(np.correlate(echo, clean, mode="full"))
    peak = int(np.argmax(corr))
    lags = np.arange(-beacon_grid.size + 1, beacon_grid.size)
    if 0 < peak < corr.size - 1:
        y0, y1, y2 = corr[peak - 1], corr[peak], corr[peak + 1]
        delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30)
    else:
        delta = 0.0
    return float(lags[peak] + delta)


# ---------------------------------------------------------------------------
# Synthesis physics (deterministic rows — no noise)
# ---------------------------------------------------------------------------

def test_synth_row_matches_oracle(beacon, key, scene):
    """synth_echo_row == independent recomputation from the documented model."""
    scs = scene["nr"]["scs_khz"]
    for r in (0, 5000, 9999):
        row = key.iloc[r]
        expected = (
            np.fft.ifft(
                np.fft.ifftshift(
                    _freq_delay(beacon, float(row["tau_s"]), scs)
                )
            )
            * np.sqrt(beacon.size)
            * float(row["alpha_mag"])
            * np.exp(1j * float(row["alpha_phase_rad"]))
        )
        got = synth_echo_row(
            beacon, float(row["tau_s"]), float(row["alpha_mag"]),
            float(row["alpha_phase_rad"]), scs,
        )
        assert np.max(np.abs(got - expected)) < 1e-12


def test_synth_row_amplitude_is_link_model(beacon, key, scene):
    """Phase-only delay preserves the grid power → mean|echo|² == α²·(1632/4096)."""
    scs = scene["nr"]["scs_khz"]
    for r in (0, 5000):
        row = key.iloc[r]
        echo = synth_echo_row(
            beacon, float(row["tau_s"]), float(row["alpha_mag"]),
            float(row["alpha_phase_rad"]), scs,
        )
        expected_power = float(row["alpha_mag"]) ** 2 * (N_PILOTS / N_FFT)
        assert float(np.mean(np.abs(echo) ** 2)) == pytest.approx(expected_power, rel=1e-9)


def test_measured_delay_matches_answer_key(beacon, key, scene):
    """MEASURED delay (matched filter) ≈ τ·fs from the echo_gt row — the
    acceptance the chain demo proved, now enforced for the synthesis."""
    fs = 122.88e6
    scs = scene["nr"]["scs_khz"]
    for r in (0, 9999):
        row = key.iloc[r]
        echo = synth_echo_row(
            beacon, float(row["tau_s"]), float(row["alpha_mag"]),
            float(row["alpha_phase_rad"]), scs,
        )
        est = _measure_delay(echo, beacon)
        true_samples = float(row["tau_s"]) * fs
        assert abs(est - true_samples) < 0.5, (
            f"row {r}: measured {est:.2f} vs key {true_samples:.2f} samples"
        )


def test_measured_doppler_matches_answer_key(beacon, key, scene):
    """Doppler is intrinsic to the phase history: measured from the DC
    subcarrier's phase (delay ramp = e^0 = 1 there → pure carrier phase
    −2πfc·τ(t); measuring via the full-band correlation instead picks up
    Dirichlet-kernel π-jumps at pilot-band nulls — documented). The slope
    must match the key's own −2πfc·tau_s slope over the same window."""
    scs = scene["nr"]["scs_khz"]
    fc = float(scene["nr"]["fc_hz"])
    rows = np.arange(2000, 2400)
    phases = []
    for r in rows:
        row = key.iloc[r]
        echo = synth_echo_row(
            beacon, float(row["tau_s"]), float(row["alpha_mag"]),
            float(row["alpha_phase_rad"]), scs,
        )
        phases.append(np.angle(np.fft.fft(echo)[0]))  # DC bin: pure carrier phase
    phases = np.unwrap(np.array(phases))
    t = key.iloc[rows]["t_sec"].to_numpy()
    slope_meas = np.polyfit(t - t[0], phases - phases[0], 1)[0]
    phi_key = -2.0 * np.pi * fc * key.iloc[rows]["tau_s"].to_numpy()
    slope_key = np.polyfit(t - t[0], phi_key - phi_key[0], 1)[0]
    fd_measured = slope_meas / (2.0 * np.pi)
    fd_key = slope_key / (2.0 * np.pi)
    assert abs(fd_measured - fd_key) < 0.2, (
        f"measured fD {fd_measured:.2f} Hz vs key {fd_key:.2f} Hz"
    )


# ---------------------------------------------------------------------------
# Writer: structure, provenance, determinism, multi-target
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def written(tmp_path_factory, scene):
    out = tmp_path_factory.mktemp("iq")
    return write_iq_h5(mode="const_v", n_rows=50, output_dir=out, scene=scene), out


def test_iq_file_structure(written):
    summary, out = written
    with h5py.File(summary["path"], "r") as h5:
        assert h5["echo"].shape == (50, N_FFT)
        assert h5["echo"].dtype == IQ_DTYPE
        for col in ("t_sec", "tau_s", "fd_hz", "dl_m", "alpha_mag", "alpha_phase_rad"):
            assert h5[col].shape == (50,)
        t = h5["t_sec"][()]
        assert np.all(np.diff(t) > 0)  # time strictly increasing


def test_iq_provenance(written, scene):
    """sensor_id / capture_id / sha256 / health_flags — the handover requirement."""
    summary, _ = written
    with h5py.File(summary["path"], "r") as h5:
        a = h5.attrs
        assert a["sensor_id"] == "EchoEye-PBR-001"
        assert len(a["capture_id"]) == 16
        assert a["impairments_level"] == scene["channel"]["impairments_level"]
        tx_sha = hashlib.sha256(
            Path("data/processed/tx_samples.npy").read_bytes()
        ).hexdigest()
        assert a["sha256_tx_samples"] == tx_sha
        flags = json.loads(a["health_flags"])
        assert "synthetic-data" in flags and "single-static-rcs" in flags
        assert a["coordinate_frame"] == scene["geometry"]["frame"]
        assert a["fs_hz"] == pytest.approx(122.88e6)


def test_iq_determinism(tmp_path, scene):
    """Same seed → identical datasets (reproducibility law, track_times=False)."""
    r1 = write_iq_h5(mode="const_v", n_rows=30, output_dir=tmp_path / "a", scene=scene)
    r2 = write_iq_h5(mode="const_v", n_rows=30, output_dir=tmp_path / "b", scene=scene)
    with h5py.File(r1["path"]) as f1, h5py.File(r2["path"]) as f2:
        assert np.array_equal(f1["echo"][()], f2["echo"][()])
        for col in ("t_sec", "tau_s", "fd_hz", "alpha_mag", "alpha_phase_rad"):
            assert np.array_equal(f1[col][()], f2[col][()])


def test_iq_multi_target_sum(tmp_path, scene, beacon):
    """Crossing at t=5.0 s: the record is the SUM of both targets' echoes —
    noise seeds follow the documented contract (base + H(target_id) + round(t·1000))."""
    key_all = pd.read_parquet("data/processed/echo_gt_crossing.parquet")
    key_subset = key_all[key_all.t_sec == 5.0].reset_index(drop=True)
    assert len(key_subset) == 2  # UAV001 + UAV002 at the intended collision

    summary = write_iq_h5(
        mode="crossing", n_rows=None, output_dir=tmp_path, scene=scene, key_df=key_subset
    )
    with h5py.File(summary["path"]) as h5:
        stored = h5["echo"][0].astype(np.complex128)

    scs = scene["nr"]["scs_khz"]
    expected = np.zeros(N_FFT, dtype=np.complex128)
    for _, row in key_subset.iterrows():
        echo = synth_echo_row(
            beacon, float(row["tau_s"]), float(row["alpha_mag"]),
            float(row["alpha_phase_rad"]), scs,
        )
        sig_power = float(np.mean(np.abs(echo) ** 2))
        tgt_seed_offset = int(hashlib.sha256(row["target_id"].encode()).hexdigest()[:8], 16) % (2**30)
        seed = int(scene["seed"]) + tgt_seed_offset + int(round(float(row["t_sec"]) * 1000))
        expected += echo + make_noise(N_FFT, sig_power, scene["channel"]["snr_db"], seed=seed)

    assert np.max(np.abs(stored - expected)) < 1e-5  # complex64 storage rounding


def test_iq_noise_respects_scene_snr(beacon, key, scene):
    """The synthesized record's echo-to-noise ratio realises scene snr_db."""
    row = key.iloc[0]
    scs = scene["nr"]["scs_khz"]
    echo = synth_echo_row(
        beacon, float(row["tau_s"]), float(row["alpha_mag"]),
        float(row["alpha_phase_rad"]), scs,
    )
    sig_power = float(np.mean(np.abs(echo) ** 2))
    noise = make_noise(N_FFT, sig_power, scene["channel"]["snr_db"], seed=42)
    measured = sig_power / float(np.mean(np.abs(noise) ** 2))
    assert measured == pytest.approx(10 ** (scene["channel"]["snr_db"] / 10), rel=0.05)
