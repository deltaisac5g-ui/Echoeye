"""S9 acceptance tests — Micro-Doppler / STFT (SIM-05).

TDD per tdd-pro skill: this file was written FIRST (red), then
src/echoeye/microdoppler/ was implemented to turn it green.

Plan gates (PLAN_COMPLETE, SIM-05):
- STFT correctness on a known tone (centroid within ±5 Hz)
- rotor vs no-rotor ablation: bandwidth & entropy clearly larger with rotor
- RPM scaling: f_BPF moves proportionally
- features contract for the AI track (schema + parquet round-trip)
- domain gap documented (synthetic 5G NR ≠ KTH 77GHz FMCW)

Physics (locked in scene.yaml / nr_config.yaml):
- fs_slow = 1000 Hz (1 ms slow-time grid), Nyquist ±500 Hz
- f_BPF = N_blades × RPM / 60 = 2 × 6000 / 60 = 200 Hz
- harmonics within ±500 Hz: 1×f_BPF (200) and 2×f_BPF (400); 3× (600) aliases
- official target Doppler: +182.5 Hz (median of the S6/S4 answer key)
- STFT time axis = window CENTER (scipy convention): t[0] = nperseg/2 / fs
"""
from pathlib import Path

import numpy as np
import pytest

from echoeye.microdoppler.stft import (
    FS_SLOW,
    F_BPF,
    spectrogram,
    spectral_bandwidth,
    spectral_centroid,
    spectral_entropy,
    synth_no_rotor,
    synth_rotor,
)
from echoeye.microdoppler.features import (
    build_features,
    recording_for_label,
    split_for_label,
    write_features_parquet,
)

TOL_CENTROID_HZ = 5.0


@pytest.fixture(scope="module")
def tone_300hz():
    """A pure complex tone at +300 Hz on the slow-time grid (within ±500)."""
    t = np.arange(2000) / FS_SLOW
    return np.exp(2j * np.pi * 300.0 * t)


# ─────────────────────────────────────────────────────────────────────────────
# STFT correctness (plan gate: centroid within ±5 Hz on a known tone)
# ─────────────────────────────────────────────────────────────────────────────

def test_spectrogram_shape_and_frequency_axis(tone_300hz):
    """(freq, time, S) shape follows nperseg/overlap; fs_slow sets the axis;
    t = window CENTER (scipy convention)."""
    f, t, S = spectrogram(tone_300hz, FS_SLOW, nperseg=256, overlap=128)
    assert S.shape == (len(f), len(t))
    assert f.max() <= FS_SLOW / 2 + 1e-9          # Nyquist ±500 Hz
    assert f.min() >= -FS_SLOW / 2 - 1e-9
    assert t[0] == pytest.approx((256 / 2) / FS_SLOW, abs=1e-9)


def test_centroid_of_known_tone_within_plan_tolerance(tone_300hz):
    """Plan gate: known tone → centroid within ±5 Hz."""
    f, _, S = spectrogram(tone_300hz, FS_SLOW, nperseg=256, overlap=128)
    c = spectral_centroid(f, S)
    assert abs(c - 300.0) <= TOL_CENTROID_HZ


def test_bandwidth_near_zero_for_pure_tone(tone_300hz):
    """A pure tone has (almost) no spread around its centroid."""
    f, _, S = spectrogram(tone_300hz, FS_SLOW, nperseg=256, overlap=128)
    bw = spectral_bandwidth(f, S)
    assert bw <= 10.0          # Hz — resolution-limited, not spread


def test_entropy_low_for_tone_high_for_noise():
    """Entropy separates structure (tone ≈ 0) from chaos (noise ≈ 1)."""
    rng = np.random.default_rng(42)
    t = np.arange(2000) / FS_SLOW
    tone = np.exp(2j * np.pi * 200.0 * t)
    noise = (rng.standard_normal(2000) + 1j * rng.standard_normal(2000)) / np.sqrt(2)

    _, _, S_tone = spectrogram(tone, FS_SLOW)
    _, _, S_noise = spectrogram(noise, FS_SLOW)
    e_tone = spectral_entropy(S_tone)
    e_noise = spectral_entropy(S_noise)
    assert e_tone < 0.3
    assert e_noise > 0.9


# ─────────────────────────────────────────────────────────────────────────────
# Rotor model (plan: f_BPF = N_blades × RPM/60, sidebands at fD ± k·f_BPF)
# ─────────────────────────────────────────────────────────────────────────────

FD_OFFICIAL = 182.5       # Hz — median of the S4/S6 answer key (plan p.13)


def test_synth_rotor_has_sidebands_at_plan_frequencies():
    """fD ± k·f_BPF lines exist: 182.5 ± 200 → −17.5 / +382.5 (within ±500).

    Sidebands are judged against the NOISE FLOOR (percentile of off-line
    power) — not against the carrier (the carrier is always dominant).
    """
    sig = synth_rotor(f_doppler_hz=FD_OFFICIAL, f_bpf_hz=F_BPF,
                      fs_slow=FS_SLOW, n_samples=2000, harmonics=2)
    f, _, S = spectrogram(sig, FS_SLOW)
    power = S.mean(axis=1)
    fD = f[np.argmax(power)]
    assert abs(fD - FD_OFFICIAL) <= TOL_CENTROID_HZ

    # noise floor: everything outside the known lines (carrier + sidebands)
    off_mask = np.ones_like(power, dtype=bool)
    off_mask[np.abs(f - FD_OFFICIAL) <= 15.0] = False
    for k in (1, 2):
        for side in (+1, -1):
            sb = FD_OFFICIAL + side * k * F_BPF
            if abs(sb) <= FS_SLOW / 2:
                off_mask[np.abs(f - sb) <= 15.0] = False
    noise_floor = np.percentile(power[off_mask], 75)

    for k in (1, 2):
        for side in (+1, -1):
            target = FD_OFFICIAL + side * k * F_BPF
            if abs(target) > FS_SLOW / 2:      # aliasing zone — out of window
                continue
            band = np.abs(f - target) <= 5.0
            assert band.any(), f"missing sideband at {target:.1f} Hz"
            band_power = power[band].max()
            assert band_power > noise_floor, (
                f"sideband at {target:.1f} Hz ({band_power:.1f}) "
                f"≤ noise floor ({noise_floor:.1f})"
            )


def test_synth_no_rotor_has_single_carrier():
    """no-rotor baseline: energy concentrated at fD only (for a fair ablation)."""
    sig = synth_no_rotor(f_doppler_hz=FD_OFFICIAL, fs_slow=FS_SLOW, n_samples=2000)
    f, _, S = spectrogram(sig, FS_SLOW)
    power = S.mean(axis=1)
    fD = f[np.argmax(power)]
    assert abs(fD - FD_OFFICIAL) <= TOL_CENTROID_HZ
    sideband_zone = np.abs(f - FD_OFFICIAL - F_BPF) <= 10.0
    carrier_zone = np.abs(f - FD_OFFICIAL) <= 5.0
    assert power[carrier_zone].max() > power[sideband_zone].max()


def test_rotor_vs_no_rotor_ablation_is_clear():
    """Plan gate: bandwidth & entropy clearly larger with the rotor (same block)."""
    kw = dict(fs_slow=FS_SLOW, n_samples=2000)
    rotor = synth_rotor(f_doppler_hz=FD_OFFICIAL, f_bpf_hz=F_BPF, **kw)
    no_rotor = synth_no_rotor(f_doppler_hz=FD_OFFICIAL, **kw)

    f_r, _, S_r = spectrogram(rotor, FS_SLOW)
    f_n, _, S_n = spectrogram(no_rotor, FS_SLOW)
    bw_r = spectral_bandwidth(f_r, S_r)
    bw_n = spectral_bandwidth(f_n, S_n)
    e_r = spectral_entropy(S_r)
    e_n = spectral_entropy(S_n)

    assert bw_r > 2 * bw_n, f"rotor BW {bw_r:.1f} vs {bw_n:.1f}"
    assert e_r > e_n


def test_rpm_scaling_moves_f_bpf_proportionally():
    """RPM 6000 → 3000 must move the measured sideband 200 → 100 Hz (plan gate)."""
    sig_full = synth_rotor(f_doppler_hz=0.0, f_bpf_hz=F_BPF,
                           fs_slow=FS_SLOW, n_samples=2000, harmonics=1)
    sig_half = synth_rotor(f_doppler_hz=0.0, f_bpf_hz=F_BPF / 2,
                           fs_slow=FS_SLOW, n_samples=2000, harmonics=1)
    f, _, S_full = spectrogram(sig_full, FS_SLOW)
    _, _, S_half = spectrogram(sig_half, FS_SLOW)
    power_full = S_full.mean(axis=1)
    power_half = S_half.mean(axis=1)

    def sideband_peak(power):
        p = power.copy()
        p[np.abs(f) <= 10.0] = 0.0      # mask the carrier at fD=0
        return f[np.argmax(p)]

    sb_full = abs(sideband_peak(power_full))
    sb_half = abs(sideband_peak(power_half))
    assert sb_full == pytest.approx(F_BPF, abs=5.0)
    assert sb_half == pytest.approx(F_BPF / 2, abs=5.0)


# ─────────────────────────────────────────────────────────────────────────────
# Features contract (AI evidence — after the simulation gate)
# ─────────────────────────────────────────────────────────────────────────────

CONTRACT_FIELDS = (
    "sample_id", "source_dataset", "recording_id", "flight_id",
    "radar_type", "fc_hz", "nperseg", "overlap", "fs_slow",
    "feature_path", "label", "quality", "split",
)


def test_features_contract_fields(tmp_path):
    """The AI contract carries every plan field (SIM-05 deliverable)."""
    f, _, S = spectrogram(synth_rotor(f_doppler_hz=FD_OFFICIAL, f_bpf_hz=F_BPF,
                                      fs_slow=FS_SLOW, n_samples=2000), FS_SLOW)
    feat = build_features(
        S=S, f_axis=f, sample_id="S-0001-rotor-01", recording_id="iq_L2",
        label="rotor", split="train", out_dir=tmp_path,
        nperseg=256, overlap=128,
    )
    for field in CONTRACT_FIELDS:
        assert field in feat, f"missing contract field: {field}"
    assert feat["source_dataset"] == "synthetic_5g_nr"
    assert feat["fc_hz"] == pytest.approx(3.75e9)
    assert (tmp_path / feat["feature_path"]).exists()


def test_features_parquet_roundtrip(tmp_path):
    """features.parquet writes via pyarrow and reads back with the contract
    fields present (extra analytic fields — centroid/bandwidth/entropy —
    are allowed on top of the contract)."""
    f, _, S = spectrogram(synth_no_rotor(f_doppler_hz=FD_OFFICIAL,
                                         fs_slow=FS_SLOW, n_samples=2000), FS_SLOW)
    feat = build_features(S=S, f_axis=f, sample_id="S-0001-clean-01",
                          recording_id="iq_L2", label="no_rotor", split="test",
                          out_dir=tmp_path, nperseg=256, overlap=128)
    pq = write_features_parquet([feat], tmp_path / "features.parquet")
    import pandas as pd
    df = pd.read_parquet(pq)
    assert set(CONTRACT_FIELDS).issubset(set(df.columns))
    assert df.iloc[0]["label"] == "no_rotor"
    assert df.iloc[0]["radar_type"] == "synthetic_5g_nr"


def test_domain_gap_note_is_mandatory():
    """Domain gap (synthetic 5G NR ≠ KTH 77GHz FMCW) must ship with the contract."""
    from echoeye.microdoppler import DOMAIN_GAP_NOTE
    assert "KTH" in DOMAIN_GAP_NOTE and "5G" in DOMAIN_GAP_NOTE
    assert "77" in DOMAIN_GAP_NOTE and "FMCW" in DOMAIN_GAP_NOTE


# ─────────────────────────────────────────────────────────────────────────────
# Regression guards (from bug-hunt review 2026-11-20 — findings fixed)
# ─────────────────────────────────────────────────────────────────────────────

def test_negative_overlap_raises():
    """bug-hunt finding: negative overlap created silent gaps between frames."""
    x = np.zeros(1000, dtype=complex)
    with pytest.raises(ValueError, match="overlap must be >= 0"):
        spectrogram(x, FS_SLOW, nperseg=256, overlap=-10)


def test_write_features_parquet_empty_rows_raises():
    """bug-hunt finding: empty rows wrote an empty-column parquet silently."""
    with pytest.raises(ValueError, match="no feature rows"):
        write_features_parquet([], "should_not_exist.parquet")


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 contract hygiene (actual fs_slow, rotor fields, explicit split)
# ─────────────────────────────────────────────────────────────────────────────

def test_phase2_feature_contract_records_actual_values(tmp_path):
    """The contract carries the ACTUAL fs_slow and the rotor parameters."""
    f, _, S = spectrogram(synth_no_rotor(f_doppler_hz=FD_OFFICIAL,
                                         fs_slow=FS_SLOW, n_samples=2000), FS_SLOW)
    feat = build_features(
        S=S, f_axis=f, sample_id="S-0001-rotor-p2", recording_id="synth",
        label="rotor", split="train", out_dir=tmp_path,
        fs_slow=2000.0, f_bpf_hz=100.0, rotor_blades=2, rotor_rpm=3000.0,
        blade_radius_m=0.06, pitch_deg=15.0, window="hann",
    )
    assert feat["fs_slow"] == 2000.0
    assert feat["f_bpf_hz"] == 100.0
    assert feat["rotor_blades"] == 2
    assert feat["rotor_rpm"] == 3000.0
    assert feat["blade_radius_m"] == 0.06
    assert feat["pitch_deg"] == 15.0
    assert feat["window"] == "hann"


def test_label_split_is_explicit_not_substring():
    """Regression: `"rotor" in "no_rotor"` silently put the baseline in train."""
    assert split_for_label("rotor") == "train"
    assert split_for_label("no_rotor") == "train"
    assert split_for_label("real") == "test"
    assert recording_for_label("rotor") == "synth"
    assert recording_for_label("no_rotor") == "synth"
    assert recording_for_label("real") == "iq_L2"


def test_spectrogram_window_option(tone_300hz):
    _, _, hann_default = spectrogram(tone_300hz, FS_SLOW)
    _, _, hann_explicit = spectrogram(tone_300hz, FS_SLOW, window="hann")
    _, _, rectangular = spectrogram(tone_300hz, FS_SLOW, window="none")
    assert np.array_equal(hann_default, hann_explicit)
    assert not np.array_equal(hann_default, rectangular)
    with pytest.raises(ValueError, match="unsupported window"):
        spectrogram(tone_300hz, FS_SLOW, window="blackman")
