"""Phase 3 acceptance tests — KTH Doppler features and evidence contract."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from echoeye.datasets import kth
from echoeye.microdoppler import kth_features as kf

RNG = np.random.default_rng(11)
N = kth.KTH_AZIMUTH_SAMPLES


def _tone_segment(tone_hz: float | None, cell: int = 2, amplitude: float = 1.0) -> np.ndarray:
    seg = (RNG.normal(size=(5, N)) + 1j * RNG.normal(size=(5, N))) * 1e-3
    if tone_hz is not None:
        t = np.arange(N) / kth.KTH_FS_SLOW_HZ
        seg[cell] += amplitude * np.exp(1j * 2 * np.pi * tone_hz * t)
    return seg


def _row(label: str, segments: list[np.ndarray], splits: list[int]) -> list:
    matrix = np.concatenate([s.reshape(-1, 1) for s in segments], axis=1)
    n = len(segments)
    edge = np.zeros(n, dtype=int)
    edge[-1] = 1
    return [label, matrix, 20.0, np.arange(n) * 0.1, np.asarray(splits, dtype=int), edge]


def _write_fixture(path, rows: list[list]) -> None:
    arr = np.empty((len(rows), 6), dtype=object)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            arr[i, j] = value
    np.save(path, arr, allow_pickle=True)


@pytest.fixture()
def tone_file(tmp_path):
    path = tmp_path / "kth_tones.npy"
    _write_fixture(
        path,
        [
            _row(
                "D1",
                [
                    _tone_segment(1000.0, cell=2),
                    _tone_segment(1000.0, cell=2),
                    _tone_segment(1000.0, cell=2),
                ],
                splits=[1, 1, 3],
            ),
            _row(
                "seagull",
                [
                    _tone_segment(-1500.0, cell=0),
                    _tone_segment(-1500.0, cell=0),
                    _tone_segment(-1500.0, cell=0),
                ],
                splits=[2, 2, 3],
            ),
        ],
    )
    return path


def test_doppler_power_db_shape_and_peak():
    seg = _tone_segment(1000.0, cell=2)
    power = kf.doppler_power_db(seg)
    assert power.shape == (5, N)
    f = np.fft.fftshift(np.fft.fftfreq(N, d=1.0 / kth.KTH_FS_SLOW_HZ))
    peak_hz = f[int(np.argmax(power[2]))]
    assert abs(peak_hz - 1000.0) <= kth.KTH_FS_SLOW_HZ / N


def test_negative_tone_centroid_is_negative():
    seg = _tone_segment(-1500.0, cell=2)
    feats = kf.segment_features(seg)
    assert feats["center_doppler_centroid_hz"] < 0
    assert feats["center_peak_doppler_hz"] < 0


def test_max_power_cell_selects_the_toned_cell():
    seg = _tone_segment(800.0, cell=0)
    power = kf.doppler_power_db(seg)
    assert kf.select_range_cell(power, "center") == 2
    assert kf.select_range_cell(power, "max_power") == 0


def test_segment_features_contract_keys():
    feats = kf.segment_features(_tone_segment(1000.0))
    for name in kf.CENTER_FEATURES + kf.MAXPOWER_FEATURES:
        assert name in feats
        assert np.isfinite(feats[name])
    assert feats["center_range_cell"] == 2
    assert 0 <= feats["center_doppler_entropy"] <= 1
    assert 0 <= feats["center_spectral_flatness"] <= 1
    assert feats["center_snr_db"] > 0


def test_pure_tone_is_more_structured_than_noise():
    tone = kf.segment_features(_tone_segment(1000.0))
    noise = kf.segment_features(_tone_segment(None))
    assert tone["center_doppler_entropy"] < noise["center_doppler_entropy"]
    assert tone["center_spectral_flatness"] < noise["center_spectral_flatness"]


def test_invalid_range_policy_is_rejected():
    power = kf.doppler_power_db(_tone_segment(1000.0))
    with pytest.raises(ValueError, match="range-cell policy"):
        kf.select_range_cell(power, "bogus")


def test_extract_features_writes_contract(tmp_path, tone_file):
    out = tmp_path / "processed"
    result = kf.extract_features(tone_file, out, progress_every=0)
    assert result["n_segments"] == 6
    for key in ("features", "index", "spectra", "contract"):
        assert result[key].exists()

    features = pd.read_parquet(result["features"])
    assert len(features) == 6
    assert list(features.columns) == kf.FEATURE_COLUMNS
    assert features["sample_id"].is_unique
    assert features["data_status"].eq("MEASURED").all()
    assert features["gate_status"].eq("PRE_GATE_OWNER_DECISION").all()
    assert features["official_e07_signoff"].eq(False).all()
    assert features["domain_gap_note"].str.contains("77 GHz").all()
    assert features["split"].value_counts().to_dict() == {"test": 2, "train": 2, "val": 2}
    assert features["edge"].sum() == 2

    index = pd.read_parquet(result["index"])
    assert index["spectrum_row"].tolist() == list(range(6))
    assert index["sample_id"].tolist() == features["sample_id"].tolist()

    spectra = np.load(result["spectra"], mmap_mode="r")
    assert spectra.shape == (6, N)
    assert spectra.dtype == np.float32

    contract = json.loads(result["contract"].read_text(encoding="utf-8"))
    assert contract["data_status"] == "MEASURED"
    assert contract["gate_status"] == "PRE_GATE_OWNER_DECISION"
    assert contract["counts"] == {"rows": 2, "segments": 6}
    assert "77 GHz" in contract["domain_gap_note"]
    assert contract["hashes"]["features_sha256"] == result["features_sha256"]


def test_extract_features_is_deterministic(tmp_path, tone_file):
    first = kf.extract_features(tone_file, tmp_path / "a", progress_every=0)
    second = kf.extract_features(tone_file, tmp_path / "b", progress_every=0)
    assert first["features_sha256"] == second["features_sha256"]
    a = np.load(first["spectra"])
    b = np.load(second["spectra"])
    assert np.array_equal(a, b)


def test_canonical_hash_changes_with_a_feature(tmp_path, tone_file):
    result = kf.extract_features(tone_file, tmp_path / "c", progress_every=0)
    df = pd.read_parquet(result["features"])
    before = kf.canonical_features_hash(df)
    df.loc[0, "center_doppler_centroid_hz"] += 1.0
    assert kf.canonical_features_hash(df) != before


def test_empty_source_is_rejected(tmp_path):
    path = tmp_path / "empty.npy"
    arr = np.empty((0, 6), dtype=object)
    np.save(path, arr, allow_pickle=True)
    with pytest.raises(ValueError, match="non-empty Nx6 cell matrix"):
        kf.extract_features(path, tmp_path / "out")
