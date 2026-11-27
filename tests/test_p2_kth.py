"""Phase 2 acceptance tests — KTH 77 GHz FMCW ingestion.

The real record is not required: every test builds a small object-array
fixture that follows the published ReadMe layout (130x6 cell matrix,
1280 x N complex segments). The safe-loader test proves that a hostile
pickle global is refused before it can run.
"""

from __future__ import annotations

import os
import pickle
import struct

import numpy as np
import pytest

from echoeye.datasets import kth

RNG = np.random.default_rng(42)
BIN_HZ = kth.KTH_FS_SLOW_HZ / kth.KTH_AZIMUTH_SAMPLES


def _one_segment(tone_hz: float | None = None) -> np.ndarray:
    seg = (RNG.normal(size=(5, 256)) + 1j * RNG.normal(size=(5, 256))) * 1e-2
    if tone_hz is not None:
        t = np.arange(256) / kth.KTH_FS_SLOW_HZ
        seg[2] += np.exp(1j * 2 * np.pi * tone_hz * t)
    return seg


def _row(label: str, n: int, range_m, tone_hz: float | None = None) -> list:
    segments = [_one_segment(tone_hz) for _ in range(n)]
    matrix = np.concatenate([s.reshape(-1, 1) for s in segments], axis=1)
    split = np.array([1, 2, 3, 3, 1])[:n]
    edge = np.zeros(n, dtype=int)
    edge[-1] = 1
    return [label, matrix, range_m, np.arange(n) * 0.1, split, edge]


def _write_fixture(path, rows: list[list]) -> None:
    arr = np.empty((len(rows), 6), dtype=object)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            arr[i, j] = value
    np.save(path, arr, allow_pickle=True)


@pytest.fixture()
def kth_file(tmp_path):
    path = tmp_path / "kth_fixture.npy"
    _write_fixture(
        path,
        [
            _row("D1", 4, 20.0, tone_hz=1000.0),
            _row("seagull", 3, np.array([10.0, 10.5, 11.0])),
            _row("CR", 2, 5.0),
        ],
    )
    return path


def test_load_kth_validates_the_cell_matrix(kth_file):
    arr = kth.load_kth(kth_file)
    assert arr.shape == (3, 6)
    assert arr[0, 0] == "D1"


def test_manifest_contract_columns(kth_file):
    df = kth.build_manifest(kth_file)
    assert list(df.columns) == [
        "sample_id",
        "source_dataset",
        "radar_type",
        "row",
        "segment_index",
        "label",
        "target_class",
        "model",
        "range_m",
        "time_s",
        "split",
        "edge",
        "fc_hz",
        "bandwidth_hz",
        "range_resolution_m",
        "prf_hz",
        "fs_slow_hz",
        "segment_duration_s",
        "domain_gap_note",
    ]
    assert len(df) == 9
    assert df["source_dataset"].eq(kth.KTH_SOURCE).all()
    assert df["radar_type"].eq(kth.KTH_RADAR_TYPE).all()
    assert df["fc_hz"].eq(kth.KTH_FC_HZ).all()
    assert df["split"].value_counts().to_dict() == {"train": 3, "val": 3, "test": 3}
    assert df["domain_gap_note"].str.contains("77 GHz").all()
    assert df["domain_gap_note"].str.contains("5G").all()
    assert df["sample_id"].is_unique


def test_scalar_range_broadcasts_over_segments(kth_file):
    df = kth.build_manifest(kth_file)
    d1 = df[df["label"] == "D1"]
    assert len(d1) == 4
    assert np.allclose(d1["range_m"], 20.0)
    gull = df[df["label"] == "seagull"]
    assert np.allclose(gull["range_m"], [10.0, 10.5, 11.0])


def test_iter_samples_shapes_and_ids(kth_file):
    samples = list(kth.iter_samples(kth_file))
    assert len(samples) == 9
    assert all(s.segment.shape == (5, 256) for s in samples)
    assert len({s.sample_id for s in samples}) == 9
    assert {s.target_class for s in samples} == {"drone", "bird", "corner_reflector"}
    assert samples[0].sample_id == "KTH-r000-s00000"
    assert samples[-1].edge is True


def test_label_filter(kth_file):
    birds = list(kth.iter_samples(kth_file, labels={"seagull"}))
    assert len(birds) == 3
    assert all(s.target_class == "bird" for s in birds)


def test_unknown_label_is_rejected(kth_file):
    arr = kth.load_kth(kth_file)
    bad = arr.copy()
    bad[0, 0] = "ufo"
    with pytest.raises(ValueError, match="unknown KTH label"):
        list(kth.iter_samples(bad))


def test_bad_segment_shape_is_rejected(kth_file):
    arr = kth.load_kth(kth_file)
    bad = arr.copy()
    bad[0, 1] = np.zeros((1000, 2), dtype=complex)
    with pytest.raises(ValueError, match="segment matrix"):
        list(kth.iter_samples(bad))


def test_range_doppler_peak_lands_on_the_injected_tone(kth_file):
    seg = _one_segment(tone_hz=1000.0)
    rd = kth.range_doppler(seg, range_center_m=20.0)
    r, d, range_m, doppler_hz = rd.peak()
    assert r == 2
    assert range_m == 20.0
    assert abs(doppler_hz - 1000.0) <= BIN_HZ / 2


def test_range_axis_is_centred_on_the_supplied_range():
    rd = kth.range_doppler(_one_segment(), range_center_m=42.0)
    assert np.allclose(rd.range_m, [40.0, 41.0, 42.0, 43.0, 44.0])
    assert np.all(np.diff(rd.doppler_hz) > 0)
    assert rd.doppler_hz[0] == pytest.approx(-kth.KTH_FS_SLOW_HZ / 2)
    assert rd.doppler_hz[-1] == pytest.approx(kth.KTH_FS_SLOW_HZ / 2 - BIN_HZ)
    assert rd.power_db.shape == (5, 256)


def test_doppler_spectrum_for_one_range_cell():
    freq, power = kth.doppler_spectrum(_one_segment(tone_hz=1000.0), range_cell=2)
    assert freq.shape == (256,)
    assert abs(freq[np.argmax(power)] - 1000.0) <= BIN_HZ / 2


def test_unsupported_window_is_rejected():
    with pytest.raises(ValueError, match="unsupported window"):
        kth.range_doppler(_one_segment(), range_center_m=10.0, window="blackman")


def test_restricted_loader_refuses_arbitrary_globals(tmp_path):
    marker = tmp_path / "pwned.txt"

    class _Evil:
        def __reduce__(self):
            return (os.system, (f'echo pwned > "{marker}"',))

    arr = np.empty((1,), dtype=object)
    arr[0] = _Evil()
    path = tmp_path / "evil.npy"
    np.save(path, arr, allow_pickle=True)

    with pytest.raises(pickle.UnpicklingError, match="not in the allow-list"):
        kth.restricted_load_object_npy(path)
    assert not marker.exists()


def test_restricted_loader_rejects_non_object_arrays(tmp_path):
    path = tmp_path / "plain.npy"
    np.save(path, np.zeros((2, 2), dtype=float))
    with pytest.raises(ValueError, match="expected an object array"):
        kth.restricted_load_object_npy(path)


def test_read_header_rejects_non_npy(tmp_path):
    path = tmp_path / "not.npy"
    path.write_text("not a numpy file", encoding="utf-8")
    with pytest.raises(ValueError, match="not a .npy"):
        kth.read_npy_header(path)


def test_read_header_supports_version_2(tmp_path, kth_file):
    raw = kth_file.read_bytes()
    header_len = struct.unpack("<H", raw[8:10])[0]
    header = raw[10 : 10 + header_len]
    data = raw[10 + header_len :]
    v2 = raw[:6] + b"\x02\x00" + struct.pack("<I", header_len) + header + data
    path = tmp_path / "v2.npy"
    path.write_bytes(v2)

    parsed, offset = kth.read_npy_header(path)
    assert parsed["descr"] == "|O"
    assert offset == 12 + header_len
    assert kth.restricted_load_object_npy(path).shape == (3, 6)
