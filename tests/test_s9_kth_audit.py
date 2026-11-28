"""Phase 3 acceptance tests — KTH audit and split-leakage evidence.

Fixtures follow the published ReadMe layout (130x6 cell matrix, 1280 x N
complex segments) but stay tiny; the real 1.6 GB record is not required.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from echoeye.datasets import kth
from echoeye.datasets import kth_audit

RNG = np.random.default_rng(7)


def _segment() -> np.ndarray:
    shape = (kth.KTH_RANGE_CELLS, kth.KTH_AZIMUTH_SAMPLES)
    return (RNG.normal(size=shape) + 1j * RNG.normal(size=shape)) * 1e-2


def _row(
    label: str,
    n: int,
    *,
    splits: list[int] | None = None,
    edge_last: bool = True,
    range_m: float = 20.0,
) -> list:
    segments = [_segment() for _ in range(n)]
    matrix = np.concatenate([s.reshape(-1, 1) for s in segments], axis=1)
    split = np.asarray(splits if splits is not None else [1, 2, 3, 3, 1][:n], dtype=int)
    edge = np.zeros(n, dtype=int)
    if edge_last and n:
        edge[-1] = 1
    return [label, matrix, range_m, np.arange(n) * 0.1, split, edge]


def _write_fixture(path, rows: list[list]) -> None:
    arr = np.empty((len(rows), 6), dtype=object)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            arr[i, j] = value
    np.save(path, arr, allow_pickle=True)


@pytest.fixture()
def clean_file(tmp_path):
    path = tmp_path / "kth_clean.npy"
    _write_fixture(
        path,
        [
            _row("D1", 4, splits=[1, 1, 1, 1]),
            _row("seagull", 3, splits=[2, 2, 2]),
            _row("human_walk", 2, splits=[3, 3]),
        ],
    )
    return path


@pytest.fixture()
def leaky_file(tmp_path):
    path = tmp_path / "kth_leaky.npy"
    _write_fixture(
        path,
        [
            _row("D1", 4, splits=[1, 3, 1, 3]),
            _row("seagull", 2, splits=[2, 2]),
        ],
    )
    return path


def test_audit_clean_fixture_counts(clean_file):
    audit = kth_audit.audit_kth(clean_file, compute_md5=False)
    assert audit["rows"] == 3
    assert audit["segments"] == 9
    assert audit["segments_per_row"] == {"min": 2, "max": 4, "mean": 3.0, "empty_rows": 0}
    assert audit["labels"]["by_segment"] == {"D1": 4, "seagull": 3, "human_walk": 2}
    assert audit["target_classes"]["by_segment"] == {"drone": 4, "bird": 3, "human": 2}
    assert audit["splits"]["by_segment"] == {"test": 2, "train": 4, "val": 3}
    assert audit["splits"]["rows_by_split"] == {"test": 1, "train": 1, "val": 1}
    assert audit["leakage_detected"] is False
    assert audit["splits"]["rows_spanning_multiple_splits"] == 0
    assert audit["edge"]["segments"] == 3
    assert audit["data_status"] == "MEASURED"
    assert audit["gate_status"] == "PRE_GATE_OWNER_DECISION"
    assert audit["official_e07_signoff"] is False
    assert "77 GHz" in audit["domain_gap_note"]


def test_audit_detects_split_leakage(leaky_file):
    audit = kth_audit.audit_kth(leaky_file, compute_md5=False)
    assert audit["leakage_detected"] is True
    assert audit["splits"]["rows_spanning_multiple_splits"] == 1
    assert audit["splits"]["row_ids_spanning_multiple_splits"] == [0]
    assert audit["split_policy"]["sensitivity_required"] is True
    assert any("split leakage" in warning for warning in audit["warnings"])


def test_audit_ndarray_matches_path(clean_file):
    from_path = kth_audit.audit_kth(clean_file, compute_md5=False)
    arr = kth.load_kth(clean_file)
    from_memory = kth_audit.audit_kth(arr)
    assert from_path["rows"] == from_memory["rows"]
    assert from_path["segments"] == from_memory["segments"]
    assert from_path["labels"] == from_memory["labels"]
    assert from_path["splits"] == from_memory["splits"]


def test_audit_range_and_time_stats(clean_file):
    audit = kth_audit.audit_kth(clean_file, compute_md5=False)
    assert audit["range_m"]["min"] == 20.0
    assert audit["range_m"]["max"] == 20.0
    assert audit["time_s"]["step_median"] == pytest.approx(0.1)
    assert audit["time_s"]["step_max"] == pytest.approx(0.1)
    assert audit["time_s"]["span_max"] == pytest.approx(0.3)


def test_audit_manifest_bundle(tmp_path, clean_file):
    out = tmp_path / "processed"
    paths = kth_audit.write_audit_bundle(clean_file, out)
    assert paths["audit"].exists()
    assert paths["manifest"].exists()

    payload = json.loads(paths["audit"].read_text(encoding="utf-8"))
    assert payload["rows"] == 3

    import pandas as pd

    manifest = pd.read_parquet(paths["manifest"])
    assert len(manifest) == 9
    assert manifest["data_status"].eq("MEASURED").all()
    assert manifest["gate_status"].eq("PRE_GATE_OWNER_DECISION").all()
    assert manifest["sample_id"].is_unique


def test_md5sum_matches_hashlib(tmp_path):
    path = tmp_path / "blob.bin"
    payload = b"echoeye" * 1234
    path.write_bytes(payload)
    assert kth_audit.md5sum(path) == hashlib.md5(payload).hexdigest()


def test_audit_warns_on_cr_and_low_support(tmp_path):
    path = tmp_path / "kth_cr.npy"
    _write_fixture(path, [_row("CR", 2, splits=[3, 3]), _row("D1", 2, splits=[1, 1])])
    audit = kth_audit.audit_kth(path, compute_md5=False)
    assert audit["target_classes"]["by_segment"]["corner_reflector"] == 2
    joined = " | ".join(audit["warnings"])
    assert "corner-reflector" in joined
    assert "low class support" in joined


def test_audit_max_rows(clean_file):
    audit = kth_audit.audit_kth(clean_file, max_rows=1, compute_md5=False)
    assert audit["rows"] == 1
    assert audit["segments"] == 4
    assert audit["labels"]["by_segment"] == {"D1": 4}


def test_parse_row_accepts_published_column_shapes(tmp_path):
    """The real record stores label as array(['D1']) and Nx1 side columns."""
    path = tmp_path / "kth_published_shapes.npy"
    segments = [_segment(), _segment()]
    matrix = np.concatenate([s.reshape(-1, 1) for s in segments], axis=1)
    published_row = [
        np.asarray(["D1"]),
        matrix,
        np.full((2, 1), 62.26),
        np.asarray([[0.04], [0.14]]),
        np.asarray([[1], [3]], dtype=np.uint8),
        np.asarray([[0], [0]], dtype=np.uint8),
    ]
    arr = np.empty((1, 6), dtype=object)
    for j, value in enumerate(published_row):
        arr[0, j] = value
    np.save(path, arr, allow_pickle=True)

    audit = kth_audit.audit_kth(path, compute_md5=False)
    assert audit["rows"] == 1
    assert audit["segments"] == 2
    assert audit["labels"]["by_segment"] == {"D1": 2}
    assert audit["range_m"]["mean"] == 62.26
    assert audit["leakage_detected"] is True


def test_fortran_ordered_cell_matrix_loads(tmp_path):
    """The published KTH record is Fortran-ordered; the loader must accept it."""
    path = tmp_path / "kth_fortran.npy"
    rows = [
        _row("D1", 2, splits=[1, 1]),
        _row("seagull", 2, splits=[3, 3]),
    ]
    arr = np.empty((len(rows), 6), dtype=object, order="F")
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            arr[i, j] = value
    np.save(path, arr, allow_pickle=True)

    header, _ = kth.read_npy_header(path)
    assert header["fortran_order"] is True

    loaded = kth.load_kth(path)
    assert loaded.shape == (2, 6)
    assert loaded[0, 0] == "D1"
    assert loaded[1, 0] == "seagull"
    assert np.shape(loaded[1, 1]) == (1280, 2)
