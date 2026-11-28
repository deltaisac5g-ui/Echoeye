"""Phase 2 — KTH 77 GHz FMCW dataset ingestion.

The Zenodo record (5896641, v2.0) stores a 130x6 object cell matrix as a
``.npy`` file. Each row is one measurement:

    col 0  label (string)
    col 1  1280 x N complex scan segments (5 range cells x 256 azimuth)
    col 2  range to the centre range cell, metres
    col 3  time to the segment centre, seconds
    col 4  split (1 = train, 2 = val, 3 = test)
    col 5  edge flag (target close to the field-of-view edge)

Security: the file is a pickle. ``numpy.load(allow_pickle=True)`` would
execute whatever opcodes it contains, so this module resolves only numpy's
array reconstruction API through a whitelist-restricted Unpickler.

Domain gap: KTH is an active monostatic 77 GHz FMCW radar with a
mechanically scanning antenna; EchoEye is a passive bistatic 5G-NR radar at
3.75 GHz. Same micro-Doppler physics, different radar — never claim
equivalence.
"""

from __future__ import annotations

import ast
import pickle
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Radar and sampling constants (ReadMe.txt, v2.0)
# --------------------------------------------------------------------------
KTH_FC_HZ = 77e9
KTH_BANDWIDTH_HZ = 160e6
KTH_RANGE_RESOLUTION_M = 1.0
KTH_PRF_HZ = 17_000.0
KTH_RANGE_CELLS = 5
KTH_AZIMUTH_SAMPLES = 256
KTH_SEGMENT_DURATION_S = 15e-3  # 256 azimuth samples over 15 ms
KTH_FS_SLOW_HZ = KTH_AZIMUTH_SAMPLES / KTH_SEGMENT_DURATION_S  # 17.07 kHz
KTH_SEGMENT_INTERVAL_S = 0.1  # average spacing between segments

KTH_SOURCE = "kth_77ghz_fmcw"
KTH_RADAR_TYPE = "fmcw_77ghz"
KTH_DOMAIN_GAP_NOTE = (
    "Domain gap: KTH is an active monostatic 77 GHz FMCW radar with a "
    "mechanically scanning antenna; EchoEye is a passive bistatic 5G-NR "
    "radar at 3.75 GHz. Same micro-Doppler physics, different radar — "
    "never claim equivalence."
)

# label -> (target class, model)
KTH_LABELS: dict[str, tuple[str, str | None]] = {
    "D1": ("drone", "DJI Matrice 200 v"),
    "D2": ("drone", "DJI Mavic 2 Pro"),
    "D3": ("drone", "DJI Phantom 3"),
    "D4": ("drone", "Custom FPV"),
    "D5": ("drone", "Custom Tarot 680 Pro"),
    "D6": ("drone", "Syma X23W"),
    "human_walk": ("human", None),
    "human_run": ("human", None),
    "seagull": ("bird", "seagull"),
    "pigeon": ("bird", "pigeon"),
    "raven": ("bird", "raven"),
    "black-headed gull": ("bird", "black-headed gull"),
    "seagull and black-headed gull": ("bird", "mixed gull"),
    "heron": ("bird", "heron"),
    "CR": ("corner_reflector", None),
}

KTH_SPLITS: dict[int, str] = {1: "train", 2: "val", 3: "test"}

_MANIFEST_COLUMNS = [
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

# --------------------------------------------------------------------------
# Safe .npy object-array loader
# --------------------------------------------------------------------------
_ALLOWED_GLOBALS = {
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy._core.numeric", "_frombuffer"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("builtins", "complex"),
    ("builtins", "bytes"),
    ("builtins", "str"),
    ("builtins", "int"),
    ("builtins", "float"),
    ("builtins", "bool"),
    ("_codecs", "encode"),
}


def _normalise_module(module: str) -> str:
    if module == "numpy.core":
        return "numpy._core"
    if module.startswith("numpy.core."):
        return "numpy._core." + module[len("numpy.core.") :]
    return module


class _RestrictedUnpickler(pickle.Unpickler):
    """Resolve only the globals numpy needs to rebuild arrays and scalars."""

    def __init__(self, file, log: list[tuple[str, str]]):
        super().__init__(file, encoding="latin1")
        self._log = log

    def find_class(self, module: str, name: str):
        self._log.append((module, name))
        module = _normalise_module(module)
        if (module, name) in _ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"refusing to resolve global {module}.{name}: not in the allow-list"
        )


def read_npy_header(path: str | Path) -> tuple[dict, int]:
    """Read the .npy header without unpickling the data section."""
    path = Path(path)
    with path.open("rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError(f"{path} is not a .npy file")
        major, minor = f.read(2)
        if major == 1:
            header_len = struct.unpack("<H", f.read(2))[0]
            prefix = 6 + 2 + 2
        elif major in (2, 3):
            header_len = struct.unpack("<I", f.read(4))[0]
            prefix = 6 + 2 + 4
        else:
            raise ValueError(f"unsupported .npy version {major}.{minor}")
        header = ast.literal_eval(f.read(header_len).decode("latin1"))
    # The published KTH record is Fortran-ordered; numpy's pickle rebuilds
    # either order correctly, so the header flag is reported, not rejected.
    return header, prefix + header_len


def restricted_load_object_npy(
    path: str | Path,
    log: list[tuple[str, str]] | None = None,
) -> np.ndarray:
    """Load a numpy object array without executing arbitrary pickle globals.

    ``log`` (if supplied) receives every (module, name) the pickle asked for,
    which lets callers audit what the file actually needed.
    """
    path = Path(path)
    header, offset = read_npy_header(path)
    if header.get("descr") != "|O":
        raise ValueError(f"expected an object array, got descr={header.get('descr')!r}")
    audit = log if log is not None else []
    with path.open("rb") as f:
        f.seek(offset)
        arr = _RestrictedUnpickler(f, audit).load()
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"pickle did not return an ndarray: {type(arr)!r}")
    return arr


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class KthSample:
    """One 15 ms scan segment (5 range cells x 256 azimuth samples)."""

    row: int
    segment_index: int
    label: str
    target_class: str
    model: str | None
    range_m: float
    time_s: float
    split: str
    edge: bool
    segment: np.ndarray  # complex, shape (5, 256)

    @property
    def sample_id(self) -> str:
        return f"KTH-r{self.row:03d}-s{self.segment_index:05d}"


def _broadcast(value, n: int, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim == 0 or arr.size == 1:
        return np.full(n, arr.ravel()[0])
    arr = arr.ravel()
    if arr.size != n:
        raise ValueError(f"{name} has {arr.size} values for {n} segments")
    return arr


def _parse_row(row: Sequence, row_index: int) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(row) != 6:
        raise ValueError(f"row {row_index} has {len(row)} columns, expected 6")

    label = row[0]
    # The published record stores the label as a one-element array (e.g.
    # array(['D1'])); unwrap it before validation.
    if isinstance(label, np.ndarray):
        if label.size != 1:
            raise ValueError(
                f"row {row_index}: label must be a single string, got shape {label.shape}"
            )
        label = label.ravel()[0]
    if isinstance(label, bytes):
        label = label.decode("utf-8")
    if not isinstance(label, str):
        label = str(label)
    label = label.strip()
    if label not in KTH_LABELS:
        raise ValueError(f"row {row_index}: unknown KTH label {label!r}")

    segments = np.asarray(row[1])
    if segments.ndim != 2 or segments.shape[0] != KTH_RANGE_CELLS * KTH_AZIMUTH_SAMPLES:
        raise ValueError(
            f"row {row_index}: segment matrix must be "
            f"({KTH_RANGE_CELLS * KTH_AZIMUTH_SAMPLES}, N), got {segments.shape}"
        )
    if not np.iscomplexobj(segments):
        raise ValueError(f"row {row_index}: segment matrix is not complex")

    n = segments.shape[1]
    range_m = _broadcast(row[2], n, "range").astype(float)
    time_s = _broadcast(row[3], n, "time").astype(float)
    split_raw = _broadcast(row[4], n, "split")
    edge_raw = _broadcast(row[5], n, "edge")

    split_codes = np.asarray([int(v) for v in split_raw])
    unknown = sorted(set(split_codes.tolist()) - set(KTH_SPLITS))
    if unknown:
        raise ValueError(f"row {row_index}: unknown split codes {unknown}")
    if not np.all(np.isfinite(range_m)) or not np.all(np.isfinite(time_s)):
        raise ValueError(f"row {row_index}: non-finite range/time values")

    edges = np.asarray(edge_raw, dtype=float)
    if not np.all(np.isfinite(edges)):
        raise ValueError(f"row {row_index}: non-finite edge flags")
    return label, segments, range_m, time_s, split_codes, edges != 0


def load_kth(
    path: str | Path,
    globals_log: list[tuple[str, str]] | None = None,
) -> np.ndarray:
    """Load and validate the top-level cell matrix (rows x 6).

    ``globals_log`` (optional) receives every pickle global the file asked
    for, so the audit can prove only numpy's reconstruction API was needed.
    """
    arr = restricted_load_object_npy(path, globals_log)
    if arr.ndim != 2 or arr.shape[1] != 6 or arr.shape[0] == 0:
        raise ValueError(f"expected a non-empty Nx6 cell matrix, got {arr.shape}")
    for row_index, row in enumerate(arr):
        _parse_row(row, row_index)
    return arr


def _as_cell_matrix(source: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(source, (str, Path)):
        return load_kth(source)
    arr = np.asarray(source)
    if arr.ndim != 2 or arr.shape[1] != 6 or arr.shape[0] == 0:
        raise ValueError(f"expected a non-empty Nx6 cell matrix, got {arr.shape}")
    return arr


def as_cell_matrix(source: str | Path | np.ndarray) -> np.ndarray:
    """Public wrapper around the validated cell-matrix loader."""
    return _as_cell_matrix(source)


def iter_samples(
    source: str | Path | np.ndarray,
    labels: set[str] | None = None,
) -> Iterator[KthSample]:
    """Yield validated samples; ``labels`` optionally keeps a subset."""
    arr = _as_cell_matrix(source)
    for row_index, row in enumerate(arr):
        label, segments, range_m, time_s, splits, edges = _parse_row(row, row_index)
        if labels is not None and label not in labels:
            continue
        target_class, model = KTH_LABELS[label]
        for i in range(segments.shape[1]):
            yield KthSample(
                row=row_index,
                segment_index=i,
                label=label,
                target_class=target_class,
                model=model,
                range_m=float(range_m[i]),
                time_s=float(time_s[i]),
                split=KTH_SPLITS[int(splits[i])],
                edge=bool(edges[i]),
                segment=segments[:, i].reshape(KTH_RANGE_CELLS, KTH_AZIMUTH_SAMPLES),
            )


def build_manifest(source: str | Path | np.ndarray) -> pd.DataFrame:
    """Per-segment metadata table (no IQ payload) for the AI evidence contract."""
    arr = _as_cell_matrix(source)
    rows: list[dict] = []
    for row_index, row in enumerate(arr):
        label, segments, range_m, time_s, splits, edges = _parse_row(row, row_index)
        target_class, model = KTH_LABELS[label]
        for i in range(segments.shape[1]):
            rows.append(
                {
                    "sample_id": f"KTH-r{row_index:03d}-s{i:05d}",
                    "source_dataset": KTH_SOURCE,
                    "radar_type": KTH_RADAR_TYPE,
                    "row": row_index,
                    "segment_index": i,
                    "label": label,
                    "target_class": target_class,
                    "model": model,
                    "range_m": round(float(range_m[i]), 3),
                    "time_s": round(float(time_s[i]), 6),
                    "split": KTH_SPLITS[int(splits[i])],
                    "edge": bool(edges[i]),
                    "fc_hz": KTH_FC_HZ,
                    "bandwidth_hz": KTH_BANDWIDTH_HZ,
                    "range_resolution_m": KTH_RANGE_RESOLUTION_M,
                    "prf_hz": KTH_PRF_HZ,
                    "fs_slow_hz": round(KTH_FS_SLOW_HZ, 3),
                    "segment_duration_s": KTH_SEGMENT_DURATION_S,
                    "domain_gap_note": KTH_DOMAIN_GAP_NOTE,
                }
            )
    return pd.DataFrame(rows, columns=_MANIFEST_COLUMNS)


# --------------------------------------------------------------------------
# Range–Doppler view
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class KthRangeDoppler:
    """Range–Doppler power map for one KTH segment."""

    power_db: np.ndarray  # (5, 256)
    range_m: np.ndarray  # (5,)
    doppler_hz: np.ndarray  # (256,)

    def peak(self) -> tuple[int, int, float, float]:
        r, d = np.unravel_index(np.argmax(self.power_db), self.power_db.shape)
        return int(r), int(d), float(self.range_m[r]), float(self.doppler_hz[d])


def _window(n: int, window: str | None) -> np.ndarray:
    if window is None or window == "none":
        return np.ones(n)
    if window == "hann":
        return np.hanning(n)
    raise ValueError(f"unsupported window {window!r}")


def range_doppler(
    segment: np.ndarray,
    range_center_m: float,
    window: str | None = "hann",
) -> KthRangeDoppler:
    """FFT across azimuth for every range cell, axes in metres/Hz.

    The supplied range is the centre cell (ReadMe), so the five cells are
    ``range_center + [-2, -1, 0, +1, +2] * 1 m``.
    """
    segment = np.asarray(segment)
    if segment.shape != (KTH_RANGE_CELLS, KTH_AZIMUTH_SAMPLES):
        raise ValueError(
            f"segment must be ({KTH_RANGE_CELLS}, {KTH_AZIMUTH_SAMPLES}), "
            f"got {segment.shape}"
        )
    tapered = segment * _window(KTH_AZIMUTH_SAMPLES, window)[None, :]
    spectrum = np.fft.fftshift(np.fft.fft(tapered, axis=1), axes=1)
    power_db = 20.0 * np.log10(np.abs(spectrum) + np.finfo(float).eps)
    doppler_hz = np.fft.fftshift(
        np.fft.fftfreq(KTH_AZIMUTH_SAMPLES, d=1.0 / KTH_FS_SLOW_HZ)
    )
    range_m = float(range_center_m) + (np.arange(KTH_RANGE_CELLS) - 2) * KTH_RANGE_RESOLUTION_M
    return KthRangeDoppler(power_db=power_db, range_m=range_m, doppler_hz=doppler_hz)


def doppler_spectrum(
    segment: np.ndarray,
    range_cell: int = 2,
    window: str | None = "hann",
) -> tuple[np.ndarray, np.ndarray]:
    """Doppler axis and power (dB) for a single range cell."""
    rd = range_doppler(segment, range_center_m=0.0, window=window)
    if not 0 <= range_cell < KTH_RANGE_CELLS:
        raise ValueError(f"range_cell must be 0..{KTH_RANGE_CELLS - 1}")
    return rd.doppler_hz, rd.power_db[range_cell]
