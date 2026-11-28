"""Phase 3 acceptance tests — St Andrews image-derived external validation.

The jet inversion is validated end-to-end: build a synthetic image whose
pixels are exact matplotlib-jet colours at known fractions, calibrate on it,
invert, and require the recovered dB values to match the published clim
mapping. No real dataset file is needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.cm import jet as mpl_jet

from echoeye.datasets import standrews as sa


def _jet_colors(n: int = 256) -> np.ndarray:
    return (np.asarray([mpl_jet(i / (n - 1))[:3] for i in range(n)]) * 255).round().astype(np.uint8)


def _synthetic_image(fracs: np.ndarray, lut: np.ndarray, size: int = 48) -> np.ndarray:
    """Rows = constant-frac stripes rendered with exact LUT colours."""
    idx = np.clip((fracs * (len(lut) - 1)).round().astype(int), 0, len(lut) - 1)
    rows = lut[idx]
    return np.repeat(rows[:, None, :], size, axis=1)


@pytest.fixture(scope="module")
def calibration():
    lut = _jet_colors()
    fracs = np.linspace(0.0, 1.0, 32)
    images = [_synthetic_image(np.full(64, f), lut) for f in fracs]
    return lut, sa.calibrate_jet(images, max_images=64)


def test_jet_inversion_recovers_known_dbs(calibration):
    lut, cal = calibration
    fracs = np.linspace(0.0, 1.0, 32)
    img = _synthetic_image(fracs, lut)
    db, mean_dist, max_dist = sa.invert_jet(img, cal)
    assert mean_dist < 1.0 and max_dist < 8.0
    expected = sa.CLIM[0] + fracs * (sa.CLIM[1] - sa.CLIM[0])
    # rows are constant-frac stripes; check every row against its known dB
    assert np.allclose(db.mean(axis=1), expected, atol=2.0)


def test_velocity_axis_runs_top_positive_to_bottom_negative():
    band = sa.BANDS["24GHz"]
    v = sa.velocity_axis(band, 8)
    assert v[0] == pytest.approx(band.v_max_mps)
    assert v[-1] == pytest.approx(-band.v_max_mps)
    assert (np.diff(v) < 0).all()


def test_band_registry_physics():
    assert sa.BANDS["24GHz"].fs_slow_hz == pytest.approx(5000.0, rel=1e-6)
    assert sa.BANDS["94GHz"].fs_slow_hz == pytest.approx(12941.66, rel=1e-3)
    assert sa.BANDS["207GHz"].fs_slow_hz == pytest.approx(14797.2, rel=1e-3)
    assert sa.BANDS["24GHz"].fc_hz == pytest.approx(24e9, rel=1e-3)


def test_features_separate_structured_from_flat(calibration):
    lut, cal = calibration
    ramp = np.linspace(0.0, 1.0, 64)
    structured = _synthetic_image(ramp, lut)
    flat = _synthetic_image(np.full(64, 0.0), lut)
    band = sa.BANDS["24GHz"]
    db_struct, _, _ = sa.invert_jet(structured, cal)
    db_flat, _, _ = sa.invert_jet(flat, cal)
    f_struct = sa.image_doppler_features(db_struct, band)
    f_flat = sa.image_doppler_features(db_flat, band)
    assert f_struct["doppler_entropy"] < f_flat["doppler_entropy"]
    assert f_struct["snr_db"] > f_flat["snr_db"]
    assert 0.0 <= f_struct["spectral_flatness"] <= 1.0


def test_features_peak_and_centroid_sign():
    band = sa.BANDS["94GHz"]
    v = sa.velocity_axis(band, 256)
    power = np.exp(-((v - 3.0) ** 2) / (2 * 0.2**2)) + 1e-6
    db = np.repeat((10 * np.log10(power))[:, None], 8, axis=1)
    feats = sa.image_doppler_features(db, band)
    assert feats["peak_velocity_mps"] == pytest.approx(3.0, abs=band.v_max_mps / 256 * 4)
    assert feats["doppler_centroid_mps"] > 0


def _write_labels(tmp_path):
    rows = []
    for split, name in (("train", "train_4cls.csv"), ("eval", "eval_4cls.csv")):
        for i in range(6):
            rows.append(
                {
                    "filename": f"24GHz/drone/interval_0.25_wd_256/trial_{split}_{i % 3}/{i}.png",
                    "drone_1_else_0": 1,
                    "drone_model": "DJI_Mavic_3",
                    "radar_freq": "24GHz",
                    "interval": 0.25,
                    "wd": 256,
                    "four_cls": "drone",
                    "split": split,
                }
            )
        for i in range(4):
            rows.append(
                {
                    "filename": f"94GHz/bird/interval_0.25_wd_256/trial_{split}_bird_{i % 2}/{i}.png",
                    "drone_1_else_0": 0,
                    "drone_model": "",
                    "radar_freq": "94GHz",
                    "interval": 0.25,
                    "wd": 256,
                    "four_cls": "bird",
                    "split": split,
                }
            )
    frame = pd.DataFrame(rows)
    for split in ("train", "eval"):
        part = frame[frame["split"] == split].drop(columns=["split"])
        part.to_csv(tmp_path / f"{split}_4cls.csv", index=False)
    return frame.drop(columns=["split"])


def test_load_label_frames_derives_split_trial_band(tmp_path):
    _write_labels(tmp_path)
    df = sa.load_label_frames(tmp_path)
    assert set(df["split_published"]) == {"train", "eval"}
    # trial identity includes band+class so cross-band repeats stay separate
    assert df["trial"].str.contains("trial_").all()
    assert df.groupby("image")["trial"].nunique().max() == 1
    assert set(df["band"]) <= set(sa.BANDS)
    assert (df["image"].str.startswith("data/")).all()


def test_load_label_frames_rejects_unknown_band(tmp_path):
    _write_labels(tmp_path)
    path = tmp_path / "eval_4cls.csv"
    df = pd.read_csv(path)
    df.loc[0, "radar_freq"] = "60GHz"
    df["filename"] = df["filename"].str.replace("24GHz", "60GHz", regex=False)
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="unknown bands"):
        sa.load_label_frames(tmp_path)


def test_grouped_split_by_trial_is_disjoint_and_deterministic():
    df = _labels_dir()
    first = sa.grouped_split_by_trial(df, seed=42)
    second = sa.grouped_split_by_trial(df, seed=42)
    assert first["split_grouped"].tolist() == second["split_grouped"].tolist()
    grouped = first.groupby("trial")["split_grouped"].nunique()
    assert grouped.max() == 1
    train_rows = set(first.loc[first["split_grouped"] == "train", "trial"])
    test_rows = set(first.loc[first["split_grouped"] == "test", "trial"])
    assert not (train_rows & test_rows)


def _labels_dir() -> pd.DataFrame:
    rows = []
    idx = 0
    for cls in ("drone", "bird", "clutter", "noise"):
        for t in range(4):
            trial = f"{cls}_trial_{t}"
            for i in range(5):
                rows.append(
                    {
                        "filename": f"24GHz/{cls}/interval_0.25_wd_256/{trial}/{i}.png",
                        "drone_1_else_0": 1 if cls == "drone" else 0,
                        "drone_model": "",
                        "radar_freq": "24GHz",
                        "interval": 0.25,
                        "wd": 256,
                        "four_cls": cls,
                        "label": cls,
                        "image": f"data/24GHz/{cls}/interval_0.25_wd_256/{trial}/{i}.png",
                        "trial": trial,
                        "band": "24GHz",
                        "split_published": "train",
                    }
                )
                idx += 1
    return pd.DataFrame(rows)


def test_grouped_split_rejects_class_with_too_few_trials():
    df = _labels_dir()
    df = pd.concat(
        [df[df["four_cls"] != "clutter"], df[df["four_cls"] == "clutter"].head(5)]
    )
    # clutter now keeps only 2 trials -> a grouped 60/20/20 must refuse
    with pytest.raises(ValueError, match="needs >= 3"):
        sa.grouped_split_by_trial(df)


def test_canonical_hash_is_stable_and_sensitive(tmp_path):
    df = _labels_dir()
    columns = sa.FEATURE_COLUMNS
    frame = df.copy()
    for col in columns:
        frame[col] = 1.0
    frame["sample_id"] = [f"S{i}" for i in range(len(frame))]
    first = sa.canonical_features_hash(frame, columns)
    second = sa.canonical_features_hash(frame, columns)
    assert first == second
    frame.loc[0, columns[0]] = 2.0
    assert sa.canonical_features_hash(frame, columns) != first
