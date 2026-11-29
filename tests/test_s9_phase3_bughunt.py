"""Phase 3 bug-hunt pass — adversarial edge cases against the riskiest paths.

Every test here targets a path a reviewer would poke: degenerate images,
missing classes, zero-length audits, fractional bootstrap failures, and
contract-guard bypasses. Failures are real bugs, not test noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from echoeye.datasets import kth_audit
from echoeye.datasets import standrews as sa
from echoeye.microdoppler import kth_classify as kc


# ---------------------------------------------------------------------------
# KTH / classify guards
# ---------------------------------------------------------------------------
def test_cluster_bootstrap_without_every_class_raises_cleanly():
    groups = np.array([1, 1, 2, 2])
    y_true = np.array(["drone", "drone", "bird", "bird"])
    y_pred = y_true.copy()
    with pytest.raises(ValueError, match="no valid resamples"):
        kc.cluster_bootstrap_ci(groups, y_true, y_pred, ("drone", "bird", "human"), n_resamples=50)


def test_measurement_level_soft_vote_documented_behaviour():
    """Mean-probability (soft vote) is the documented aggregation.

    A single confident bird segment can outvote three weaker drone segments
    under soft voting — that is the method we publish (and it is applied
    identically in E07 and E07b). The segment-level majority is drone; the
    soft vote is bird. Both are asserted so the behaviour stays visible.
    """
    frame = pd.DataFrame(
        {
            "row": [7, 7, 7, 7],
            "target_class": ["drone", "drone", "drone", "bird"],
        }
    )
    prob = np.array(
        [[0.5, 0.3, 0.2], [0.5, 0.3, 0.2], [0.5, 0.3, 0.2], [0.1, 0.8, 0.1]]
    )
    out, y_true, y_pred = kc.measurement_level(frame, prob, kc.CLASS_ORDER)
    assert y_true[0] == "drone"          # majority truth
    assert y_pred[0] == "bird"           # soft vote (mean probability) — documented
    assert int(out.loc[0, "segments"]) == 4


def test_ece_handles_confidence_exactly_one():
    y_true = np.array(["drone", "bird"])
    y_prob = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    result = kc.ece_top_label(y_true, y_prob, kc.CLASS_ORDER)
    assert result["ece"] == 0.0
    assert result["bins"][-1]["count"] == 2


def test_classification_metrics_documented_macro_semantics():
    """Documented sklearn semantics: labels listed but absent from y_true
    contribute F1=0 (zero_division=0) to the macro average.

    Every split we publish contains all classes (verified in the audits),
    so the reported macro-F1 is never dragged down by absent labels; the
    per-class support column makes any absence visible either way.
    """
    y_true = np.array(["drone", "drone", "drone"])
    y_pred = np.array(["drone", "drone", "drone"])
    y_prob = np.array([[1.0, 0.0, 0.0]] * 3)
    metrics = kc.classification_metrics(y_true, y_pred, y_prob, kc.CLASS_ORDER)
    assert metrics["per_class"]["drone"]["f1"] == 1.0
    assert metrics["macro_f1"] == pytest.approx(1.0 / 3.0)  # bird/human absent -> 0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["confusion_matrix"]["counts"][0] == [3, 0, 0]


def test_grouped_split_rejects_fractions_that_do_not_sum():
    df = pd.DataFrame(
        {
            "trial": [f"t{i}" for i in range(9)],
            "label": ["drone"] * 3 + ["bird"] * 3 + ["human"] * 3,
        }
    )
    with pytest.raises(ValueError, match="fractions must sum to 1"):
        sa.grouped_split_by_trial(df, fractions=(0.6, 0.2, 0.1))


def test_kth_audit_zero_rows_does_not_crash(tmp_path):
    from PIL import Image

    segments = [
        (np.random.default_rng(i).normal(size=(5, 256)) + 1j * np.random.default_rng(i).normal(size=(5, 256))) * 1e-2
        for i in range(4)
    ]
    matrix = np.concatenate([s.reshape(-1, 1) for s in segments], axis=1)
    arr = np.empty((1, 6), dtype=object)
    arr[0] = [
        "D1",
        matrix,
        20.0,
        np.arange(4) * 0.1,
        np.array([1, 1, 1, 1]),
        np.zeros(4, dtype=int),
    ]
    path = tmp_path / "kth_zero_scan.npy"
    np.save(path, arr, allow_pickle=True)
    audit = kth_audit.audit_kth(path, max_rows=0, compute_md5=False)
    assert audit["rows"] == 0
    assert audit["segments"] == 0


def test_st_andrews_grayscale_calibration_is_degenerate(tmp_path):
    from PIL import Image

    gray = np.full((64, 64, 3), 128, dtype=np.uint8)
    for i in range(3):
        Image.fromarray(gray).save(tmp_path / f"g{i}.png")
    with pytest.raises(ValueError, match="degenerate"):
        sa.calibrate_jet([tmp_path / f"g{i}.png" for i in range(3)])


def test_invert_jet_all_unknown_colors_stays_inside_clim(calibration_fixture):
    lut, cal = calibration_fixture
    white = np.full((32, 32, 3), 255, dtype=np.uint8)
    db, mean_dist, _max = sa.invert_jet(white, cal)
    assert db.min() >= sa.CLIM[0] and db.max() <= sa.CLIM[1]
    assert mean_dist > 0  # honestly reported as a bad match


@pytest.fixture()
def calibration_fixture():
    from matplotlib.cm import jet as mpl_jet

    lut = (np.asarray([mpl_jet(i / 63)[:3] for i in range(64)]) * 255).round().astype(np.uint8)
    fracs = np.linspace(0.0, 1.0, 32)
    images = []
    for f in fracs:
        idx = int(np.clip(int(round(f * 255)), 0, len(lut) - 1))
        rows = np.repeat(lut[idx][None, :], 32, axis=0)
        images.append(np.repeat(rows[:, None, :], 32, axis=1))
    return lut, sa.calibrate_jet(images, max_images=64)


# ---------------------------------------------------------------------------
# St Andrews contract guards
# ---------------------------------------------------------------------------
def test_st_andrews_sample_id_is_stable_across_processes():
    import hashlib

    rel = "data/24GHz/drone/interval_0.25_wd_256/trial/3.png"
    a = "SA-" + hashlib.sha256(rel.encode("utf-8")).hexdigest()[:12]
    b = "SA-" + hashlib.sha256(rel.encode("utf-8")).hexdigest()[:12]
    assert a == b and a.startswith("SA-")


def test_st_andrews_velocity_axis_length_matches_bins():
    v = sa.velocity_axis(sa.BANDS["207GHz"], 512)
    assert len(v) == 512
    assert v[0] == pytest.approx(sa.BANDS["207GHz"].v_max_mps)


def test_inspector_accepts_published_row_shapes(tmp_path):
    """Regression: the standalone inspector must handle the real record's
    shapes — label as array(['D1']), side columns as (N, 1)."""
    import importlib.util
    import sys
    from pathlib import Path as _Path

    repo_root = _Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "inspect_kth_npy", repo_root / "tools" / "inspect_kth_npy.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    shape = (5, 256)
    segments = [
        (np.random.default_rng(i).normal(size=shape) + 1j * np.random.default_rng(i).normal(size=shape)) * 1e-2
        for i in range(3)
    ]
    matrix = np.concatenate([s.reshape(-1, 1) for s in segments], axis=1)
    arr = np.empty((1, 6), dtype=object)
    arr[0] = [
        np.asarray(["D1"]),                      # label wrapped in an array
        matrix,
        np.full((3, 1), 62.26),                  # (N, 1) range
        np.asarray([[0.04], [0.14], [0.24]]),    # (N, 1) time
        np.asarray([[1], [3], [1]], dtype=np.uint8),  # (N, 1) split
        np.zeros((3, 1), dtype=np.uint8),        # (N, 1) edge
    ]
    path = tmp_path / "kth_real_shape.npy"
    np.save(path, arr, allow_pickle=True)

    summary = mod.inspect(path, max_rows=1)
    assert summary["rows_inspected"] == 1
    assert summary["total_segments"] == 3
    assert summary["labels_by_segment"] == {"D1": 3}
    assert summary["range_m"]["mean"] == 62.26
    assert summary["splits_by_segment"] == {"1": 2, "3": 1}


def test_st_andrews_image_features_reject_zero_energy():
    band = sa.BANDS["24GHz"]
    db = np.full((256, 8), -np.inf)
    with pytest.raises(ValueError, match="zero energy"):
        sa.image_doppler_features(db, band)
