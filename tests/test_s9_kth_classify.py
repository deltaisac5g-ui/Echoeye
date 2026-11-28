"""Phase 3 acceptance tests — KTH baselines, calibration, and split guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from echoeye.microdoppler import kth_classify as kc
from echoeye.microdoppler.kth_features import CENTER_FEATURES, MAXPOWER_FEATURES

RNG = np.random.default_rng(23)

CLASS_CENTERS = {
    "drone": (0.0, 900.0, 0.55),
    "bird": (700.0, 350.0, 0.40),
    "human": (-600.0, 750.0, 0.75),
}


def _feature_row(target_class: str, index: int) -> dict:
    centroid, bandwidth, entropy = CLASS_CENTERS[target_class]
    jitter = RNG.normal(scale=40.0, size=3)
    row = {
        "center_doppler_centroid_hz": centroid + jitter[0],
        "center_doppler_bandwidth_hz": bandwidth + jitter[1],
        "center_doppler_entropy": float(np.clip(entropy + jitter[2] / 1000.0, 0.05, 0.95)),
        "center_peak_doppler_hz": centroid + jitter[0],
        "center_peak_power_db": 20.0 + jitter[0] / 100.0,
        "center_noise_floor_db": -10.0 + jitter[1] / 200.0,
        "center_snr_db": 30.0 + jitter[0] / 100.0,
        "center_spectral_flatness": float(np.clip(0.2 + jitter[2] / 2000.0, 0.01, 0.9)),
    }
    for name in MAXPOWER_FEATURES:
        row[name] = row[name.replace("maxpower_", "center_", 1)]
    return row


def make_df(
    *,
    n_rows_per_class: int = 20,
    n_segments: int = 6,
    include_cr: bool = True,
    include_edge: bool = True,
) -> pd.DataFrame:
    rows = []
    row_index = 0
    for target_class in kc.CLASS_ORDER:
        for _ in range(n_rows_per_class):
            for segment_index in range(n_segments):
                split = "train" if segment_index < 4 else ("val" if segment_index == 4 else "test")
                record = {
                    "sample_id": f"S{row_index:04d}-{segment_index:02d}",
                    "row": row_index,
                    "segment_index": segment_index,
                    "label": target_class,
                    "target_class": target_class,
                    "split": split,
                    "edge": bool(include_edge and segment_index == n_segments - 1 and row_index % 7 == 0),
                    "data_status": "MEASURED",
                    "gate_status": "PRE_GATE_OWNER_DECISION",
                    "official_e07_signoff": False,
                    "domain_gap_note": "domain gap",
                }
                record.update(_feature_row(target_class, row_index))
                rows.append(record)
            row_index += 1

    if include_cr:
        for _ in range(3):
            for segment_index in range(3):
                record = {
                    "sample_id": f"S{row_index:04d}-{segment_index:02d}",
                    "row": row_index,
                    "segment_index": segment_index,
                    "label": "CR",
                    "target_class": "corner_reflector",
                    "split": "test",
                    "edge": False,
                    "data_status": "MEASURED",
                    "gate_status": "PRE_GATE_OWNER_DECISION",
                    "official_e07_signoff": False,
                    "domain_gap_note": "domain gap",
                }
                record.update(_feature_row("drone", row_index))
                rows.append(record)
            row_index += 1
    return pd.DataFrame(rows)


def test_grouped_split_is_row_disjoint_and_deterministic():
    df = make_df()
    first = kc.grouped_split_by_row(df, seed=42)
    second = kc.grouped_split_by_row(df, seed=42)
    assert first["split_grouped"].tolist() == second["split_grouped"].tolist()

    for split in ("train", "val", "test"):
        rows = set(first.loc[first["split_grouped"] == split, "row"])
        assert rows
    train_rows = set(first.loc[first["split_grouped"] == "train", "row"])
    test_rows = set(first.loc[first["split_grouped"] == "test", "row"])
    val_rows = set(first.loc[first["split_grouped"] == "val", "row"])
    assert not (train_rows & test_rows)
    assert not (train_rows & val_rows)
    assert not (val_rows & test_rows)
    # every segment of a row shares the assignment
    assert first.groupby("row")["split_grouped"].nunique().max() == 1


def test_grouped_split_rejects_a_class_with_fewer_than_three_rows():
    df = make_df(n_rows_per_class=20)
    df = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    {
                        **df.iloc[0].to_dict(),
                        "sample_id": "SMALL-1",
                        "row": 999,
                        "target_class": "human",
                        "label": "human_walk",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    # Keep only two human rows (one original + the appended one).
    human_rows = df.loc[df["target_class"] == "human", "row"].unique()
    keep = set(human_rows[:2])
    filtered = df[(df["target_class"] != "human") | df["row"].isin(keep)]
    with pytest.raises(ValueError, match="at least 3"):
        kc.grouped_split_by_row(filtered)


def test_fit_test_guard_rejects_sample_overlap():
    df = make_df()
    test = df[df["split"] == "test"]
    fit = pd.concat([df[df["split"] == "train"], test.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="test samples"):
        kc._check_fit_test_disjoint(fit, test, strict_rows=False)


def test_fit_test_guard_rejects_grouped_row_overlap():
    df = make_df()
    test = df[df["split"] == "test"]
    overlap = test.iloc[[0]].copy()
    overlap["sample_id"] = "OVERLAP-ROW"
    fit = pd.concat([df[df["split"] == "train"], overlap], ignore_index=True)
    with pytest.raises(ValueError, match="measurement rows"):
        kc._check_fit_test_disjoint(fit, test, strict_rows=True)


def test_classification_metrics_perfect():
    y_true = np.array(["drone", "bird", "human", "drone"])
    y_pred = y_true.copy()
    y_prob = np.eye(3)[[0, 1, 2, 0]]
    metrics = kc.classification_metrics(y_true, y_pred, y_prob, kc.CLASS_ORDER)
    assert metrics["macro_f1"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["brier_multiclass"] == 0.0
    assert metrics["calibration"]["ece"] == 0.0
    assert metrics["confusion_matrix"]["counts"] == [[2, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_ece_hand_computed():
    y_true = np.array(["drone", "bird", "bird", "drone"])
    y_prob = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.05, 0.9, 0.05],
        ]
    )
    result = kc.ece_top_label(y_true, y_prob, kc.CLASS_ORDER)
    # bin 8: 2 samples, confidence 0.8, accuracy 0.5 -> 0.5*0.3
    # bin 9: 2 samples, confidence 0.9, accuracy 0.5 -> 0.5*0.4
    assert result["ece"] == pytest.approx(0.35)
    assert sum(row["count"] for row in result["bins"]) == 4


def test_confusion_matrix_sums_to_n():
    df = make_df()
    df = df[df["target_class"].isin(kc.CLASS_ORDER)]
    y_true = df["target_class"].to_numpy()
    y_pred = np.where(y_true == "bird", "drone", y_true)
    y_prob = np.eye(3)[[kc.CLASS_ORDER.index(v) for v in y_pred]]
    metrics = kc.classification_metrics(y_true, y_pred, y_prob, kc.CLASS_ORDER)
    assert sum(sum(row) for row in metrics["confusion_matrix"]["counts"]) == len(df)
    assert metrics["per_class"]["bird"]["recall"] == 0.0


def test_brier_perfect_is_zero():
    y_true = np.array(["drone", "bird", "human"])
    y_prob = np.eye(3)
    assert kc.brier_multiclass(y_true, y_prob, kc.CLASS_ORDER) == 0.0


def test_cluster_bootstrap_is_deterministic():
    df = make_df()
    y_true = df["target_class"].to_numpy()
    y_pred = y_true.copy()
    first = kc.cluster_bootstrap_ci(
        df["row"].to_numpy(), y_true, y_pred, kc.CLASS_ORDER, n_resamples=200, seed=42
    )
    second = kc.cluster_bootstrap_ci(
        df["row"].to_numpy(), y_true, y_pred, kc.CLASS_ORDER, n_resamples=200, seed=42
    )
    assert first == second
    assert first["point"] == 1.0
    assert first["ci_low"] <= first["ci_high"]
    assert first["n_valid"] > 0


def test_per_class_bootstrap_ci_is_deterministic():
    df = make_df()
    y_true = df["target_class"].to_numpy()
    y_pred = y_true.copy()
    first = kc.per_class_bootstrap_ci(
        df["row"].to_numpy(), y_true, y_pred, kc.CLASS_ORDER, n_resamples=100
    )
    second = kc.per_class_bootstrap_ci(
        df["row"].to_numpy(), y_true, y_pred, kc.CLASS_ORDER, n_resamples=100
    )
    assert first == second
    for cls in kc.CLASS_ORDER:
        assert first[cls]["point"] == 1.0
        assert first[cls]["ci_low"] <= first[cls]["ci_high"]
        assert first[cls]["n_valid"] > 0
        assert first[cls]["support"] > 0


def test_measurement_level_aggregation():
    df = make_df(n_rows_per_class=2, n_segments=6)
    test = df[df["split"] == "test"].reset_index(drop=True)
    y_prob = np.zeros((len(test), 3))
    y_prob[:, 0] = 0.6
    y_prob[:, 1] = 0.3
    y_prob[:, 2] = 0.1
    frame, y_true, y_pred = kc.measurement_level(test, y_prob, kc.CLASS_ORDER)
    assert len(frame) == test["row"].nunique()
    assert (y_pred == "drone").all()
    assert frame["segments"].sum() == len(test)


def test_fit_and_evaluate_official_logreg():
    df = make_df()
    result = kc.fit_and_evaluate(
        df,
        feature_set="canonical3",
        model_name="logreg",
        split_policy="official",
        bootstrap_resamples=100,
    )
    assert result["n_train"] > 0 and result["n_val"] > 0 and result["n_test"] > 0
    assert 0.0 <= result["test"]["segment_level"]["macro_f1"] <= 1.0
    assert result["test"]["segment_level"]["calibration"]["n_bins"] == 10
    assert len(result["predictions"]) == result["n_test"]
    assert result["calibration_method"] == "softmax"


def test_fit_and_evaluate_grouped_is_row_disjoint():
    df = kc.grouped_split_by_row(make_df(), seed=42)
    result = kc.fit_and_evaluate(
        df,
        feature_set="canonical3",
        model_name="logreg",
        split_col="split_grouped",
        split_policy="grouped",
        bootstrap_resamples=100,
    )
    assert result["n_train"] > 0 and result["n_test"] > 0
    assert result["test"]["measurement_level"]["n"] > 0


def test_dummy_baseline_runs():
    df = make_df()
    result = kc.fit_and_evaluate(
        df,
        feature_set="canonical3",
        model_name="dummy",
        bootstrap_resamples=50,
    )
    assert result["best_params"] == {}
    assert result["test"]["segment_level"]["macro_f1"] >= 0.0


def test_filter_dataset_binary_excludes_human_and_cr():
    df = make_df()
    binary = kc.filter_dataset(df, task="binary")
    assert set(binary["target_class"]) == {"drone", "bird"}


def test_filter_dataset_excludes_cr_and_edge():
    df = make_df()
    filtered = kc.filter_dataset(df, task="three", exclude_edge=True)
    assert "corner_reflector" not in set(filtered["target_class"])
    assert not filtered["edge"].any()


def test_feature_sets_are_non_empty_and_known():
    for name, columns in kc.FEATURE_SETS.items():
        assert columns, name
        assert all(isinstance(column, str) for column in columns)
    assert kc.FEATURE_SETS["canonical3"] == [
        "center_doppler_centroid_hz",
        "center_doppler_bandwidth_hz",
        "center_doppler_entropy",
    ]
    assert set(CENTER_FEATURES).issubset(kc.FEATURE_SETS["full"])


def test_load_features_requires_measured(tmp_path):
    df = make_df()
    df["data_status"] = "SYNTHETIC"
    path = tmp_path / "bad.parquet"
    df.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="MEASURED"):
        kc.load_features(path)
