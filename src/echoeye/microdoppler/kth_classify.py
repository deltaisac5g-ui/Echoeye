"""Phase 3 — KTH classification baselines, calibration, and uncertainty.

Design rules that make the E07 numbers defensible:

- The official split (column 5) is the primary evaluation. A grouped-by-row
  split is a sensitivity analysis because segments from one measurement are
  correlated.
- Hyper-parameters are tuned on the training split only, selected on the
  validation split, and the test split is touched exactly once.
- A guard refuses any fit that overlaps the test sample ids (and, for the
  grouped policy, the test measurement rows).
- Confidence intervals use a cluster bootstrap over measurement rows, not
  segments — segment-level intervals would be artificially narrow.
- Metrics are reported at both segment and measurement level. A model is not
  described as calibrated unless the reliability table and bin counts are
  shipped with it.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from echoeye.microdoppler.kth_features import (
    CENTER_FEATURES,
    MAXPOWER_FEATURES,
    DATA_STATUS,
    GATE_STATUS,
)

CLASS_ORDER = ("drone", "bird", "human")
BINARY_ORDER = ("drone", "bird")
CR_CLASS = "corner_reflector"

CANONICAL_FEATURES = [
    "center_doppler_centroid_hz",
    "center_doppler_bandwidth_hz",
    "center_doppler_entropy",
]
FULL_FEATURES = list(CENTER_FEATURES)
MAXPOWER_CANONICAL = [
    "maxpower_doppler_centroid_hz",
    "maxpower_doppler_bandwidth_hz",
    "maxpower_doppler_entropy",
]
FULL_PLUS_MAXPOWER = list(CENTER_FEATURES) + list(MAXPOWER_FEATURES)

FEATURE_SETS: dict[str, list[str]] = {
    "canonical3": CANONICAL_FEATURES,
    "full": FULL_FEATURES,
    "maxpower3": MAXPOWER_CANONICAL,
    "full_plus_maxpower": FULL_PLUS_MAXPOWER,
}

MODELS = ("dummy", "logreg", "rf", "svm")

PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "dummy": {},
    "logreg": {"clf__C": [0.1, 1.0, 10.0]},
    "rf": {"clf__max_depth": [None, 20]},
    "svm": {"clf__C": [1.0, 10.0], "clf__gamma": ["scale"]},
}


# --------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------
REQUIRED_COLUMNS = {"sample_id", "row", "target_class", "split", "edge"} | set(CENTER_FEATURES)


def load_features(path: str) -> pd.DataFrame:
    """Load the KTH feature contract and assert the MEASURED provenance."""
    df = pd.read_parquet(path)
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"feature table is missing columns: {missing}")
    if "data_status" in df and not df["data_status"].eq(DATA_STATUS).all():
        raise ValueError("feature table is not fully MEASURED")
    if "gate_status" in df and not df["gate_status"].eq(GATE_STATUS).all():
        raise ValueError("feature table carries an unexpected gate_status")
    return df


def filter_dataset(
    df: pd.DataFrame,
    *,
    task: str = "three",
    exclude_edge: bool = True,
    dropna: bool = True,
    feature_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Select the task classes and the primary evaluation subset."""
    if task == "three":
        classes = CLASS_ORDER
    elif task == "binary":
        classes = BINARY_ORDER
    else:
        raise ValueError(f"unknown task {task!r} (use 'three' or 'binary')")

    out = df[df["target_class"].isin(classes)].copy()
    out = out[out["target_class"] != CR_CLASS]
    if exclude_edge:
        out = out[~out["edge"].astype(bool)]
    if feature_columns is not None:
        out = out.dropna(subset=list(feature_columns))
    elif dropna:
        out = out.dropna(subset=CENTER_FEATURES)
    out = out.sort_values("sample_id", kind="mergesort").reset_index(drop=True)
    if out.empty:
        raise ValueError("no rows left after filtering — refusing to train on an empty table")
    return out


def split_summary(df: pd.DataFrame, split_col: str = "split") -> dict[str, Any]:
    """Segment/row counts per split and class."""
    summary: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        part = df[df[split_col] == split]
        summary[split] = {
            "segments": int(len(part)),
            "rows": int(part["row"].nunique()),
            "class_segments": {c: int((part["target_class"] == c).sum()) for c in CLASS_ORDER},
            "class_rows": {
                c: int(part.loc[part["target_class"] == c, "row"].nunique()) for c in CLASS_ORDER
            },
            "edge_segments": int(part["edge"].astype(bool).sum()),
        }
    return summary


def grouped_split_by_row(
    df: pd.DataFrame,
    *,
    seed: int = 42,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> pd.DataFrame:
    """Deterministic measurement-row split, stratified by target class.

    Used only as a sensitivity analysis. Every segment of a measurement row
    gets the same assignment, so no row straddles splits.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    row_table = (
        df.groupby("row", sort=True)["target_class"]
        .agg(lambda values: values.value_counts().index[0])
        .reset_index()
    )
    rng = np.random.default_rng(seed)
    assignments: dict[int, str] = {}
    for cls in sorted(row_table["target_class"].unique()):
        rows = row_table.loc[row_table["target_class"] == cls, "row"].to_numpy()
        rows = np.sort(rows)
        rng.shuffle(rows)
        n = len(rows)
        if n < 3:
            raise ValueError(
                f"class {cls!r} has {n} measurement row(s); a grouped 60/20/20 "
                "split needs at least 3"
            )
        n_train = max(1, int(round(n * fractions[0])))
        n_val = max(1, int(round(n * fractions[1]))) if n >= 3 else 0
        n_test = n - n_train - n_val
        if n_test < 1:
            n_test = 1
            n_train = max(1, n - n_val - n_test)
        for row in rows[:n_train]:
            assignments[int(row)] = "train"
        for row in rows[n_train : n_train + n_val]:
            assignments[int(row)] = "val"
        for row in rows[n_train + n_val :]:
            assignments[int(row)] = "test"

    out = df.copy()
    out["split_grouped"] = out["row"].map(assignments)
    if out["split_grouped"].isna().any():
        raise RuntimeError("grouped split left unassigned rows")
    return out


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def make_model(name: str, seed: int = 42):
    """Return an unfitted estimator for a named baseline."""
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000, class_weight="balanced", random_state=seed
                    ),
                ),
            ]
        )
    if name == "rf":
        return Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced_subsample",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                )
            ]
        )
    if name == "svm":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=seed,
                        cache_size=1000,
                    ),
                ),
            ]
        )
    raise ValueError(f"unknown model {name!r}")


def _tuning_subsample(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, max_samples: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(y) <= max_samples:
        return X, y, groups
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls)
        take = max(1, int(round(max_samples * len(cls_idx) / len(y))))
        take = min(take, len(cls_idx))
        selected.extend(rng.choice(cls_idx, size=take, replace=False).tolist())
    idx = np.sort(np.asarray(selected, dtype=int))
    return X[idx], y[idx], groups[idx]


def tune_model(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int = 42,
    max_tuning_samples: int = 20_000,
) -> tuple[Any, dict[str, Any], float]:
    """Tune on train only (grouped CV) and return (estimator, params, cv_f1)."""
    estimator = make_model(name, seed=seed)
    grid = PARAM_GRIDS[name]
    if not grid:
        estimator.fit(X, y)
        return estimator, {}, float("nan")

    X_sub, y_sub, groups_sub = _tuning_subsample(X, y, groups, max_tuning_samples, seed)
    try:
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        folds = list(cv.split(X_sub, y_sub, groups_sub))
        if any(len(np.unique(y_sub[test_idx])) < 2 for _, test_idx in folds):
            raise ValueError("grouped folds contain a single class")
    except ValueError:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    search = GridSearchCV(
        estimator,
        grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        error_score="raise",
        refit=True,
    )
    search.fit(X_sub, y_sub, groups=groups_sub)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def ece_top_label(
    y_true: np.ndarray, y_prob: np.ndarray, classes: Sequence[str], n_bins: int = 10
) -> dict[str, Any]:
    """Expected calibration error for the top-label prediction."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    class_to_index = {c: i for i, c in enumerate(classes)}
    y_index = np.asarray([class_to_index[value] for value in y_true])
    confidence = y_prob.max(axis=1)
    predicted = y_prob.argmax(axis=1)
    correct = (predicted == y_index).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(confidence, edges, right=False) - 1, 0, n_bins - 1)
    rows = []
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin": b,
                    "lower": round(float(edges[b]), 3),
                    "upper": round(float(edges[b + 1]), 3),
                    "count": 0,
                    "mean_confidence": None,
                    "accuracy": None,
                }
            )
            continue
        mean_conf = float(confidence[mask].mean())
        accuracy = float(correct[mask].mean())
        ece += (count / len(y_true)) * abs(accuracy - mean_conf)
        rows.append(
            {
                "bin": b,
                "lower": round(float(edges[b]), 3),
                "upper": round(float(edges[b + 1]), 3),
                "count": count,
                "mean_confidence": round(mean_conf, 6),
                "accuracy": round(accuracy, 6),
            }
        )
    return {"ece": round(float(ece), 6), "n_bins": n_bins, "bins": rows}


def brier_multiclass(y_true: np.ndarray, y_prob: np.ndarray, classes: Sequence[str]) -> float:
    class_to_index = {c: i for i, c in enumerate(classes)}
    y_index = np.asarray([class_to_index[value] for value in y_true])
    onehot = np.zeros_like(y_prob, dtype=float)
    onehot[np.arange(len(y_index)), y_index] = 1.0
    return round(float(np.mean(np.sum((y_prob - onehot) ** 2, axis=1))), 6)


def reliability_curve(
    y_true: np.ndarray, y_prob: np.ndarray, classes: Sequence[str], n_bins: int = 10
) -> dict[str, Any]:
    """One-vs-rest reliability table for every class."""
    y_true = np.asarray(y_true)
    output: dict[str, Any] = {}
    for index, cls in enumerate(classes):
        truth = (y_true == cls).astype(int)
        prob = np.asarray(y_prob)[:, index]
        if len(np.unique(truth)) < 2:
            output[cls] = {"skipped": "single class in truth"}
            continue
        fraction_positive, mean_predicted = calibration_curve(
            truth, prob, n_bins=n_bins, strategy="uniform"
        )
        output[cls] = {
            "mean_predicted": [round(float(v), 6) for v in mean_predicted],
            "fraction_positive": [round(float(v), 6) for v in fraction_positive],
        }
    return output


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    classes: Sequence[str],
) -> dict[str, Any]:
    """All segment-level numbers, with per-class support and calibration.

    Documented sklearn semantics: a class listed in ``classes`` but absent
    from ``y_true`` contributes F1 = 0 (``zero_division=0``) to the macro
    average. Every split published by E07/E07b contains all classes, and the
    per-class ``support`` field makes any absence visible either way.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob, dtype=float)
    labels = list(classes)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    # log_loss assumes the probability columns follow the *sorted* labels;
    # reorder explicitly instead of trusting the caller's class order.
    sorted_labels = sorted(labels)
    prob_order = [labels.index(cls) for cls in sorted_labels]
    log_loss_value = log_loss(
        y_true, y_prob[:, prob_order], labels=sorted_labels
    )
    per_class = {
        cls: {
            "precision": round(float(precision[i]), 6),
            "recall": round(float(recall[i]), 6),
            "f1": round(float(f1[i]), 6),
            "support": int(support[i]),
        }
        for i, cls in enumerate(labels)
    }
    return {
        "n": int(len(y_true)),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": labels,
            "counts": cm.astype(int).tolist(),
            "row_normalized": np.round(cm / np.maximum(cm.sum(axis=1, keepdims=True), 1), 6).tolist(),
        },
        "cohen_kappa": round(float(cohen_kappa_score(y_true, y_pred)), 6),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 6),
        "log_loss": round(float(log_loss_value), 6),
        "brier_multiclass": brier_multiclass(y_true, y_prob, labels),
        "calibration": ece_top_label(y_true, y_prob, labels),
        "reliability": reliability_curve(y_true, y_prob, labels),
    }


def _macro_f1_for_bootstrap(
    y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]
) -> float:
    return float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0))


def cluster_bootstrap_ci(
    groups: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[str],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Percentile CI for macro-F1, resampling measurement rows."""
    groups = np.asarray(groups)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    unique_groups = np.unique(groups)
    index_by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}
    rng = np.random.default_rng(seed)
    labels = list(classes)
    scores: list[float] = []
    for _ in range(n_resamples):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([index_by_group[g] for g in sampled])
        if len(np.unique(y_true[idx])) < len(labels):
            continue
        scores.append(_macro_f1_for_bootstrap(y_true[idx], y_pred[idx], labels))
    if not scores:
        raise ValueError("bootstrap produced no valid resamples")
    alpha = (1.0 - confidence) / 2.0
    return {
        "metric": "macro_f1",
        "point": round(_macro_f1_for_bootstrap(y_true, y_pred, labels), 6),
        "mean": round(float(np.mean(scores)), 6),
        "ci_low": round(float(np.quantile(scores, alpha)), 6),
        "ci_high": round(float(np.quantile(scores, 1.0 - alpha)), 6),
        "confidence": confidence,
        "n_resamples": n_resamples,
        "n_valid": len(scores),
        "n_groups": int(len(unique_groups)),
    }


def per_class_bootstrap_ci(
    groups: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[str],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Cluster-bootstrap F1 interval for each class separately.

    Resamples measurement rows; a resample that drops a class is skipped and
    counted in ``n_valid``. This keeps the interval honest even when a class
    has very few rows (e.g. the 11 human rows in KTH).
    """
    groups = np.asarray(groups)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    unique_groups = np.unique(groups)
    index_by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}
    def binary_f1(truth: np.ndarray, predicted: np.ndarray, cls: str) -> float:
        true_pos = np.sum((truth == cls) & (predicted == cls))
        false_pos = np.sum((truth != cls) & (predicted == cls))
        false_neg = np.sum((truth == cls) & (predicted != cls))
        denominator = 2 * true_pos + false_pos + false_neg
        return float(2 * true_pos / denominator) if denominator else 0.0

    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence) / 2.0
    output: dict[str, Any] = {}
    for cls in classes:
        if cls not in set(y_true):
            output[cls] = {"skipped": "class absent from y_true"}
            continue
        point = binary_f1(y_true, y_pred, cls)
        scores: list[float] = []
        for _ in range(n_resamples):
            sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            idx = np.concatenate([index_by_group[g] for g in sampled])
            if cls not in set(y_true[idx]):
                continue
            scores.append(binary_f1(y_true[idx], y_pred[idx], cls))
        if not scores:
            output[cls] = {"point": round(point, 6), "ci_low": None, "ci_high": None, "n_valid": 0}
            continue
        output[cls] = {
            "point": round(point, 6),
            "mean": round(float(np.mean(scores)), 6),
            "ci_low": round(float(np.quantile(scores, alpha)), 6),
            "ci_high": round(float(np.quantile(scores, 1.0 - alpha)), 6),
            "confidence": confidence,
            "n_resamples": n_resamples,
            "n_valid": len(scores),
            "support": int((y_true == cls).sum()),
        }
    return output


def measurement_level(
    df_test: pd.DataFrame, y_prob: np.ndarray, classes: Sequence[str]
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Mean-probability aggregation per measurement row."""
    labels = list(classes)
    frame = df_test[["row", "target_class"]].copy().reset_index(drop=True)
    for i, cls in enumerate(labels):
        frame[f"p_{cls}"] = np.asarray(y_prob)[:, i]
    grouped = frame.groupby("row", sort=True)
    agg = grouped[[f"p_{cls}" for cls in labels]].mean()
    truth = grouped["target_class"].agg(lambda values: values.value_counts().index[0])
    counts = grouped.size().rename("segments")
    out = agg.join(truth).join(counts).reset_index()
    prob = out[[f"p_{cls}" for cls in labels]].to_numpy()
    y_true = out["target_class"].to_numpy()
    y_pred = np.asarray(labels)[prob.argmax(axis=1)]
    return out, y_true, y_pred


# --------------------------------------------------------------------------
# Fit / evaluate
# --------------------------------------------------------------------------
def _check_fit_test_disjoint(
    fit_df: pd.DataFrame, test_df: pd.DataFrame, *, strict_rows: bool
) -> None:
    overlap = set(fit_df["sample_id"]) & set(test_df["sample_id"])
    if overlap:
        raise ValueError(f"refusing to fit on test samples: {len(overlap)} overlap")
    if strict_rows:
        row_overlap = set(fit_df["row"]) & set(test_df["row"])
        if row_overlap:
            raise ValueError(
                f"refusing a grouped fit that shares measurement rows with test: {len(row_overlap)}"
            )


def _aligned_probabilities(estimator, X: np.ndarray, classes: Sequence[str]) -> np.ndarray:
    proba = estimator.predict_proba(X)
    model_classes = list(estimator.classes_)
    aligned = np.zeros((len(X), len(classes)), dtype=float)
    for j, cls in enumerate(classes):
        if cls in model_classes:
            aligned[:, j] = proba[:, model_classes.index(cls)]
    row_sums = aligned.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("estimator returned an all-zero probability row")
    return aligned / row_sums


def _calibration_method(name: str) -> str:
    if name == "svm":
        return "platt_scaling_libsvm_internal_cv"
    if name == "rf":
        return "random_forest_leaf_frequencies"
    if name == "logreg":
        return "softmax"
    return "not_applicable"


def fit_and_evaluate(
    df: pd.DataFrame,
    *,
    feature_set: str,
    model_name: str,
    task: str = "three",
    split_col: str = "split",
    split_policy: str = "official",
    seed: int = 42,
    max_tuning_samples: int = 20_000,
    bootstrap_resamples: int = 1000,
) -> dict[str, Any]:
    """Tune on train, select on val, refit on train+val, evaluate once on test."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set!r}")
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model_name!r}")
    if task == "three":
        classes = CLASS_ORDER
    elif task == "binary":
        classes = BINARY_ORDER
    else:
        raise ValueError(f"unknown task {task!r}")

    features = FEATURE_SETS[feature_set]
    part = df[df["target_class"].isin(classes)].copy()
    part = part.dropna(subset=features)
    part = part.sort_values("sample_id", kind="mergesort").reset_index(drop=True)

    train = part[part[split_col] == "train"]
    val = part[part[split_col] == "val"]
    test = part[part[split_col] == "test"]
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("train/val/test must all be non-empty")

    fit_df = pd.concat([train, val], ignore_index=True)
    _check_fit_test_disjoint(fit_df, test, strict_rows=(split_policy == "grouped"))
    _check_fit_test_disjoint(train, val, strict_rows=False)

    X_train = train[features].to_numpy(dtype=float)
    y_train = train["target_class"].to_numpy()
    groups_train = train["row"].to_numpy()
    X_val = val[features].to_numpy(dtype=float)
    y_val = val["target_class"].to_numpy()
    X_test = test[features].to_numpy(dtype=float)
    y_test = test["target_class"].to_numpy()

    estimator, best_params, cv_score = tune_model(
        model_name,
        X_train,
        y_train,
        groups_train,
        seed=seed,
        max_tuning_samples=max_tuning_samples,
    )

    val_pred = estimator.predict(X_val)
    val_macro_f1 = float(
        f1_score(y_val, val_pred, labels=list(classes), average="macro", zero_division=0)
    )

    final = clone(estimator)
    if best_params:
        final.set_params(**best_params)
    final.fit(fit_df[features].to_numpy(dtype=float), fit_df["target_class"].to_numpy())

    y_pred = final.predict(X_test)
    y_prob = _aligned_probabilities(final, X_test, classes)

    segment_metrics = classification_metrics(y_test, y_pred, y_prob, classes)
    measurement_frame, m_true, m_pred = measurement_level(test, y_prob, classes)
    measurement_metrics = classification_metrics(
        m_true, m_pred, measurement_frame[[f"p_{c}" for c in classes]].to_numpy(), classes
    )

    segment_ci = cluster_bootstrap_ci(
        test["row"].to_numpy(),
        y_test,
        y_pred,
        classes,
        n_resamples=bootstrap_resamples,
        seed=seed,
    )
    measurement_ci = cluster_bootstrap_ci(
        measurement_frame["row"].to_numpy(),
        m_true,
        m_pred,
        classes,
        n_resamples=bootstrap_resamples,
        seed=seed,
    )

    predictions = test[["sample_id", "row", "target_class", "label"]].copy()
    predictions["y_pred"] = y_pred
    for i, cls in enumerate(classes):
        predictions[f"p_{cls}"] = y_prob[:, i]

    return {
        "model": model_name,
        "feature_set": feature_set,
        "task": task,
        "split_policy": split_policy,
        "classes": list(classes),
        "n_features": len(features),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "tuning_cv_macro_f1": None if np.isnan(cv_score) else round(cv_score, 6),
        "best_params": best_params,
        "val_macro_f1": round(val_macro_f1, 6),
        "calibration_method": _calibration_method(model_name),
        "test": {
            "segment_level": segment_metrics,
            "measurement_level": measurement_metrics,
            "bootstrap": {"segment": segment_ci, "measurement": measurement_ci},
        },
        "predictions": predictions,
    }
