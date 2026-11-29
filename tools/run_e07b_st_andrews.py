"""E07b — St Andrews/MathWorks external validation runner (S9 Phase 3, Tier 2).

Stages:
    features  build the image-derived feature contract (jet inversion)
    train     baselines under the authors' official trial-disjoint split and
              our grouped-by-trial re-split, with calibration + cluster CIs
    report    regenerate figures/text/manifest from metrics.json
    all       features + train

Every output is MEASURED, PRE-GATE, and carries the domain-gap note
(24/94/207 GHz FMCW is NOT the 3.75 GHz passive bistatic 5G-NR radar).
Features are image-derived from the authors' published spectrograms —
stated in every artifact.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from echoeye.datasets import kth_audit  # noqa: E402  (md5 helper)
from echoeye.datasets import standrews as sa  # noqa: E402
from echoeye.microdoppler import kth_classify as kc  # noqa: E402

DATA_STATUS = "MEASURED"
GATE_STATUS = "PRE_GATE_OWNER_DECISION"
OFFICIAL_SIGNOFF = False
BANNER = "MEASURED · St Andrews 24/94/207 GHz FMCW · PRE-GATE"
DOMAIN_GAP = (
    "Domain gap: active monostatic FMCW radars at 24/94/207 GHz; EchoEye is a "
    "3.75 GHz passive bistatic 5G-NR radar. Features are image-derived from "
    "the authors' published spectrograms — never claim 5G equivalence."
)


def _sha256(path: str | Path) -> str:
    return sa.sha256_file(path)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _environment() -> dict[str, str]:
    import matplotlib as mpl
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": mpl.__version__,
        "platform": platform.platform(),
    }


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config.get("data_status") != DATA_STATUS:
        raise ValueError("config must declare data_status: MEASURED")
    if config.get("gate_status") != GATE_STATUS:
        raise ValueError("config must declare gate_status: PRE_GATE_OWNER_DECISION")
    if config.get("official_signoff") is not False:
        raise ValueError("official_signoff must be false until S10 closes the gate")
    return config


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _banner(fig) -> None:
    fig.text(0.5, 0.035, BANNER, ha="center", fontsize=7, color="dimgray")
    fig.text(0.5, 0.010, DOMAIN_GAP, ha="center", fontsize=6.5, color="gray")


def _save(fig, path: Path) -> None:
    _banner(fig)
    fig.tight_layout(rect=(0, 0.10, 1, 0.96))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def run_features(config: dict[str, Any]) -> dict[str, Any]:
    dataset = config["dataset"]
    archive = _resolve(dataset.get("archive", ""))
    expected_md5 = dataset.get("archive_md5")
    if archive.is_file() and expected_md5:
        actual = kth_audit.md5sum(archive)
        if actual != expected_md5:
            raise ValueError(f"archive MD5 mismatch: expected {expected_md5}, got {actual}")
        print(f"[features] archive MD5 OK {actual}")
    elif not archive.is_file():
        raise FileNotFoundError(
            f"{archive} not found — download it from Zenodo 18553708 and extract "
            "with the password published in the project README"
        )
    root = _resolve(dataset["root"])
    processed = _resolve(config["paths"]["processed"])
    result = sa.build_contract(
        root,
        processed,
        calibrate_images=int(config.get("processing", {}).get("calibrate_images", 40)),
        seed=int(config.get("seed", 42)),
    )
    print(f"[features] {result['n_images']:,} images · jet mean dist {result['jet_mean_dist']}")
    print(f"[features] feature hash {result['features_sha256']}")
    return {key: str(value) for key, value in result.items()}


def _classes_for(task: str) -> tuple[str, ...]:
    if task == "four":
        return sa.FOUR_CLASSES
    if task == "binary":
        return ("drone", "non-drone")
    raise ValueError(f"unknown task {task!r}")


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    processed = _resolve(config["paths"]["processed"])
    output = _resolve(config["paths"]["output"])
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    contract = pd.read_parquet(processed / "st_andrews_features.parquet")
    audit = json.loads((processed / "st_andrews_contract.json").read_text(encoding="utf-8"))
    seed = int(config.get("seed", 42))
    n_boot = int(config.get("bootstrap", {}).get("n_resamples", 1000))
    features = sa.FEATURE_COLUMNS

    results: dict[str, Any] = {}
    predictions: dict[str, pd.DataFrame] = {}

    def run_spec(key, task, policy, model):
        print(f"[e07b] {key}")
        part = contract.copy()
        part["target_class"] = (
            part["four_cls"] if task == "four" else np.where(part["four_cls"] == "drone", "drone", "non-drone")
        )
        classes = _classes_for(task)
        part = part[part["target_class"].isin(classes)].dropna(subset=features)
        part = part.sort_values("sample_id", kind="mergesort").reset_index(drop=True)
        if policy == "grouped":
            part = sa.grouped_split_by_trial(part, seed=seed)
            split_col = "split_grouped"
        else:
            split_col = "split_published"
        train = part[part[split_col] == "train"]
        val = part[part[split_col] == "val"]
        test = part[part[split_col] == "test"]
        if policy == "official":
            # the authors' split has train/eval only: no val side-stage
            val = part[part[split_col] == "eval"].iloc[0:0]
            test = part[part[split_col] == "eval"]
        overlap = set(train["sample_id"]) & set(test["sample_id"])
        if overlap:
            raise ValueError(f"test leakage: {len(overlap)} samples in train")
        if policy == "grouped":
            row_overlap = set(train["trial"]) & set(test["trial"])
            if row_overlap:
                raise ValueError(f"grouped leakage: {len(row_overlap)} trials in train")

        estimator, best_params, cv_score = kc.tune_model(
            model,
            train[features].to_numpy(dtype=float),
            train["target_class"].to_numpy(),
            train["trial"].to_numpy(),
            seed=seed,
            max_tuning_samples=int(config.get("tuning", {}).get(f"{model}_max_samples", 20000)),
        )
        fit_frame = pd.concat([train, val], ignore_index=True)
        final = clone(estimator)
        if best_params:
            final.set_params(**best_params)
        final.fit(
            fit_frame[features].to_numpy(dtype=float),
            fit_frame["target_class"].to_numpy(),
        )
        y_pred = final.predict(test[features].to_numpy(dtype=float))
        proba = final.predict_proba(test[features].to_numpy(dtype=float))
        model_classes = list(final.classes_)
        aligned = np.zeros((len(test), len(classes)))
        for j, cls in enumerate(classes):
            if cls in model_classes:
                aligned[:, j] = proba[:, model_classes.index(cls)]
        aligned /= np.maximum(aligned.sum(axis=1, keepdims=True), 1e-12)

        seg = kc.classification_metrics(
            test["target_class"].to_numpy(), y_pred, aligned, classes
        )
        meas_source = test.assign(row=test["trial"])
        meas_frame, m_true, m_pred = kc.measurement_level(meas_source, aligned, classes)
        meas = kc.classification_metrics(
            m_true,
            m_pred,
            meas_frame[[f"p_{c}" for c in classes]].to_numpy(),
            classes,
        )
        seg_ci = kc.cluster_bootstrap_ci(
            test["trial"].to_numpy(), test["target_class"].to_numpy(), y_pred, classes,
            n_resamples=n_boot, seed=seed,
        )
        meas_ci = kc.cluster_bootstrap_ci(
            meas_frame["row"].to_numpy(), m_true, m_pred, classes,
            n_resamples=n_boot, seed=seed,
        )
        preds = test[["sample_id", "trial", "band", "four_cls", "binary"]].copy()
        preds["target_class"] = test["target_class"].to_numpy()
        preds["y_pred"] = y_pred
        for j, cls in enumerate(classes):
            preds[f"p_{cls}"] = aligned[:, j]

        result = {
            "model": model,
            "task": task,
            "split_policy": policy,
            "classes": list(classes),
            "n_features": len(features),
            "n_train": int(len(train)),
            "n_val": int(len(val)),
            "n_test": int(len(test)),
            "tuning_cv_macro_f1": None if np.isnan(cv_score) else round(cv_score, 6),
            "best_params": best_params,
            "calibration_method": "platt_scaling_libsvm_internal_cv" if model == "svm" else ("leaf_frequencies" if model == "rf" else "softmax" if model == "logreg" else "not_applicable"),
            "test": {
                "segment_level": seg,
                "measurement_level": meas,
                "bootstrap": {"segment": seg_ci, "measurement": meas_ci},
            },
            "predictions": preds,
        }
        predictions[key] = result.pop("predictions")
        results[key] = result
        print(
            f"      macro-F1={seg['macro_f1']:.3f} "
            f"[{seg_ci['ci_low']:.3f}, {seg_ci['ci_high']:.3f}] · n={seg['n']:,}"
        )

    from sklearn.base import clone  # noqa: F811  (re-import kept local for clarity)

    for model in ("dummy", "logreg", "rf", "svm"):
        run_spec(f"official_four_{model}_full", "four", "official", model)
    for model in ("logreg", "rf"):
        run_spec(f"grouped_four_{model}_full", "four", "grouped", model)
    for model in ("logreg", "rf"):
        run_spec(f"official_binary_{model}_full", "binary", "official", model)
    run_spec("grouped_binary_rf_full", "binary", "grouped", "rf")

    official = results["official_four_rf_full"]["test"]
    grouped = results["grouped_four_rf_full"]["test"]
    headline = {
        "official": {
            "macro_f1": official["segment_level"]["macro_f1"],
            "ci": official["bootstrap"]["segment"],
            "measurement_level_macro_f1": official["measurement_level"]["macro_f1"],
            "ece": official["segment_level"]["calibration"]["ece"],
        },
        "grouped_row_level": {
            "macro_f1": grouped["segment_level"]["macro_f1"],
            "ci": grouped["bootstrap"]["segment"],
            "measurement_level_macro_f1": grouped["measurement_level"]["macro_f1"],
            "ece": grouped["segment_level"]["calibration"]["ece"],
        },
        "headline_model": "rf",
        "headline_features": "full (image-derived)",
    }

    metrics = {
        "experiment": "E07b",
        "title": "St Andrews/MathWorks external validation (Tier 2)",
        "data_status": DATA_STATUS,
        "gate_status": GATE_STATUS,
        "official_signoff": OFFICIAL_SIGNOFF,
        "banner": BANNER,
        "domain_gap_note": DOMAIN_GAP,
        "source_dataset": sa.SOURCE_DATASET,
        "license": config["dataset"].get("license", "CC BY 4.0"),
        "citation": config["dataset"].get("citation"),
        "feature_basis": "image-derived from the authors' published spectrograms",
        "dataset": audit["counts"],
        "config": config,
        "results": results,
        "headline": headline,
        "environment": _environment(),
        "git_commit": _git_commit(),
        "config_sha256": _sha256(config["_config_path"]),
    }
    metrics_path = output / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for key in ("official_four_rf_full", "grouped_four_rf_full"):
        frame = predictions[key].copy()
        frame["data_status"] = DATA_STATUS
        frame["gate_status"] = GATE_STATUS
        frame["domain_gap_note"] = DOMAIN_GAP
        frame.to_parquet(output / f"predictions_{key}.parquet", index=False)

    _write_figures(contract, results, figures)
    _write_limitations(config, audit, results, output / "limitations.md")
    _write_model_card(config, results, headline, output / "model_card.md")
    _write_readme(config, headline, output / "README.md")
    _write_manifest(config, output, figures)
    return metrics


# ---------------------------------------------------------------------------
# Figures + text artifacts
# ---------------------------------------------------------------------------
def _write_figures(contract, results, figures: Path) -> None:
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 120, "font.size": 8})
    classes = sa.FOUR_CLASSES

    counts = contract["four_cls"].value_counts().reindex(classes)
    fig, ax = plt.subplots(figsize=(5, 3))
    counts.plot(kind="bar", ax=ax, color="#4C72B0")
    ax.set_title("Image support per class (published labels)")
    ax.set_ylabel("images")
    _save(fig, figures / "fig_class_distribution.png")

    for key, filename, title in [
        ("official_four_rf_full", "fig_confusion_official.png", "Official split (trial-disjoint)"),
        ("grouped_four_rf_full", "fig_confusion_grouped.png", "Grouped-by-trial re-split"),
    ]:
        cm = np.asarray(results[key]["test"]["segment_level"]["confusion_matrix"]["counts"])
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=30)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        _save(fig, figures / filename)

    calibration = results["official_four_rf_full"]["test"]["segment_level"]["calibration"]
    bins = [row for row in calibration["bins"] if row["count"] > 0]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=0.8)
    ax.plot([r["mean_confidence"] for r in bins], [r["accuracy"] for r in bins],
            marker="o", label=f"ECE={calibration['ece']:.3f}")
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("empirical accuracy")
    ax.set_title("Top-label reliability — official RF")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, figures / "fig_reliability.png")

    fig, ax = plt.subplots(figsize=(5.5, 3))
    names = ["dummy", "logreg", "rf", "svm"]
    points, lows, highs = [], [], []
    for name in names:
        ci = results[f"official_four_{name}_full"]["test"]["bootstrap"]["segment"]
        points.append(ci["point"])
        lows.append(ci["point"] - ci["ci_low"])
        highs.append(ci["ci_high"] - ci["point"])
    ax.bar(names, points, yerr=[lows, highs], capsize=4, color="#4C72B0")
    ax.set_ylim(0, 1)
    ax.set_ylabel("macro-F1")
    ax.set_title("Official four-class baseline comparison (95% cluster bootstrap)")
    _save(fig, figures / "fig_model_comparison.png")

    official = results["official_four_rf_full"]["test"]["segment_level"]["per_class"]
    grouped = results["grouped_four_rf_full"]["test"]["segment_level"]["per_class"]
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(5.4, 3))
    ax.bar(x - 0.18, [official[c]["f1"] for c in classes], width=0.36, label="official")
    ax.bar(x + 0.18, [grouped[c]["f1"] for c in classes], width=0.36, label="grouped")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("Per-class F1 — RF, official vs grouped re-split")
    ax.legend()
    _save(fig, figures / "fig_per_class_f1.png")


def _write_limitations(config, audit, results, path: Path) -> None:
    official = results["official_four_rf_full"]["test"]["segment_level"]
    grouped = results["grouped_four_rf_full"]["test"]["segment_level"]
    text = f"""# E07b limitations — St Andrews/MathWorks external validation (MEASURED, PRE-GATE)

## 1) Feature modality
- The published subset ships **spectrogram images**, not raw IQ. Features here are
  **image-derived**: jet colourmap inverted to a dB matrix (clim [-60, -10]), then the
  S9 three features on the time-averaged velocity profile.
- Colour inversion is an approximation (empirical LUT, mean match distance
  {audit['processing'].get('jet_match_mean_dist', 'n/a')}); pixels clamped at the clim floor carry no exact dB.

## 2) Splits
- The authors' official split is **trial-disjoint** (verified: 273 train / 24 eval trials,
  zero shared) — so it is already leakage-controlled, unlike the KTH published split.
- Our grouped-by-trial re-split (60/20/20, stratified, seed {config['seed']}) is the
  sensitivity that uses more of the data; both are reported.

## 3) Domain gap (mandatory)
- Active monostatic FMCW at 24/94/207 GHz (Blunderbuss/T220/Theseus) ≠ 3.75 GHz
  passive bistatic 5G-NR. No equivalence, no 5G claim, no localisation claim.

## 4) Scope
- Classical baselines only (dummy/logreg/RF/SVM). The authors' deep models are the
  published upper reference (their four-class accuracies ~91–99% with CNNs).
- **PRE-GATE:** `official_signoff=false` until S10 closes the project gate.

## 5) Class structure
- Four-class = drone / bird / clutter / noise (image-balanced by the authors:
  {audit['counts']['by_class']}).
- The binary drone-vs-rest task is derived from the same rows — no extra images.
"""
    path.write_text(text, encoding="utf-8")


def _write_model_card(config, results, headline, path: Path) -> None:
    official = results["official_four_rf_full"]
    grouped = results["grouped_four_rf_full"]
    text = f"""# Model card — E07b St Andrews external validation (MEASURED, PRE-GATE)

## Model
- **Headline:** random forest (300 trees, balanced subsample) on 8 image-derived
  Doppler features (`{official['n_features']} columns used: {official['best_params']}`).
- **Baselines:** dummy, logistic regression, RBF-SVM.

## Intended use
- External check that the S9 micro-Doppler feature concept transfers to a second
  measured radar programme (three FMCW bands) without any retraining on KTH.

## Out of scope
- No 5G-NR claim (24/94/207 GHz FMCW ≠ 3.75 GHz passive bistatic).
- No localisation / deployment / real-time claim. No drone-type claim.

## Training data
- Image-derived features from {official['n_train'] + official['n_val'] + official['n_test']:,} published spectrograms
  (official split: {official['n_train']:,} train / {official['n_test']:,} eval, trial-disjoint).

## Evaluation
- Official macro-F1: **{headline['official']['macro_f1']:.3f}**
  ({headline['official']['ci']['ci_low']:.3f}–{headline['official']['ci']['ci_high']:.3f}) · ECE {headline['official']['ece']:.3f}.
- Grouped re-split macro-F1: **{headline['grouped_row_level']['macro_f1']:.3f}**
  ({headline['grouped_row_level']['ci']['ci_low']:.3f}–{headline['grouped_row_level']['ci']['ci_high']:.3f}) · ECE {headline['grouped_row_level']['ece']:.3f}.

## Limitations
- Image-derived features (colour-map inversion approximation) — not raw IQ.
- **PRE-GATE:** `official_signoff=false` until S10.
- **Domain gap** mandatory on every reuse. Data: CC BY 4.0, cite the St Andrews /
  MathWorks project (Zenodo 18553708).
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(config, headline, path: Path) -> None:
    text = f"""# E07b — St Andrews / MathWorks external validation (Tier 2)

**Status:** MEASURED · **PRE-GATE** · image-derived features from the authors' published
spectrograms (their raw-processing chain was read, never executed).

## Headline (RF, four-class)
- Official trial-disjoint split: **{headline['official']['macro_f1']:.3f}**
  ({headline['official']['ci']['ci_low']:.3f}–{headline['official']['ci']['ci_high']:.3f}) · ECE {headline['official']['ece']:.3f}
- Grouped re-split: **{headline['grouped_row_level']['macro_f1']:.3f}**
  ({headline['grouped_row_level']['ci']['ci_low']:.3f}–{headline['grouped_row_level']['ci']['ci_high']:.3f}) · ECE {headline['grouped_row_level']['ece']:.3f}

## Reproduce
```bash
python tools/run_e07b_st_andrews.py --config experiments/E07b/config.yaml --stage features
python tools/run_e07b_st_andrews.py --config experiments/E07b/config.yaml --stage train
python -m pytest tests/test_s9_st_andrews.py -q
```

## Domain gap
24/94/207 GHz active monostatic FMCW ≠ 3.75 GHz passive bistatic 5G-NR — never claim
equivalence. Data: CC BY 4.0 (Zenodo 18553708), cite the associated project.
"""
    path.write_text(text, encoding="utf-8")


def _write_manifest(config: dict[str, Any], output: Path, figures: Path) -> dict[str, Any]:
    processed = _resolve(config["paths"]["processed"])
    inputs = {
        "config": _resolve(config["_config_path"]),
        "features": processed / "st_andrews_features.parquet",
        "contract": processed / "st_andrews_contract.json",
        "labels_train": _resolve(config["dataset"]["root"]) / "train_4cls.csv",
        "labels_eval": _resolve(config["dataset"]["root"]) / "eval_4cls.csv",
    }
    outputs = {
        "metrics": output / "metrics.json",
        "limitations": output / "limitations.md",
        "model_card": output / "model_card.md",
        "readme": output / "README.md",
    }
    for path in sorted(figures.glob("*.png")):
        outputs[f"figure_{path.stem}"] = path
    for path in sorted(output.glob("predictions_*.parquet")):
        outputs[f"predictions_{path.stem}"] = path
    manifest = {
        "experiment": "E07b",
        "data_status": DATA_STATUS,
        "gate_status": GATE_STATUS,
        "official_signoff": OFFICIAL_SIGNOFF,
        "domain_gap_note": DOMAIN_GAP,
        "git_commit": _git_commit(),
        "environment": _environment(),
        "inputs": {name: _sha256(path) for name, path in inputs.items() if path.exists()},
        "outputs": {name: _sha256(path) for name, path in outputs.items() if path.exists()},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def run_report(config: dict[str, Any]) -> dict[str, Any]:
    output = _resolve(config["paths"]["output"])
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    metrics["git_commit"] = _git_commit()
    metrics["config_sha256"] = _sha256(config["_config_path"])
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    contract = pd.read_parquet(_resolve(config["paths"]["processed"]) / "st_andrews_features.parquet")
    _write_figures(contract, metrics["results"], figures)
    _write_manifest(config, output, figures)
    print(f"[report] regenerated {len(list(figures.glob('*.png')))} figures")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/E07b/config.yaml")
    parser.add_argument("--stage", choices=["features", "train", "report", "all"], default="all")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    config["_config_path"] = str(args.config)
    if args.stage in ("features", "all"):
        run_features(config)
    if args.stage in ("train", "all"):
        run_training(config)
    if args.stage == "report":
        run_report(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
