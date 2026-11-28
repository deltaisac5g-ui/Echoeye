"""E07 — KTH 77 GHz FMCW held-out micro-Doppler classification (S9 Phase 3).

Stages:
    audit     verify MD5, full KTH audit, manifest
    features  Doppler features + spectra memmap + evidence contract
    train     baselines, calibration, cluster-bootstrap CIs, ablations
    all       audit + features + train

Every output is MEASURED, PRE-GATE, and carries the 77 GHz vs 5G domain gap.
The official KTH split is segment-level and leaks measurement rows; the
grouped-by-row result is the leakage-controlled estimate and is reported
next to the official one.

Usage:
    python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage all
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from echoeye.datasets import kth, kth_audit  # noqa: E402
from echoeye.microdoppler import kth_classify as kc  # noqa: E402
from echoeye.microdoppler import kth_features as kf  # noqa: E402

DATA_STATUS = "MEASURED"
GATE_STATUS = "PRE_GATE_OWNER_DECISION"
OFFICIAL_E07_SIGNOFF = False
BANNER = "MEASURED · KTH 77 GHz FMCW · PRE-GATE (official E07 sign-off pending S10)"
BANNER_SHORT = "MEASURED · KTH 77 GHz FMCW · PRE-GATE"
DOMAIN_GAP = (
    "Domain gap: KTH is a 77 GHz FMCW monostatic radar with a mechanically "
    "scanned antenna; EchoEye is a 3.75 GHz passive bistatic 5G-NR radar. "
    "Same micro-Doppler physics, different radar — never claim equivalence."
)
DOMAIN_GAP_SHORT = "Domain gap: 77 GHz FMCW vs 3.75 GHz passive 5G-NR — NOT equivalent"


def _sha256(path: str | Path) -> str:
    return kf.sha256_file(path)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _environment() -> dict[str, str]:
    import matplotlib as mpl
    import pandas as pd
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
    if config.get("official_e07_signoff") is not False:
        raise ValueError("official_e07_signoff must be false until S10 closes")
    return config


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _banner(fig) -> None:
    fig.text(0.5, 0.035, BANNER_SHORT, ha="center", fontsize=7, color="dimgray")
    fig.text(0.5, 0.010, DOMAIN_GAP_SHORT, ha="center", fontsize=6.5, color="gray")


def _save(fig, path: Path) -> None:
    _banner(fig)
    fig.tight_layout(rect=(0, 0.10, 1, 0.96))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def run_audit(config: dict[str, Any]) -> dict[str, Any]:
    dataset = config["dataset"]
    raw = _resolve(dataset["raw_path"])
    processed = _resolve(config["paths"]["processed"])
    expected_md5 = dataset.get("expected_md5")
    if expected_md5:
        actual = kth_audit.md5sum(raw)
        if actual != expected_md5:
            raise ValueError(f"raw MD5 mismatch: expected {expected_md5}, got {actual}")
        print(f"[audit] MD5 OK {actual}")
    paths = kth_audit.write_audit_bundle(raw, processed)
    audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
    if "expected_rows" in dataset and audit["rows"] != dataset["expected_rows"]:
        raise ValueError(f"row count {audit['rows']} != expected {dataset['expected_rows']}")
    if "expected_segments" in dataset and audit["segments"] != dataset["expected_segments"]:
        raise ValueError(
            f"segment count {audit['segments']} != expected {dataset['expected_segments']}"
        )
    print(f"[audit] {audit['rows']} rows · {audit['segments']:,} segments")
    print(f"[audit] leakage_detected={audit['leakage_detected']} "
          f"(rows spanning splits: {audit['splits']['rows_spanning_multiple_splits']})")
    return {"audit": audit, "paths": {key: str(value) for key, value in paths.items()}}


def run_features(config: dict[str, Any]) -> dict[str, Any]:
    dataset = config["dataset"]
    raw = _resolve(dataset["raw_path"])
    processed = _resolve(config["paths"]["processed"])
    result = kf.extract_features(raw, processed)
    print(f"[features] {result['n_segments']:,} segments")
    print(f"[features] feature hash {result['features_sha256']}")
    return {key: str(value) for key, value in result.items()}


# --------------------------------------------------------------------------
# Experiment matrix
# --------------------------------------------------------------------------
def _specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for model in ("dummy", "logreg", "rf", "svm"):
        for feature_set in ("canonical3", "full"):
            specs.append(
                {
                    "key": f"official_three_{model}_{feature_set}",
                    "policy": "official",
                    "task": "three",
                    "model": model,
                    "feature_set": feature_set,
                    "exclude_edge": True,
                }
            )
    for model in ("logreg", "rf"):
        specs.append(
            {
                "key": f"official_binary_{model}_full",
                "policy": "official",
                "task": "binary",
                "model": model,
                "feature_set": "full",
                "exclude_edge": True,
            }
        )
    for model in ("logreg", "rf"):
        specs.append(
            {
                "key": f"grouped_three_{model}_full",
                "policy": "grouped",
                "task": "three",
                "model": model,
                "feature_set": "full",
                "exclude_edge": True,
            }
        )
    specs.append(
        {
            "key": "grouped_binary_rf_full",
            "policy": "grouped",
            "task": "binary",
            "model": "rf",
            "feature_set": "full",
            "exclude_edge": True,
        }
    )
    for feature_set in ("maxpower3", "full_plus_maxpower"):
        specs.append(
            {
                "key": f"official_three_rf_{feature_set}",
                "policy": "official",
                "task": "three",
                "model": "rf",
                "feature_set": feature_set,
                "exclude_edge": True,
            }
        )
    specs.append(
        {
            "key": "official_three_rf_full_edge_included",
            "policy": "official",
            "task": "three",
            "model": "rf",
            "feature_set": "full",
            "exclude_edge": False,
        }
    )
    return specs


def _tuning_cap(model: str, config: dict[str, Any]) -> int:
    tuning = config.get("tuning", {})
    return int(
        tuning.get(
            f"{model}_max_samples",
            20_000,
        )
    )


def run_report(config: dict[str, Any]) -> dict[str, Any]:
    """Regenerate figures, text artifacts, and the manifest from metrics.json.

    Used after a successful training stage when only a figure/style fix is
    needed — it never retrains and never touches the test split.
    """
    processed = _resolve(config["paths"]["processed"])
    output = _resolve(config["paths"]["output"])
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    df = kc.load_features(processed / "kth_features.parquet")
    audit = json.loads((processed / "audit.json").read_text(encoding="utf-8"))
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    results = metrics["results"]
    # Refresh provenance on the archived metrics after a code commit.
    metrics["git_commit"] = _git_commit()
    metrics["config_sha256"] = _sha256(config["_config_path"])
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    _write_figures(config, df, results, figures)
    _write_limitations(config, audit, results, output / "limitations.md")
    _write_model_card(config, audit, results, metrics["headline"], output / "model_card.md")
    _write_readme(config, metrics["headline"], output / "README.md")
    _write_manifest(config, output, figures)
    print(f"[report] regenerated {len(list(figures.glob('*.png')))} figures and text artifacts")
    return metrics


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    processed = _resolve(config["paths"]["processed"])
    output = _resolve(config["paths"]["output"])
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    features_path = processed / "kth_features.parquet"
    audit_path = processed / "audit.json"
    df = kc.load_features(features_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    seed = int(config.get("seed", 42))
    n_boot = int(config.get("bootstrap", {}).get("n_resamples", 1000))

    results: dict[str, Any] = {}
    predictions: dict[str, pd.DataFrame] = {}
    for index, spec in enumerate(_specs(), start=1):
        print(f"[e07] {index:02d} {spec['key']}")
        task_df = kc.filter_dataset(
            df,
            task=spec["task"],
            exclude_edge=spec["exclude_edge"],
        )
        if spec["policy"] == "grouped":
            task_df = kc.grouped_split_by_row(task_df, seed=seed)
            split_col = "split_grouped"
        else:
            split_col = "split"

        result = kc.fit_and_evaluate(
            task_df,
            feature_set=spec["feature_set"],
            model_name=spec["model"],
            task=spec["task"],
            split_col=split_col,
            split_policy=spec["policy"],
            seed=seed,
            max_tuning_samples=_tuning_cap(spec["model"], config),
            bootstrap_resamples=n_boot,
        )
        result["edge_included"] = not spec["exclude_edge"]
        predictions[spec["key"]] = result.pop("predictions")
        results[spec["key"]] = result
        metrics = result["test"]["segment_level"]
        ci = result["test"]["bootstrap"]["segment"]
        print(
            f"      macro-F1={metrics['macro_f1']:.3f} "
            f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] · n={metrics['n']:,}"
        )

    official = results["official_three_rf_full"]
    grouped = results["grouped_three_rf_full"]
    binary = results["official_binary_rf_full"]
    headline = {
        "official_segment_level": {
            "macro_f1": official["test"]["segment_level"]["macro_f1"],
            "ci": official["test"]["bootstrap"]["segment"],
            "measurement_level_macro_f1": official["test"]["measurement_level"]["macro_f1"],
            "ece": official["test"]["segment_level"]["calibration"]["ece"],
        },
        "grouped_row_level": {
            "macro_f1": grouped["test"]["segment_level"]["macro_f1"],
            "ci": grouped["test"]["bootstrap"]["segment"],
            "measurement_level_macro_f1": grouped["test"]["measurement_level"]["macro_f1"],
            "ece": grouped["test"]["segment_level"]["calibration"]["ece"],
        },
        "binary_drone_vs_bird_official": {
            "macro_f1": binary["test"]["segment_level"]["macro_f1"],
            "ci": binary["test"]["bootstrap"]["segment"],
            "measurement_level_macro_f1": binary["test"]["measurement_level"]["macro_f1"],
        },
        "headline_model": "rf",
        "headline_features": "full",
    }

    splits = {
        "official": kc.split_summary(
            kc.filter_dataset(df, task="three", exclude_edge=True), "split"
        ),
        "grouped": kc.split_summary(
            kc.grouped_split_by_row(
                kc.filter_dataset(df, task="three", exclude_edge=True), seed=seed
            ),
            "split_grouped",
        ),
    }

    metrics = {
        "experiment": "E07",
        "title": config.get("title", "KTH held-out micro-Doppler classification"),
        "data_status": DATA_STATUS,
        "gate_status": GATE_STATUS,
        "official_e07_signoff": OFFICIAL_E07_SIGNOFF,
        "banner": BANNER,
        "domain_gap_note": DOMAIN_GAP,
        "source_dataset": kth.KTH_SOURCE,
        "license": config["dataset"].get("license", "CC BY 4.0"),
        "citation": config["dataset"].get("citation"),
        "dataset": {
            "rows": audit["rows"],
            "segments": audit["segments"],
            "labels_by_segment": audit["labels"]["by_segment"],
            "target_classes_by_segment": audit["target_classes"]["by_segment"],
            "splits_by_segment": audit["splits"]["by_segment"],
            "edge_segments": audit["edge"]["segments"],
            "range_m": audit["range_m"],
            "time_s": audit["time_s"],
            "pickle_globals_resolved": audit["pickle_globals_resolved"],
        },
        "leakage_finding": {
            "rows_total": audit["rows"],
            "rows_spanning_multiple_splits": audit["splits"]["rows_spanning_multiple_splits"],
            "leakage_detected": audit["leakage_detected"],
            "official_split_note": (
                "The published split is segment-level: every measurement row contributes "
                "segments to more than one split. The official score is therefore "
                "optimistic; the grouped-by-row result is the leakage-controlled estimate."
            ),
        },
        "config": config,
        "splits": splits,
        "results": results,
        "headline": headline,
        "environment": _environment(),
        "git_commit": _git_commit(),
    }

    metrics["config_sha256"] = _sha256(config["_config_path"])
    metrics_path = output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    for key in ("official_three_rf_full", "grouped_three_rf_full", "official_binary_rf_full"):
        frame = predictions[key].copy()
        frame["model"] = results[key]["model"]
        frame["feature_set"] = results[key]["feature_set"]
        frame["split_policy"] = results[key]["split_policy"]
        frame["data_status"] = DATA_STATUS
        frame["gate_status"] = GATE_STATUS
        frame["domain_gap_note"] = DOMAIN_GAP
        frame.to_parquet(output / f"predictions_{key}.parquet", index=False)

    _write_figures(config, df, results, figures)
    _write_limitations(config, audit, results, output / "limitations.md")
    _write_model_card(config, audit, results, headline, output / "model_card.md")
    _write_readme(config, headline, output / "README.md")

    _write_manifest(config, output, figures)
    return metrics


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _write_figures(
    config: dict[str, Any], df: pd.DataFrame, results: dict[str, Any], figures: Path
) -> None:
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 120, "font.size": 8})
    three = kc.filter_dataset(df, task="three", exclude_edge=True)

    # 1) class distribution
    fig, ax = plt.subplots(figsize=(6, 3))
    counts = (
        three.groupby(["split", "target_class"]).size().unstack(fill_value=0).reindex(
            ["train", "val", "test"]
        )
    )
    counts.plot(kind="bar", ax=ax, color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_title("KTH class support by official split (segments)")
    ax.set_xlabel("split")
    ax.set_ylabel("segments")
    ax.legend(title="class")
    _save(fig, figures / "fig_class_distribution.png")

    # 2) feature distributions
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, column in zip(
        axes,
        [
            "center_doppler_centroid_hz",
            "center_doppler_bandwidth_hz",
            "center_doppler_entropy",
        ],
    ):
        data = [three.loc[three["target_class"] == cls, column].to_numpy() for cls in kc.CLASS_ORDER]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(kc.CLASS_ORDER) + 1))
        ax.set_xticklabels(list(kc.CLASS_ORDER))
        ax.set_title(column.replace("center_", "").replace("_", " "))
        ax.grid(alpha=0.25)
    fig.suptitle("KTH centre-cell Doppler features by class (edge excluded)")
    _save(fig, figures / "fig_feature_distributions.png")

    # 3) example spectra + 4) segment sequence
    index = pd.read_parquet(_resolve(config["paths"]["processed"]) / "spectra" / "spectra_index.parquet")
    spectra = np.load(
        _resolve(config["paths"]["processed"]) / "spectra" / "spectra_center.npy", mmap_mode="r"
    )
    f = np.fft.fftshift(np.fft.fftfreq(kf.KTH_NPERSEG, d=1.0 / kth.KTH_FS_SLOW_HZ))
    test = three[three["split"] == "test"]
    selected = []
    for cls in kc.CLASS_ORDER:
        candidates = test[test["target_class"] == cls].sort_values("sample_id")
        if candidates.empty:
            continue
        row = candidates.iloc[len(candidates) // 2]
        selected.append(row)

    fig, axes = plt.subplots(1, len(selected), figsize=(10, 3), sharey=True)
    if len(selected) == 1:
        axes = [axes]
    for ax, row in zip(axes, selected):
        spectrum_row = int(index.loc[index["sample_id"] == row["sample_id"], "spectrum_row"].iloc[0])
        ax.plot(f, spectra[spectrum_row], linewidth=0.8)
        ax.set_title(f"{row['target_class']} · {row['sample_id']}")
        ax.set_xlabel("Doppler (Hz)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("power (dB)")
    fig.suptitle("Example centre-cell Doppler spectra (MEASURED)")
    _save(fig, figures / "fig_example_spectra.png")

    fig, axes = plt.subplots(1, len(selected), figsize=(11, 3.2))
    if len(selected) == 1:
        axes = [axes]
    for ax, row in zip(axes, selected):
        row_index = index[index["row"] == row["row"]].sort_values("time_s")
        rows = row_index["spectrum_row"].to_numpy()
        if len(rows) == 0:
            continue
        image = np.asarray(spectra[rows])
        ax.imshow(
            image,
            aspect="auto",
            origin="lower",
            extent=[f.min(), f.max(), -0.5, len(rows) - 0.5],
            cmap="magma",
        )
        ax.set_title(f"{row['target_class']} · row {row['row']}")
        ax.set_xlabel("Doppler (Hz)")
    axes[0].set_ylabel("segment index (non-uniform ~10 Hz cadence)")
    fig.suptitle("Segment-sequence spectrogram stacks — NOT a continuous STFT")
    _save(fig, figures / "fig_example_segment_sequence.png")

    # 5) confusion matrices
    for key, filename, title in [
        ("official_three_rf_full", "fig_confusion_official.png", "Official split (segment-level; leaks rows)"),
        ("grouped_three_rf_full", "fig_confusion_grouped.png", "Grouped-by-row split (leakage-controlled)"),
    ]:
        cm = np.asarray(results[key]["test"]["segment_level"]["confusion_matrix"]["counts"])
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(kc.CLASS_ORDER)))
        ax.set_yticks(range(len(kc.CLASS_ORDER)))
        ax.set_xticklabels(kc.CLASS_ORDER, rotation=30)
        ax.set_yticklabels(kc.CLASS_ORDER)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        _save(fig, figures / filename)

    # 6) reliability
    calibration = results["official_three_rf_full"]["test"]["segment_level"]["calibration"]
    bins = [row for row in calibration["bins"] if row["count"] > 0]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    conf = [row["mean_confidence"] for row in bins]
    acc = [row["accuracy"] for row in bins]
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=0.8)
    ax.plot(conf, acc, marker="o", label=f"ECE={calibration['ece']:.3f}")
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("empirical accuracy")
    ax.set_title("Top-label reliability — official RF")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, figures / "fig_reliability.png")

    # 7) per-class F1 official vs grouped
    fig, ax = plt.subplots(figsize=(5.2, 3))
    official = results["official_three_rf_full"]["test"]["segment_level"]["per_class"]
    grouped = results["grouped_three_rf_full"]["test"]["segment_level"]["per_class"]
    x = np.arange(len(kc.CLASS_ORDER))
    ax.bar(x - 0.18, [official[c]["f1"] for c in kc.CLASS_ORDER], width=0.36, label="official")
    ax.bar(x + 0.18, [grouped[c]["f1"] for c in kc.CLASS_ORDER], width=0.36, label="grouped")
    ax.set_xticks(x)
    ax.set_xticklabels(kc.CLASS_ORDER)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("Per-class F1 — RF, full features")
    ax.legend()
    _save(fig, figures / "fig_per_class_f1.png")

    # 8) model comparison with CI
    fig, ax = plt.subplots(figsize=(5.5, 3))
    names = ["dummy", "logreg", "rf", "svm"]
    points = []
    lows = []
    highs = []
    for name in names:
        ci = results[f"official_three_{name}_full"]["test"]["bootstrap"]["segment"]
        points.append(ci["point"])
        lows.append(ci["point"] - ci["ci_low"])
        highs.append(ci["ci_high"] - ci["point"])
    ax.bar(names, points, yerr=[lows, highs], capsize=4, color="#4C72B0")
    ax.set_ylim(0, 1)
    ax.set_ylabel("macro-F1")
    ax.set_title("Official 3-class baseline comparison (95% cluster bootstrap)")
    _save(fig, figures / "fig_model_comparison.png")

    # 9) ablations
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    keys = [
        ("official_three_rf_canonical3", "canonical3"),
        ("official_three_rf_full", "full"),
        ("official_three_rf_maxpower3", "maxpower3"),
        ("official_three_rf_full_plus_maxpower", "full+maxpower"),
        ("official_three_rf_full_edge_included", "full+edge"),
    ]
    values = [results[key]["test"]["segment_level"]["macro_f1"] for key, _ in keys]
    ax.bar([label for _, label in keys], values, color="#55A868")
    ax.set_ylim(0, 1)
    ax.set_ylabel("macro-F1")
    ax.set_title("RF ablations — official split")
    _save(fig, figures / "fig_ablation.png")


# --------------------------------------------------------------------------
# Text artifacts
# --------------------------------------------------------------------------
def _write_limitations(
    config: dict[str, Any], audit: dict[str, Any], results: dict[str, Any], path: Path
) -> None:
    official = results["official_three_rf_full"]["test"]["segment_level"]["macro_f1"]
    grouped = results["grouped_three_rf_full"]["test"]["segment_level"]["macro_f1"]
    text = f"""# E07 limitations — KTH 77 GHz FMCW (MEASURED, PRE-GATE)

## 1) Split leakage is the headline caveat
- **{audit['splits']['rows_spanning_multiple_splits']} of {audit['rows']} measurement rows**
  contribute segments to more than one official split. The official segment-level
  split is therefore optimistic: segments from the same recording appear in train
  and test.
- Official macro-F1: **{official:.3f}**. Grouped-by-row macro-F1: **{grouped:.3f}**.
  The grouped number is the leakage-controlled estimate and is the one to quote for
  generalisation. Both are reported, never the official number alone.

## 2) Time cadence
- 256 azimuth samples span 15 ms, so fs_slow = **{kth.KTH_FS_SLOW_HZ:.3f} Hz** and the
  Doppler resolution is **{kth.KTH_FS_SLOW_HZ / kth.KTH_AZIMUTH_SAMPLES:.3f} Hz**.
- Scan segments are ~100 ms apart on average (median
  {audit['time_s']['step_median']} s, p95 {audit['time_s']['step_p95']} s, max gap
  {audit['time_s']['step_max']:.3f} s). A stack of segment spectra is a
  **segment-sequence spectrogram**, not a continuous STFT.

## 3) Range cell
- The published segments are centred on the target; the primary analysis uses the
  centre cell (index 2). The max-power-cell variant is a sensitivity analysis, not
  a second primary result.

## 4) Edge and corner-reflector samples
- **{audit['edge']['segments']} segments** carry edge=1 (truncated azimuth). They are
  excluded from the primary evaluation; the edge-included ablation is reported.
- **{audit['target_classes']['by_segment'].get('corner_reflector', 0):,} corner-reflector
  segments** are excluded from the drone/bird/human task.

## 5) Class imbalance
- Drone: {audit['target_classes']['by_segment'].get('drone', 0):,} segments ·
  bird: {audit['target_classes']['by_segment'].get('bird', 0):,} ·
  human: {audit['target_classes']['by_segment'].get('human', 0):,}.
- Human has only 11 measurement rows, so its grouped-by-row CIs are wide. Do not
  quote a single human F1 without the interval.

## 6) Domain gap (mandatory, never remove)
- KTH is an **active monostatic 77 GHz FMCW** radar with a mechanically scanned
  antenna. EchoEye is a **passive bistatic 3.75 GHz 5G-NR** radar. Same physics,
  different radar. These numbers do **not** prove performance on 5G-NR, do not
  localise a target, and are not a deployment claim.

## 7) Scope guards
- Classical baselines only (dummy, logistic regression, random forest, RBF-SVM);
  no CNN/PyTorch in this phase.
- **PRE-GATE:** the project-wide simulation gate (S10) is not closed, so
  `official_e07_signoff` is **false**. This is a role-level Phase 3 baseline.
- Licences: KTH data is CC BY 4.0; cite Karlsson (2022) and Zenodo 5896641.
"""
    path.write_text(text, encoding="utf-8")


def _write_model_card(
    config: dict[str, Any],
    audit: dict[str, Any],
    results: dict[str, Any],
    headline: dict[str, Any],
    path: Path,
) -> None:
    official = results["official_three_rf_full"]
    grouped = results["grouped_three_rf_full"]
    text = f"""# Model card — E07 KTH micro-Doppler classifier (MEASURED, PRE-GATE)

## Model
- **Headline model:** random forest (300 trees, balanced subsample), full centre-cell
  Doppler feature set ({official['n_features']} features).
- **Secondary baselines:** dummy, logistic regression, RBF-SVM with Platt scaling.
- **Hyper-parameters (headline):** `{json.dumps(official['best_params'])}`.
- **Trained on:** KTH 77 GHz FMCW segments, official train split, refit after
  train+val selection. Test split was touched once.

## Intended use
- Research baseline for drone/bird/human micro-Doppler classification on the KTH
  dataset; a bridge to the AI track's measured-data work.
- Appropriate for comparing feature sets, classifiers, calibration, and split
  policies under a documented protocol.

## Out of scope
- **No 5G-NR claim.** 77 GHz FMCW monostatic ≠ 3.75 GHz passive bistatic OFDM.
- No localisation, tracking, deployment, safety-critical, or real-time claim.
- No fine-grained drone-model identification claim (D1–D6 support is descriptive).
- No CNN/deep-learning claim in this phase.

## Training data
- {audit['rows']} measurement rows · {audit['segments']:,} segments ·
  drone {audit['target_classes']['by_segment'].get('drone', 0):,} ·
  bird {audit['target_classes']['by_segment'].get('bird', 0):,} ·
  human {audit['target_classes']['by_segment'].get('human', 0):,}.
- Corner reflector excluded from the 3-class task; edge segments excluded from the
  primary evaluation.

## Evaluation
- Official segment-level macro-F1: **{headline['official_segment_level']['macro_f1']:.3f}**
  (95% CI {headline['official_segment_level']['ci']['ci_low']:.3f}–
  {headline['official_segment_level']['ci']['ci_high']:.3f}).
- Grouped-by-row macro-F1: **{headline['grouped_row_level']['macro_f1']:.3f}**
  (95% CI {headline['grouped_row_level']['ci']['ci_low']:.3f}–
  {headline['grouped_row_level']['ci']['ci_high']:.3f}).
- Measurement-level macro-F1: official
  {headline['official_segment_level']['measurement_level_macro_f1']:.3f} ·
  grouped {headline['grouped_row_level']['measurement_level_macro_f1']:.3f}.
- Calibration: ECE official {headline['official_segment_level']['ece']:.3f} ·
  grouped {headline['grouped_row_level']['ece']:.3f}; Brier and reliability tables
  are in `metrics.json`.

## Calibration
- Random forest probabilities are leaf frequencies; logistic regression is softmax;
  SVM uses Platt scaling (libsvm internal CV). Reliability tables and bin counts are
  shipped in `metrics.json`; do not describe the model as calibrated without them.

## Limitations
- Every measurement row spans >1 official split; the official number is optimistic.
  Quote the grouped-by-row result for generalisation.
- Human support is 11 rows; intervals are wide.
- Segment-sequence cadence is ~10 Hz and non-uniform; not a continuous STFT.
- **Domain gap** (77 GHz FMCW vs 3.75 GHz passive 5G-NR) is mandatory on every reuse.
- **PRE-GATE:** `official_e07_signoff=false` until S10 closes the simulation gate.

## Licence / citation
- Data: CC BY 4.0, A. Karlsson, Zenodo 5896641, 2022 IEEE Radar Conference.
- Code: this repository's licence.
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(config: dict[str, Any], headline: dict[str, Any], path: Path) -> None:
    text = f"""# E07 — KTH 77 GHz FMCW micro-Doppler classification

**Status:** MEASURED · **PRE-GATE** (official E07 sign-off pending S10) · SYNTHETIC
chain untouched.

## Headline
- Official segment-level macro-F1 (RF, full features):
  **{headline['official_segment_level']['macro_f1']:.3f}**
  (95% CI {headline['official_segment_level']['ci']['ci_low']:.3f}–
  {headline['official_segment_level']['ci']['ci_high']:.3f}).
- Grouped-by-row (leakage-controlled) macro-F1:
  **{headline['grouped_row_level']['macro_f1']:.3f}**
  (95% CI {headline['grouped_row_level']['ci']['ci_low']:.3f}–
  {headline['grouped_row_level']['ci']['ci_high']:.3f}).
- Binary drone-vs-bird macro-F1:
  **{headline['binary_drone_vs_bird_official']['macro_f1']:.3f}**.

> The official split is segment-level: all 130 measurement rows contribute segments
> to more than one split. The grouped-by-row number is the one to quote.

## Reproduce
```bash
python tools/download_kth.py --dest data/raw/KTH_77GHz_FMCW
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage all
python -m pytest tests/ -q
```

## Files
- `metrics.json` — every model, split, metric, CI, calibration table, ablation.
- `figures/` — class support, features, example spectra, segment sequences,
  confusion matrices, reliability, per-class F1, model comparison, ablations.
- `predictions_*.parquet` — held-out predictions for the headline models.
- `limitations.md`, `model_card.md`, `manifest.json`.

## Domain gap
77 GHz FMCW monostatic mechanically scanned ≠ 3.75 GHz passive bistatic 5G-NR.
Same micro-Doppler physics, different radar — never claim equivalence.
"""
    path.write_text(text, encoding="utf-8")


def _write_manifest(config: dict[str, Any], output: Path, figures: Path) -> dict[str, Any]:
    processed = _resolve(config["paths"]["processed"])
    inputs = {
        "config": _resolve(config.get("_config_path", "experiments/E07/config.yaml")),
        "raw": _resolve(config["dataset"]["raw_path"]),
        "audit": processed / "audit.json",
        "manifest": processed / "kth_manifest.parquet",
        "features": processed / "kth_features.parquet",
        "spectra_index": processed / "spectra" / "spectra_index.parquet",
        "spectra": processed / "spectra" / "spectra_center.npy",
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
    for name in ("per_class_ci.json", "grouped_three_svm_full.json"):
        path = output / name
        if path.exists():
            outputs[name] = path
    manifest = {
        "experiment": "E07",
        "data_status": DATA_STATUS,
        "gate_status": GATE_STATUS,
        "official_e07_signoff": OFFICIAL_E07_SIGNOFF,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/E07/config.yaml")
    parser.add_argument(
        "--stage",
        choices=["audit", "features", "train", "report", "all"],
        default="all",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="smoke-test row limit")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    config["_config_path"] = str(args.config)
    if args.stage in ("audit", "all"):
        run_audit(config)
    if args.stage in ("features", "all"):
        if args.max_rows is not None:
            dataset = config["dataset"]
            raw = _resolve(dataset["raw_path"])
            processed = _resolve(config["paths"]["processed"])
            kf.extract_features(raw, processed, max_rows=args.max_rows)
        else:
            run_features(config)
    if args.stage in ("train", "all"):
        run_training(config)
    if args.stage == "report":
        run_report(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
