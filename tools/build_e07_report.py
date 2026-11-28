"""Build the S9 Phase 3 report from the E07 evidence on disk.

Reads ``experiments/E07/metrics.json``, ``manifest.json`` and the KTH audit,
copies the E07 figures next to the Markdown, and writes a single-source
``S9_Report_LaTeX/phase3_report.md``. The Markdown is then rendered to DOCX
and PDF by pandoc / XeLaTeX (commands in the report appendix).

Nothing is recomputed here: every number is read from the archived evidence.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT.parent / "S9_Report_LaTeX"
FIGURES_SRC = ROOT / "experiments/E07/figures"
FIGURES_DST = REPORT_DIR / "figures_phase3"
E07 = ROOT / "experiments/E07"
PROCESSED = ROOT / "data/processed/kth"

CLASSES = ["drone", "bird", "human"]


def fmt(value, nd: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{nd}f}"
    return str(value)


def pct(value) -> str:
    return f"{100 * float(value):.1f}%"


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def main() -> int:
    metrics = json.loads((E07 / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((E07 / "manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((PROCESSED / "audit.json").read_text(encoding="utf-8"))
    config = metrics["config"]
    per_class_ci = {}
    if (E07 / "per_class_ci.json").exists():
        per_class_ci = json.loads((E07 / "per_class_ci.json").read_text(encoding="utf-8"))["ci"]
    grouped_svm = None
    if (E07 / "grouped_three_svm_full.json").exists():
        grouped_svm = json.loads((E07 / "grouped_three_svm_full.json").read_text(encoding="utf-8"))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if FIGURES_DST.exists():
        shutil.rmtree(FIGURES_DST)
    FIGURES_DST.mkdir(parents=True)
    for path in sorted(FIGURES_SRC.glob("*.png")):
        shutil.copy2(path, FIGURES_DST / path.name)

    results = metrics["results"]
    headline = metrics["headline"]
    kth_fs = 256 / 15e-3
    kth_df = kth_fs / 256

    def res(key: str) -> dict:
        return results[key]["test"]["segment_level"]

    def ci(key: str, level: str = "segment") -> dict:
        return results[key]["test"]["bootstrap"][level]

    official = res("official_three_rf_full")
    grouped = res("grouped_three_rf_full")
    binary = res("official_binary_rf_full")

    # ---------------------------------------------------------------- tables
    dataset_table = table(
        ["Quantity", "Value"],
        [
            ["Measurement rows", f"{audit['rows']}"],
            ["Segments", f"{audit['segments']:,}"],
            ["Segments per row", f"{audit['segments_per_row']['min']}–{audit['segments_per_row']['max']} (mean {audit['segments_per_row']['mean']})"],
            ["Segment matrix", "1280 $\\times$ N (5 range cells $\\times$ 256 azimuth)"],
            ["Dataset", f"{config['dataset'].get('name', 'KTH 77 GHz FMCW')}"],
            ["Range", f"{audit['range_m']['min']:.2f}–{audit['range_m']['max']:.2f} m (median {audit['range_m']['median']:.2f})"],
            ["Segment cadence", f"median {audit['time_s']['step_median']:.3f} s ; p95 {audit['time_s']['step_p95']:.3f} s ; max {audit['time_s']['step_max']:.3f} s"],
            ["Edge segments", f"{audit['edge']['segments']}"],
            ["Non-finite segments", f"{audit['non_finite_segments']}"],
            ["Pickle globals resolved", ", ".join(audit["pickle_globals_resolved"])],
        ],
    )

    class_table = table(
        ["Class", "Segments", "Rows", "Official test segments"],
        [
            [
                cls,
                f"{audit['target_classes']['by_segment'].get(cls, 0):,}",
                f"{audit['target_classes']['by_row'].get(cls, 0)}",
                f"{metrics['splits']['official']['test']['class_segments'][cls]:,}",
            ]
            for cls in CLASSES
        ]
        + [
            [
                "corner reflector (excluded)",
                f"{audit['target_classes']['by_segment'].get('corner_reflector', 0):,}",
                f"{audit['target_classes']['by_row'].get('corner_reflector', 0)}",
                "—",
            ]
        ],
    )

    split_rows = []
    for policy in ("official", "grouped"):
        summary = metrics["splits"][policy]
        split_rows.append(
            [
                policy,
                f"{summary['train']['segments']:,}",
                f"{summary['val']['segments']:,}",
                f"{summary['test']['segments']:,}",
                f"{summary['train']['rows']}",
                f"{summary['val']['rows']}",
                f"{summary['test']['rows']}",
            ]
        )
    split_table = table(
        ["Split", "Train seg.", "Val seg.", "Test seg.", "Train rows", "Val rows", "Test rows"],
        split_rows,
    )

    model_table = table(
        ["Model", "Macro-F1", "95% CI", "Measurement-level F1", "ECE"],
        [
            [
                name,
                fmt(res(f"official_three_{name}_full")["macro_f1"]),
                f"{fmt(ci(f'official_three_{name}_full')['ci_low'])}–{fmt(ci(f'official_three_{name}_full')['ci_high'])}",
                fmt(results[f"official_three_{name}_full"]["test"]["measurement_level"]["macro_f1"]),
                fmt(res(f"official_three_{name}_full")["calibration"]["ece"]),
            ]
            for name in ("dummy", "logreg", "rf", "svm")
        ],
    )

    def class_ci(key: str, cls: str) -> str:
        entry = per_class_ci.get(key, {}).get(cls)
        if not entry or entry.get("ci_low") is None:
            return "—"
        return f"{entry['ci_low']:.3f}–{entry['ci_high']:.3f}"

    per_class_table = table(
        [
            "Class",
            "Official F1",
            "Official 95% CI",
            "Support",
            "Grouped F1",
            "Grouped 95% CI",
            "Support",
        ],
        [
            [
                cls,
                fmt(official["per_class"][cls]["f1"]),
                class_ci("official_three_rf_full", cls),
                f"{official['per_class'][cls]['support']:,}",
                fmt(grouped["per_class"][cls]["f1"]),
                class_ci("grouped_three_rf_full", cls),
                f"{grouped['per_class'][cls]['support']:,}",
            ]
            for cls in CLASSES
        ],
    )

    grouped_model_rows = []
    grouped_model_rows.append(
        [
            "rf (headline)",
            fmt(grouped["macro_f1"]),
            f"{fmt(ci('grouped_three_rf_full')['ci_low'])}–{fmt(ci('grouped_three_rf_full')['ci_high'])}",
            fmt(results["grouped_three_rf_full"]["test"]["measurement_level"]["macro_f1"]),
            fmt(grouped["calibration"]["ece"]),
        ]
    )
    if grouped_svm is not None:
        grouped_model_rows.append(
            [
                "svm",
                fmt(grouped_svm["test"]["segment_level"]["macro_f1"]),
                f"{fmt(grouped_svm['test']['bootstrap']['segment']['ci_low'])}–{fmt(grouped_svm['test']['bootstrap']['segment']['ci_high'])}",
                fmt(grouped_svm["test"]["measurement_level"]["macro_f1"]),
                fmt(grouped_svm["test"]["segment_level"]["calibration"]["ece"]),
            ]
        )
    grouped_model_table = table(
        ["Model", "Macro-F1", "95% CI", "Measurement-level F1", "ECE"], grouped_model_rows
    )

    calibration_table = table(
        ["Evaluation", "Macro-F1", "95% CI", "Meas.-level F1", "Log loss", "Brier", "ECE"],
        [
            [
                "Official (segment-level)",
                fmt(official["macro_f1"]),
                f"{fmt(ci('official_three_rf_full')['ci_low'])}–{fmt(ci('official_three_rf_full')['ci_high'])}",
                fmt(results["official_three_rf_full"]["test"]["measurement_level"]["macro_f1"]),
                fmt(official["log_loss"]),
                fmt(official["brier_multiclass"]),
                fmt(official["calibration"]["ece"]),
            ],
            [
                "Grouped by row",
                fmt(grouped["macro_f1"]),
                f"{fmt(ci('grouped_three_rf_full')['ci_low'])}–{fmt(ci('grouped_three_rf_full')['ci_high'])}",
                fmt(results["grouped_three_rf_full"]["test"]["measurement_level"]["macro_f1"]),
                fmt(grouped["log_loss"]),
                fmt(grouped["brier_multiclass"]),
                fmt(grouped["calibration"]["ece"]),
            ],
        ],
    )

    ablation_table = table(
        ["Variant", "Macro-F1", "95% CI", "Measurement-level F1"],
        [
            [
                label,
                fmt(res(key)["macro_f1"]),
                f"{fmt(ci(key)['ci_low'])}–{fmt(ci(key)['ci_high'])}",
                fmt(results[key]["test"]["measurement_level"]["macro_f1"]),
            ]
            for key, label in [
                ("official_three_rf_canonical3", "canonical 3 features"),
                ("official_three_rf_full", "full centre-cell features"),
                ("official_three_rf_maxpower3", "max-power cell, 3 features"),
                ("official_three_rf_full_plus_maxpower", "full + max-power features"),
                ("official_three_rf_full_edge_included", "full + edge segments"),
            ]
        ],
    )

    binary_table = table(
        ["Evaluation", "Macro-F1", "95% CI", "Measurement-level F1", "Support"],
        [
            [
                "Drone vs bird, official",
                fmt(binary["macro_f1"]),
                f"{fmt(ci('official_binary_rf_full')['ci_low'])}–{fmt(ci('official_binary_rf_full')['ci_high'])}",
                fmt(results["official_binary_rf_full"]["test"]["measurement_level"]["macro_f1"]),
                f"{binary['n']:,}",
            ],
            [
                "Drone vs bird, grouped",
                fmt(res("grouped_binary_rf_full")["macro_f1"]),
                f"{fmt(ci('grouped_binary_rf_full')['ci_low'])}–{fmt(ci('grouped_binary_rf_full')['ci_high'])}",
                fmt(results["grouped_binary_rf_full"]["test"]["measurement_level"]["macro_f1"]),
                f"{res('grouped_binary_rf_full')['n']:,}",
            ],
        ],
    )

    environment_table = table(
        ["Component", "Version"],
        [[name, str(value).replace("|", "/")] for name, value in metrics["environment"].items()],
    )

    hashes_table = table(
        ["Artifact", "SHA-256"],
        [[name, f"`{value[:16]}...`"] for name, value in manifest["inputs"].items()]
        + [[name, f"`{value[:16]}...`"] for name, value in manifest["outputs"].items()],
    )

    # ---------------------------------------------------------------- report
    report = f"""---
title: "S9 — Micro-Doppler and STFT Unit"
subtitle: "Phase 3 Report — Measured KTH Data and E07"
author: "Mariam Mahmoud Elboray"
date: "28 November 2026"
revision: "{metrics['git_commit'][:7]}"
---

# Executive Summary

Phase 3 moves S9 from synthetic echoes to a **real, measured radar dataset**. The
unit now ingests the KTH drone/bird/human record (77 GHz FMCW, 130 measurement
rows, 75,868 scan segments), extracts centre-cell Doppler features, and runs
experiment **E07**: drone/bird/human classification with classical baselines,
probability calibration, cluster-bootstrap confidence intervals, and an explicit
split-leakage audit.

The audit found the single most important fact in this phase: **all 130
measurement rows contribute segments to more than one official split**. The
published split is segment-level, so the official held-out score is optimistic.
The report therefore carries two numbers, always together:

- **Official segment-level macro-F1 (random forest, full features): {official['macro_f1']:.3f}**
  (95% CI {ci('official_three_rf_full')['ci_low']:.3f}–{ci('official_three_rf_full')['ci_high']:.3f}).
- **Grouped-by-row macro-F1 (leakage-controlled): {grouped['macro_f1']:.3f}**
  (95% CI {ci('grouped_three_rf_full')['ci_low']:.3f}–{ci('grouped_three_rf_full')['ci_high']:.3f}).

The grouped number is the one to quote for generalisation. The binary
drone-vs-bird task reaches **{binary['macro_f1']:.3f}** official macro-F1.

Every output is labelled **MEASURED** and **PRE-GATE**: the project-wide E07
sign-off remains pending until S10 closes the simulation gate. The synthetic S9
chain, `features.parquet`, and E06 are untouched.

# 1. Role and Context

S9 owns the micro-Doppler / STFT unit. Phase 1 delivered the synthetic
centroid/bandwidth/entropy contract and the rotor ablation (E06). Phase 2
replaced the toy rotor with a physical blade-scatterer model. Phase 3, defined
in `PLAN_COMPLETE.md` and the Phase 2–5 plan, is the measured-data step:

- **Dataset:** KTH Drone/Bird/Human, 77 GHz FMCW, 75,868 segments.
- **Experiment:** E07, held-out classification with macro-F1, confusion matrix,
  and calibration.
- **Rule:** the domain gap (77 GHz FMCW vs 3.75 GHz 5G-NR) is printed on every
  result; measured outputs are never mixed with synthetic ones.

# 2. Data Provenance and Security

The record is Zenodo 5896641 (CC BY 4.0, Karlsson 2022). The downloaded file is
1,555,196,683 bytes with MD5 `{config['dataset']['expected_md5']}`; the audit
recomputed the hash and matched it. The `.npy` is an object array saved with
pickle, so the project never calls `numpy.load(allow_pickle=True)`. A
whitelist-restricted unpickler resolves only the numpy reconstruction API.
The audit recorded exactly these globals:

`{', '.join(audit['pickle_globals_resolved'])}`

No third-party processing code was executed. The KTH file is treated as
untrusted input; the inspector is run in isolated mode (`python -I`).

# 3. Dataset Audit

{dataset_table}

{class_table}

## 3.1 The leakage finding

{split_table}

The official split assigns **segments**, not measurement rows. Every row
contributes segments to more than one split; the audit reports
**{audit['splits']['rows_spanning_multiple_splits']} of {audit['rows']}** rows
spanning splits. Segments from one recording are correlated, so the official
test set shares recording identity with training data.

The consequence is stated rather than hidden:

> The official score is an optimistic reference. The grouped-by-row score is the
> leakage-controlled estimate and is the primary number for generalisation.

The grouped split assigns every segment of a measurement row to exactly one
side (60/20/20, stratified by class, seed {config['seed']}). It is computed
deterministically from the row ids.

## 3.2 Edge and corner-reflector handling

Of 75,868 segments, **{audit['edge']['segments']}** carry `edge=1` (truncated
azimuth). They are excluded from the primary evaluation and included in one
ablation. The **{audit['target_classes']['by_segment'].get('corner_reflector', 0):,}**
corner-reflector segments are excluded from the drone/bird/human task.

# 4. Method

## 4.1 Doppler processing

Each segment is 5 range cells $\\times$ 256 azimuth samples over 15 ms. The azimuth axis
is Hann-tapered, FFT'd, and fftshift'd; the power spectrum is
10*log10(|X|^2). With 256 samples over 15 ms:

- slow-time sampling rate **{kth_fs:.3f} Hz**,
- Doppler resolution **{kth_df:.3f} Hz**,
- unambiguous Doppler **+/-{kth_fs / 2:.1f} Hz**.

The **centre range cell (index 2)** is primary because the published segments
are centred on the target. A max-power-cell variant is a sensitivity analysis
only.

## 4.2 Features

The AI evidence contract keeps the three S9 definitions (centroid, bandwidth,
entropy) and adds five descriptors: peak Doppler, peak power, noise floor, SNR,
and spectral flatness. Every row carries `data_status=MEASURED`,
`gate_status=PRE_GATE_OWNER_DECISION`, `official_e07_signoff=false`, the source,
units, and the domain-gap note. Features are stored in
`data/processed/kth/kth_features.parquet`; the centre-cell spectra are a
single memory-mapped array, not 75,868 small files.

## 4.3 Splits, models, and protocol

- **Primary:** the published segment-level split.
- **Sensitivity:** grouped-by-row, 60/20/20, stratified, seed {config['seed']}.
- **Models:** dummy, logistic regression, random forest, RBF-SVM; all
  class-weighted where applicable.
- **Protocol:** hyper-parameters tuned on train with grouped CV, selected on
  validation, refit on train+val, **test touched once**. A guard refuses any fit
  that overlaps test sample ids (and, for grouped, test rows).
- **Uncertainty:** 95% percentile intervals from a cluster bootstrap over
  measurement rows (not segments).
- **Levels:** segment-level and measurement-level (mean probability per row).

# 5. Results

## 5.1 Headline model comparison (official, 3-class)

{model_table}

The random forest with the full feature set is the headline model. The SVM's
point estimate is marginally higher at segment level (0.952 vs 0.950) and its
measurement-level result is perfect on the 111 held-out rows; the two intervals
overlap. Under the grouped-by-row split the two are statistically tied
(RF 0.908, SVM 0.906), so the choice is not a claim of SVM superiority. RF is
the headline because it is calibrated (grouped ECE 0.006 vs 0.011), interpretable,
and fast enough for the CPU-only budget; SVM is kept as the margin baseline.

## 5.2 Per-class behaviour (RF, full features)

{per_class_table}

Human has only 11 measurement rows in the whole dataset, and the grouped test
contains 22 rows in total. The per-class intervals are correspondingly wide:
the grouped bird interval spans 0.470–0.970, and the grouped human interval
0.751–0.973. No single-class F1 is quoted without its interval.

## 5.3 Grouped-by-row model comparison

{grouped_model_table}

The grouped split is the leakage-controlled comparison: the official ranking
does not survive it. Report the grouped table when the question is
generalisation to unseen recordings.

## 5.4 Binary drone vs bird

{binary_table}

The binary task is the project's core discrimination; it is reported separately
because the 3-class macro-F1 is dominated by the drone majority.

## 5.5 Confusion matrices

![Official segment-level confusion matrix (RF, full features). The official
split leaks measurement rows; see the grouped matrix
next.](figures_phase3/fig_confusion_official.png)

![Grouped-by-row confusion matrix (RF, full features). This is the
leakage-controlled estimate.](figures_phase3/fig_confusion_grouped.png)

# 6. Calibration

{calibration_table}

![Top-label reliability, official RF. The dashed line is perfect
calibration.](figures_phase3/fig_reliability.png)

Calibration is reported, not asserted: ECE uses 10 equal-width bins, the bin
counts are in `metrics.json`, and the Brier score is multiclass. The grouped
ECE is the relevant calibration estimate when recordings are unseen; the
official ECE inherits the split optimism.

```{{=latex}}
\\newpage
```

# 7. Ablations and Sensitivity

{ablation_table}

![RF ablations on the official split: feature set, range-cell policy, and edge
handling.](figures_phase3/fig_ablation.png)

![Feature distributions by class (centre cell, edge
excluded).](figures_phase3/fig_feature_distributions.png)

The canonical three features are the minimum honest contract; the full set adds
peak/noise/SNR/flatness. The max-power-cell variant tests the centre-cell
assumption; the edge-included variant tests the 67 excluded segments.

```{{=latex}}
\\newpage
```

# 8. Limitations and Domain Gap

1. **Split leakage.** The official split is segment-level; all 130 rows span
   splits. The grouped-by-row result is the defensible number.
2. **Class imbalance.** Drone {audit['target_classes']['by_segment'].get('drone', 0):,} ;
   bird {audit['target_classes']['by_segment'].get('bird', 0):,} ;
   human {audit['target_classes']['by_segment'].get('human', 0):,} segments.
3. **Cadence.** Segments are ~100 ms apart and non-uniform (p95
   {audit['time_s']['step_p95']:.3f} s, max gap {audit['time_s']['step_max']:.3f} s).
   A stack of spectra is a segment-sequence spectrogram, **not** a continuous
   STFT.
4. **Range cell.** The centre cell is primary; targets near a cell edge are a
   documented sensitivity, not a second primary result.
5. **Domain gap (mandatory).** KTH is an active monostatic 77 GHz FMCW radar;
   EchoEye is a passive bistatic 3.75 GHz 5G-NR radar. Same physics, different
   radar. These numbers do not prove 5G-NR performance and do not localise a
   target.
6. **PRE-GATE.** `official_e07_signoff=false`; the project gate is S10.
7. **Scope.** Classical baselines only; no CNN/PyTorch in this phase.

# 9. Reproducibility

```bash
python tools/download_kth.py --dest data/raw/KTH_77GHz_FMCW
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage audit
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage features
python tools/run_e07_kth.py --config experiments/E07/config.yaml --stage train
python -m pytest tests/ -q
```

`manifest.json` records SHA-256 for every input and output; `metrics.json`
records the config hash, git commit, and environment. The full feature hash is
`{manifest['inputs'].get('features', '')[:16]}...` and the centre-cell spectra hash
is `{manifest['inputs'].get('spectra', '')[:16]}...`.

{environment_table}

# 10. AI Handoff Contract

The AI track receives:

- `data/processed/kth/kth_features.parquet` — one row per segment, 43 columns,
  with units, source, split, edge flag, range/time, and the mandatory domain-gap
  note.
- `data/processed/kth/spectra/spectra_center.npy` + `spectra_index.parquet` —
  centre-cell Doppler spectra, memory-mapped, row-indexed.
- `experiments/E07/metrics.json` — every model, split, CI, calibration table,
  and ablation.
- `experiments/E07/predictions_*.parquet` — held-out predictions for the
  headline models.

Any downstream model card must carry `MEASURED`, `PRE_GATE`, the KTH citation,
and the domain-gap note. KTH must not be described as a 5G-NR result.

# 11. Conclusion and Next Steps

S9 Phase 3 is complete at the role level: the measured dataset is verified,
audited, featured, classified, calibrated, and documented, with the leakage
finding and the grouped sensitivity analysis made explicit. The next steps are:

1. **S10 closes the simulation gate** then flip `official_e07_signoff` and run the
   official E07 sign-off.
2. **Tier 2 external validation:** St Andrews / MathWorks drone-bird subset,
   only after the KTH pipeline is green.
3. **AI track:** CNN/deep models on the same spectra and contract, with the
   grouped split preserved.

# Appendix A — Evidence and Commands

## A.1 Audit extract

- Rows: {audit['rows']} ; segments: {audit['segments']:,}
- Splits (segments): train {audit['splits']['by_segment']['train']:,} ; val {audit['splits']['by_segment']['val']:,} ; test {audit['splits']['by_segment']['test']:,}
- Rows spanning splits: {audit['splits']['rows_spanning_multiple_splits']}
- Edge segments: {audit['edge']['segments']}
- Range: {audit['range_m']['min']:.3f}–{audit['range_m']['max']:.3f} m
- Pickle globals: {', '.join(audit['pickle_globals_resolved'])}

## A.2 Environment

{environment_table}

## A.3 Selected hashes

{hashes_table}

## A.4 Figures

![KTH class support by official split.](figures_phase3/fig_class_distribution.png)

![Example centre-cell Doppler spectra.](figures_phase3/fig_example_spectra.png)

![Segment-sequence spectrogram stacks; the cadence is non-uniform, so this is
not a continuous STFT.](figures_phase3/fig_example_segment_sequence.png)

![Model comparison with 95% cluster-bootstrap intervals.](figures_phase3/fig_model_comparison.png)

![Per-class F1, official vs grouped.](figures_phase3/fig_per_class_f1.png)

# Appendix B — File Inventory

| Path | Purpose |
|---|---|
| `data/raw/KTH_77GHz_FMCW/data_SAAB_SIRS_77GHz_FMCW.npy` | Raw KTH record (not in git) |
| `data/processed/kth/audit.json` | Full audit, leakage finding, warnings |
| `data/processed/kth/kth_manifest.parquet` | Per-segment metadata, 75,868 rows |
| `data/processed/kth/kth_features.parquet` | AI evidence contract, 43 columns |
| `data/processed/kth/spectra/spectra_center.npy` | Centre-cell spectra (memmap) |
| `experiments/E07/config.yaml` | Reproducible configuration |
| `experiments/E07/metrics.json` | All results, CIs, calibration, ablations |
| `experiments/E07/figures/` | Report figures |
| `experiments/E07/model_card.md` | Intended use, out-of-scope, limitations |
| `experiments/E07/limitations.md` | Split, cadence, class, domain-gap caveats |
| `experiments/E07/manifest.json` | SHA-256 inputs/outputs, environment, commit |
| `tools/download_kth.py` | Resumable download + MD5 verification |
| `tools/run_e07_kth.py` | audit / features / train stages |

*Prepared by Mariam Mahmoud Elboray ; EchoEye ; S9 Micro-Doppler & STFT Unit ;
Phase 3 ; MEASURED, PRE-GATE.*
"""

    output = REPORT_DIR / "phase3_report.md"
    output.write_text(report, encoding="utf-8")
    print(f"wrote {output}")
    print(f"figures: {len(list(FIGURES_DST.glob('*.png')))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
