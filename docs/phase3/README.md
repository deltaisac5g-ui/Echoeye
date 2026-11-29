# S9 Phase 3 — KTH / E07 (MEASURED, PRE-GATE)

This folder is the Phase 3 deliverable for the S9 Micro-Doppler / STFT role.

> **التقرير المبني والرسومات بتتوزع منفصلين** (قرار صاحبة المشروع 2026-11-29):
> `S9_MicroDoppler_Phase3_Report_EN.pdf/.docx` + `figures_phase3/` مش جزء من
> الحزمة — بتتبعت من مصدر منفصل. المصدر النصي `phase3_report.md` موجود هنا،
> وروابط الـfigures جواه تشير لمجلد بيوزع بره الحزمة.

## Files

| File | Purpose |
|---|---|
| `phase3_report.md` | Single-source Markdown report (built PDF/DOCX + figures distributed separately) |

## Headline numbers (random forest, full centre-cell features)

| Evaluation | Macro-F1 | 95% CI | ECE |
|---|---:|---|---:|
| Official segment-level | 0.950 | 0.922–0.966 | 0.012 |
| **Grouped-by-row (leakage-controlled)** | **0.908** | 0.774–0.977 | 0.006 |
| Binary drone vs bird (official) | 0.951 | 0.912–0.973 | — |

## The finding that matters

All **130 of 130** measurement rows contribute segments to more than one
official split. The published split is segment-level, so the official score
is optimistic. The grouped-by-row result is the leakage-controlled estimate
and is the number to quote for generalisation.

## Provenance

- Dataset: KTH Drone/Bird/Human, 77 GHz FMCW, Zenodo 5896641, CC BY 4.0.
- Raw size: 1,555,196,683 bytes; MD5 `01d66ba7b1ccc04477a9e69b2813f251`.
- Evidence: `experiments/E07/` (metrics, figures, model card, manifest).
- Contract: `data/processed/kth/kth_features.parquet` (75,868 × 43).
- Revision: see the title page of the distributed report.

## Status

**MEASURED · PRE-GATE.** `official_e07_signoff=false` until S10 closes the
project-wide simulation gate. The synthetic S9 chain, `features.parquet`, and
E06 are untouched.

**Domain gap:** KTH is a 77 GHz FMCW monostatic radar; EchoEye is a 3.75 GHz
passive bistatic 5G-NR radar. Same micro-Doppler physics, different radar —
never claim equivalence.
