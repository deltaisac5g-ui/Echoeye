"""S8 detection metrics — measured from explicit truth/no-target masks."""
from __future__ import annotations

import numpy as np


def detection_metrics(detections: np.ndarray, truth: np.ndarray) -> dict:
    """Compute Pd, Pfa, precision, recall and confusion counts cell-wise.

    ``truth`` must be an independently supplied target-cell mask. It must
    never be inferred from detections. Pfa is per eligible non-target cell.
    """
    det = np.asarray(detections, dtype=bool)
    gt = np.asarray(truth, dtype=bool)
    if det.shape != gt.shape or det.ndim != 2:
        raise ValueError("detections and truth must be same-shape 2-D masks")
    tp = int(np.count_nonzero(det & gt))
    fp = int(np.count_nonzero(det & ~gt))
    fn = int(np.count_nonzero(~det & gt))
    tn = int(np.count_nonzero(~det & ~gt))
    positives, negatives = tp + fn, fp + tn
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "target_cells": positives,
        "non_target_cells": negatives,
        "pd": float(tp / positives) if positives else None,
        "pfa": float(fp / negatives) if negatives else None,
        "precision": float(tp / (tp + fp)) if (tp + fp) else None,
        "recall": float(tp / positives) if positives else None,
    }


def noise_only_pfa(detections: np.ndarray, valid_cells: np.ndarray) -> dict:
    """Estimate Pfa from an explicitly designated no-target recording/map."""
    det = np.asarray(detections, dtype=bool)
    valid = np.asarray(valid_cells, dtype=bool)
    if det.shape != valid.shape or det.ndim != 2:
        raise ValueError("detections and valid_cells must be same-shape 2-D masks")
    count = int(np.count_nonzero(det & valid))
    trials = int(np.count_nonzero(valid))
    if trials == 0:
        raise ValueError("no valid CUT cells")
    return {
        "false_alarms": count,
        "valid_cells": trials,
        "pfa": float(count / trials),
        "source": "explicit-no-target-map",
    }


__all__ = ("detection_metrics", "noise_only_pfa")
