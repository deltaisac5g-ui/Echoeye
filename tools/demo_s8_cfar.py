"""S8 reproducible CFAR Monte-Carlo demo (1,000 independent trials per point).

This demo validates statistical behavior on controlled synthetic noise and
single-cell targets. It does not claim measured performance on a real
no-target capture; that requires an explicitly supplied no-target recording.
"""
from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from echoeye.detection.cfar import run_cfar  # noqa: E402

OUT = ROOT / "results" / "s8"
TRIALS = 5000
PFA_DESIGN = 1e-2
TRAINING = (2, 2)
GUARD = (1, 1)
SNR_DB = [-10, -5, 0, 5, 10, 15, 20]


def one_trial(noise_map: np.ndarray, method: str, snr_db: float | None) -> bool:
    # A 7x7 map has one valid CUT at its center; 40 surrounding cells
    # form the training ring. Reusing each noise realization across SNR
    # points makes the measured Pd curve monotonic in injected signal power.
    p = np.array(noise_map, dtype=np.float64, copy=True)
    if snr_db is not None:
        p[3, 3] += 10.0 ** (snr_db / 10.0)
    result = run_cfar(p, method=method, pfa=PFA_DESIGN,
                      training=TRAINING, guard=GUARD)
    return bool(result.detections[3, 3])


def main() -> int:
    rng = np.random.default_rng(20261120)
    noise_trials = [rng.exponential(scale=1.0, size=(7, 7))
                    for _ in range(TRIALS)]
    report = {
        "stage": "S8-CFAR-Monte-Carlo",
        "seed": 20261120,
        "trials_per_point": TRIALS,
        "design_pfa": PFA_DESIGN,
        "training_half_width": list(TRAINING),
        "guard_half_width": list(GUARD),
        "snr_db": SNR_DB,
        "methods": {},
        "data_source": "synthetic exponential noise + injected single-cell target",
        "limitations": [
            "Synthetic Monte-Carlo validation, not a measured hardware capture.",
            "Real-record Pfa requires an explicitly identified no-target recording.",
            "Real-record Pd requires independent ground-truth target cells and association."
        ],
    }
    for method in ("ca", "os"):
        fa = sum(one_trial(noise, method, None) for noise in noise_trials)
        pd_curve = []
        for snr in SNR_DB:
            hits = sum(one_trial(noise, method, float(snr))
                       for noise in noise_trials)
            pd_curve.append({"snr_db": snr, "pd": hits / TRIALS,
                             "hits": int(hits), "trials": TRIALS})
        report["methods"][method] = {
            "noise_only": {"false_alarms": int(fa), "trials": TRIALS,
                           "empirical_pfa": fa / TRIALS},
            "pd_vs_snr": pd_curve,
        }
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        for method in ("ca", "os"):
            values = [item["pd"] for item in report["methods"][method]["pd_vs_snr"]]
            ax.plot(SNR_DB, values, marker="o", label=method.upper() + "-CFAR")
        ax.set_xlabel("Input SNR (dB)")
        ax.set_ylabel("Probability of Detection (Pd)")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title("S8 synthetic Monte-Carlo Pd vs SNR")
        fig.savefig(OUT / "s8_pd_vs_snr.png", dpi=140)
        plt.close(fig)
    except ImportError:
        pass
    (OUT / "s8_monte_carlo.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {OUT / 's8_monte_carlo.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
