"""S8 acceptance tests: CFAR calibration, detection metrics and S7 contract."""
from __future__ import annotations

import numpy as np
import pytest

from echoeye.detection.cfar import ca_alpha, os_alpha, run_cfar
from echoeye.detection.metrics import detection_metrics, noise_only_pfa
from echoeye.detection.pipeline import detections_frame


def test_alpha_calibration_is_finite_and_monotonic():
    assert ca_alpha(64, 1e-4) > ca_alpha(64, 1e-3)
    assert os_alpha(64, 1e-4) > os_alpha(64, 1e-3)
    assert ca_alpha(64, 1e-3) > 0
    assert os_alpha(64, 1e-3) > 0


@pytest.mark.parametrize("method", ["ca", "os"])
def test_cfar_returns_same_shape_and_excludes_edges(method):
    rng = np.random.default_rng(10)
    result = run_cfar(rng.exponential(size=(64, 80)), method=method,
                      pfa=1e-3, training=(4, 4), guard=(1, 1))
    assert result.detections.shape == (64, 80)
    assert result.threshold.shape == (64, 80)
    assert result.valid_cells.shape == (64, 80)
    assert not result.valid_cells[:5, :].any()
    assert not result.valid_cells[:, :5].any()
    assert not result.detections[~result.valid_cells].any()


def test_cfar_detects_a_strong_injected_target():
    rng = np.random.default_rng(11)
    power = rng.exponential(size=(80, 100))
    power[40, 50] += 100.0
    result = run_cfar(power, "ca", pfa=1e-4,
                      training=(5, 5), guard=(1, 1))
    assert result.detections[40, 50]


@pytest.mark.parametrize("method", ["ca", "os"])
def test_empirical_pfa_uses_at_least_1000_noise_trials(method):
    # 1,000 independent noise-only maps, one central CUT per experiment.
    rng = np.random.default_rng(2026)
    false_alarms = 0
    n_trials = 1000
    for _ in range(n_trials):
        power = rng.exponential(size=(5, 5))
        result = run_cfar(power, method, pfa=0.05,
                          training=(1, 1), guard=(0, 0))
        false_alarms += int(result.detections[2, 2])
    measured = false_alarms / n_trials
    assert abs(measured - 0.05) < 0.025


def test_detection_metrics_and_no_target_pfa():
    det = np.array([[1, 1, 0], [0, 0, 0]], dtype=bool)
    truth = np.array([[1, 0, 0], [1, 0, 0]], dtype=bool)
    m = detection_metrics(det, truth)
    assert m["true_positive"] == 1
    assert m["false_positive"] == 1
    assert m["false_negative"] == 1
    assert m["pd"] == 0.5
    assert m["pfa"] == pytest.approx(1 / 4)
    pfa = noise_only_pfa(det, np.ones_like(det))
    assert pfa["false_alarms"] == 2
    assert pfa["valid_cells"] == 6


def test_metrics_reject_shape_mismatch():
    with pytest.raises(ValueError):
        detection_metrics(np.zeros((2, 2)), np.zeros((3, 3)))


def test_s7_map_to_physical_detection_table():
    class FakeRD:
        map = np.ones((5, 7), dtype=complex)
        doppler_hz = np.linspace(-20, 20, 5)
        range_m = np.linspace(10, 70, 7)
        fc_hz = 3.75e9

    from types import SimpleNamespace
    mask = np.zeros((5, 7), dtype=bool)
    mask[2, 3] = True
    result = SimpleNamespace(detections=mask, threshold=np.ones((5, 7))*0.5,
                             method="ca")
    frame = detections_frame(FakeRD(), result, "test-capture")
    assert len(frame) == 1
    assert frame.iloc[0]["range_m"] == pytest.approx(40.0)
    assert frame.iloc[0]["doppler_hz"] == pytest.approx(0.0)
    assert frame.iloc[0]["capture_id"] == "test-capture"
