"""EchoEye S8 — CFAR detection and detection metrics."""
from echoeye.detection.cfar import CFARResult, ca_alpha, os_alpha, run_cfar
from echoeye.detection.metrics import detection_metrics, noise_only_pfa

__all__ = (
    "CFARResult", "ca_alpha", "os_alpha", "run_cfar",
    "detection_metrics", "noise_only_pfa",
)
