"""S8 — 2-D CFAR detection on S7 range–Doppler power maps.

The detector consumes power (linear units), not dB images. Edge CUTs without
a complete training stencil are excluded rather than padded with artificial
noise. CA-CFAR assumes square-law detected complex-Gaussian noise (exponential
power); OS-CFAR uses the matching exponential order-statistic calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class CFARResult:
    detections: np.ndarray
    threshold: np.ndarray
    noise_estimate: np.ndarray
    valid_cells: np.ndarray
    method: str
    pfa_design: float


def _validate_power(power: np.ndarray) -> np.ndarray:
    p = np.asarray(power, dtype=np.float64)
    if p.ndim != 2 or min(p.shape) < 3:
        raise ValueError("power_map must be a 2-D array with each dimension >= 3")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("power_map must contain finite, non-negative linear power")
    return p


def _geometry(training: tuple[int, int], guard: tuple[int, int]):
    tr, tc = map(int, training)
    gr, gc = map(int, guard)
    if min(tr, tc) < 1 or min(gr, gc) < 0:
        raise ValueError("training cells must be >=1 and guard cells >=0")
    outer_r, outer_c = tr + gr, tc + gc
    mask = np.ones((2 * outer_r + 1, 2 * outer_c + 1), dtype=bool)
    mask[outer_r-gr:outer_r+gr+1, outer_c-gc:outer_c+gc+1] = False
    n_train = int(mask.sum())
    if n_train < 2:
        raise ValueError("CFAR stencil must contain at least two training cells")
    return mask, outer_r, outer_c, n_train


def ca_alpha(n_training: int, pfa: float) -> float:
    """CA-CFAR multiplier for exponential noise power."""
    if int(n_training) < 1 or not 0.0 < float(pfa) < 1.0:
        raise ValueError("n_training must be positive and pfa must be in (0,1)")
    n = int(n_training)
    return float(n * (float(pfa) ** (-1.0 / n) - 1.0))


def os_alpha(n_training: int, pfa: float, rank: int | None = None) -> float:
    """OS-CFAR multiplier for the ascending ``rank``-th training sample.

    The false-alarm probability is the Laplace transform of the kth
    exponential order statistic:
      Pfa = product(j=N-k+1..N) j/(j + alpha).
    A bisection solves this monotonically and avoids an empirical lookup.
    """
    n = int(n_training)
    pfa = float(pfa)
    k = int(rank if rank is not None else math.ceil(0.75 * n))
    if n < 2 or not 0.0 < pfa < 1.0 or not 1 <= k <= n:
        raise ValueError("invalid OS-CFAR n_training, pfa, or rank")
    js = np.arange(n - k + 1, n + 1, dtype=np.float64)

    def prob(a: float) -> float:
        return float(np.prod(js / (js + a)))

    lo, hi = 0.0, 1.0
    while prob(hi) > pfa:
        hi *= 2.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if prob(mid) > pfa:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) / 2.0)


def _ca_estimate(power: np.ndarray, guard_r: int, guard_c: int,
                 rr: int, rc: int, n_train: int) -> np.ndarray:
    # Integral image rectangle sums: outer stencil minus the guard/CUT box.
    padded = np.pad(power, ((rr, rr), (rc, rc)), mode="constant")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    h, w = power.shape
    yy = np.arange(h)
    xx = np.arange(w)

    def rect_sum(top: int, left: int, height: int, width: int) -> np.ndarray:
        y0 = yy[:, None] + top
        x0 = xx[None, :] + left
        y1, x1 = y0 + height, x0 + width
        return (integral[y1, x1] - integral[y0, x1]
                - integral[y1, x0] + integral[y0, x0])

    outer = rect_sum(0, 0, 2*rr + 1, 2*rc + 1)
    inner = rect_sum(rr-guard_r, rc-guard_c,
                     2*guard_r + 1, 2*guard_c + 1)
    return (outer - inner) / n_train


def _os_estimate(power: np.ndarray, mask: np.ndarray, rr: int, rc: int,
                 rank: int, chunk_rows: int = 24) -> np.ndarray:
    """Memory-bounded OS estimate; processes a small number of CUT rows."""
    from numpy.lib.stride_tricks import sliding_window_view

    padded = np.pad(power, ((rr, rr), (rc, rc)), mode="constant")
    h, w = power.shape
    out = np.zeros((h, w), dtype=np.float64)
    offsets = np.argwhere(mask)
    win_h, win_w = mask.shape
    for start in range(0, h, chunk_rows):
        stop = min(h, start + chunk_rows)
        # Windows for each CUT in this row chunk, then gather training cells.
        view = sliding_window_view(padded[start:stop + 2*rr], (win_h, win_w))
        vals = view[..., offsets[:, 0], offsets[:, 1]]
        out[start:stop] = np.partition(vals, rank - 1, axis=-1)[..., rank - 1]
    return out


def run_cfar(power_map: np.ndarray, method: str = "ca", pfa: float = 1e-4,
             training: tuple[int, int] = (8, 8),
             guard: tuple[int, int] = (2, 2),
             os_rank: int | None = None) -> CFARResult:
    """Run 2-D CA-CFAR or OS-CFAR on a linear-power RD map.

    ``training`` and ``guard`` are half-widths along (Doppler, range).
    """
    p = _validate_power(power_map)
    pfa = float(pfa)
    if not 0.0 < pfa < 1.0:
        raise ValueError("pfa must be in (0,1)")
    name = str(method).lower()
    if name not in {"ca", "os"}:
        raise ValueError("method must be 'ca' or 'os'")
    stencil, rr, rc, n_train = _geometry(training, guard)
    if p.shape[0] <= 2*rr or p.shape[1] <= 2*rc:
        raise ValueError("power_map is too small for the requested CFAR stencil")

    if name == "ca":
        estimate = _ca_estimate(p, guard[0], guard[1], rr, rc, n_train)
        alpha = ca_alpha(n_train, pfa)
    else:
        rank = int(os_rank if os_rank is not None else math.ceil(0.75*n_train))
        if not 1 <= rank <= n_train:
            raise ValueError("os_rank must be between 1 and number of training cells")
        estimate = _os_estimate(p, stencil, rr, rc, rank)
        alpha = os_alpha(n_train, pfa, rank)

    threshold = alpha * estimate
    valid = np.zeros(p.shape, dtype=bool)
    valid[rr:p.shape[0]-rr, rc:p.shape[1]-rc] = True
    detections = (p > threshold) & valid
    return CFARResult(detections, threshold, estimate, valid, name, pfa)


__all__ = ("CFARResult", "ca_alpha", "os_alpha", "run_cfar")
