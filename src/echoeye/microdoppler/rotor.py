"""S9 Phase 2 — physical rotor micro-Doppler model.

Phase 1 used a documented toy (``synth_rotor``: carrier + sidebands). Phase 2
replaces it with blade scatterers that rotate on the real S4 echo:

    omega = 2*pi*RPM/60
    theta_i(t) = 2*pi*i/N + omega*t
    d_i(t) = r * [cos(beta)*(e1*cos(theta_i) + e2*sin(theta_i)) + sin(beta)*axis]
    tau_i = (|P + d_i - Tx| + |Rx - (P + d_i)| - |Tx - Rx|) / c
    alpha_i = sqrt(sigma_i)/(rt_i*rr_i) * exp(-j*2*pi*fc*tau_i)
    sigma_i = rcs_sqm / n_scatterers

The delay is computed from the exact bistatic path — never ``c*tau/2``
(monostatic shortcut is forbidden). Doppler is intrinsic in the time-varying
delay; no separate Doppler term is added.

Physical constraint (documented, not hidden): at the S2 slow-time rate
fs_slow = 1000 Hz the Doppler Nyquist is +/-500 Hz, while the default rotor
(r = 0.12 m, 6000 RPM, 3.75 GHz) reaches about +/-1.89 kHz. The tip signature
therefore aliases; the model reports the physical value and the E06
experiment reports what the 1 kHz grid actually observes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

# Exact SI speed of light (matches echoeye.channel.geometry.C_MPS; duplicated
# here only to keep this module importable without importing the channel
# package, which would create an import cycle through synthesis).
C_MPS = 299_792_458.0


def _validate_scalar(name: str, value: float, *, low: float, high: float | None = None) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < low:
        raise ValueError(f"{name} must be >= {low}")
    if high is not None and value > high:
        raise ValueError(f"{name} must be <= {high}")
    return value


@dataclass(frozen=True)
class RotorConfig:
    """Physical rotor parameters (one rotor per target).

    ``scatterer_fractions`` are fractions of the blade radius; the default
    ``(1.0,)`` is one tip scatterer per blade.
    """

    blades: int
    rpm: float
    radius_m: float
    pitch_deg: float = 0.0
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    yaw_deg: float = 0.0
    scatterer_fractions: tuple[float, ...] = (1.0,)
    enabled: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.blades, bool) or int(self.blades) != self.blades:
            raise ValueError("blades must be an integer")
        if not 1 <= int(self.blades) <= 8:
            raise ValueError("blades must be in [1, 8]")
        _validate_scalar("rpm", self.rpm, low=0.0)
        _validate_scalar("radius_m", self.radius_m, low=np.finfo(float).tiny)
        _validate_scalar("pitch_deg", self.pitch_deg, low=0.0, high=90.0)

        axis = np.asarray(self.axis, dtype=float)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) <= 0:
            raise ValueError("axis must be a finite non-zero 3-vector")
        fractions = tuple(float(f) for f in self.scatterer_fractions)
        if not fractions or any(not np.isfinite(f) or f <= 0 or f > 1 for f in fractions):
            raise ValueError("scatterer_fractions must be non-empty values in (0, 1]")

        object.__setattr__(self, "blades", int(self.blades))
        object.__setattr__(self, "axis", tuple(float(v) for v in axis))
        object.__setattr__(self, "scatterer_fractions", fractions)

    @property
    def n_scatterers(self) -> int:
        return self.blades * len(self.scatterer_fractions)


def config_from_scene(scene: Mapping, target_index: int = 0) -> RotorConfig:
    """Build a RotorConfig from a validated scene mapping (load_scene output)."""
    targets = scene.get("targets", [])
    if target_index < 0 or target_index >= len(targets):
        raise ValueError(f"target_index {target_index} outside targets")
    rotor = targets[target_index].get("rotor")
    if not rotor:
        raise ValueError(f"target {target_index} has no rotor block")
    return RotorConfig(
        blades=int(rotor["blades"]),
        rpm=float(rotor["rpm"]),
        radius_m=float(rotor.get("radius_m", 0.12)),
        pitch_deg=float(rotor.get("pitch_deg", 0.0)),
        enabled=bool(rotor.get("enabled", False)),
    )


def angular_speed_rad_s(rpm: float) -> float:
    """omega = 2*pi*RPM/60 (rad/s)."""
    return 2.0 * np.pi * _validate_scalar("rpm", rpm, low=0.0) / 60.0


def tip_velocity_mps(rpm: float, radius_m: float) -> float:
    """v_tip = omega*r (m/s)."""
    return angular_speed_rad_s(rpm) * _validate_scalar(
        "radius_m", radius_m, low=np.finfo(float).tiny
    )


def max_micro_doppler_hz(rpm: float, radius_m: float, fc_hz: float) -> float:
    """|f_muD,max| ~= 2*v_tip/lambda (Hz) — the physical, unaliased bound."""
    fc_hz = _validate_scalar("fc_hz", fc_hz, low=np.finfo(float).tiny)
    return 2.0 * tip_velocity_mps(rpm, radius_m) * fc_hz / C_MPS


def blade_pass_frequency_hz(blades: int, rpm: float) -> float:
    """f_BPF = N_blades * RPM / 60 (Hz)."""
    if isinstance(blades, bool) or int(blades) != blades or int(blades) <= 0:
        raise ValueError("blades must be a positive integer")
    return int(blades) * _validate_scalar("rpm", rpm, low=0.0) / 60.0


def rotor_plane_basis(
    axis: Sequence[float] = (0.0, 0.0, 1.0),
    yaw_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (axis, e1, e2): an orthonormal basis of the rotor plane."""
    a = np.asarray(axis, dtype=float)
    if a.shape != (3,) or not np.all(np.isfinite(a)) or np.linalg.norm(a) <= 0:
        raise ValueError("axis must be a finite non-zero 3-vector")
    a = a / np.linalg.norm(a)

    # Pick the world axis least aligned with the rotor axis, then orthogonalise.
    ref = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(a, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = ref - a * float(np.dot(ref, a))
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(a, e1)

    yaw = np.deg2rad(float(yaw_deg))
    c, s = np.cos(yaw), np.sin(yaw)
    e1_yaw = c * e1 + s * e2
    e2_yaw = -s * e1 + c * e2
    return a, e1_yaw, e2_yaw


def blade_positions(
    t_sec: np.ndarray | float,
    config: RotorConfig,
) -> np.ndarray:
    """Blade-tip positions relative to the target centre — (n_t, n_blades, 3)."""
    t = np.asarray(t_sec, dtype=float)
    if t.ndim == 0:
        t = t[None]
    if t.ndim != 1:
        raise ValueError("t_sec must be a scalar or a 1-D array")

    axis, e1, e2 = rotor_plane_basis(config.axis, config.yaw_deg)
    omega = angular_speed_rad_s(config.rpm)
    theta = 2.0 * np.pi * np.arange(config.blades)[None, :] / config.blades + omega * t[:, None]
    beta = np.deg2rad(config.pitch_deg)

    directions = (
        np.cos(beta) * (np.cos(theta)[..., None] * e1 + np.sin(theta)[..., None] * e2)
        + np.sin(beta) * axis
    )
    return config.radius_m * directions


def scatterer_positions(
    t_sec: np.ndarray | float,
    config: RotorConfig,
) -> np.ndarray:
    """All scatterer positions relative to the target centre — (n_t, n_s, 3)."""
    base = blade_positions(t_sec, config)  # (n_t, n_blades, 3)
    fractions = np.asarray(config.scatterer_fractions, dtype=float)
    scaled = base[:, :, None, :] * fractions[None, None, :, None]
    return scaled.reshape(base.shape[0], -1, 3)


@dataclass(frozen=True)
class RotorScatterers:
    """Per-row scatterer states for one target's rotor."""

    relative_positions_m: np.ndarray  # (n_t, n_s, 3)
    positions_m: np.ndarray  # (n_t, n_s, 3) — absolute ENU
    rt_m: np.ndarray  # (n_t, n_s)
    rr_m: np.ndarray  # (n_t, n_s)
    tau_s: np.ndarray  # (n_t, n_s)
    alpha_mag: np.ndarray  # (n_t, n_s)
    alpha_phase_rad: np.ndarray  # (n_t, n_s)
    blade_index: np.ndarray  # (n_s,)
    radius_fraction: np.ndarray  # (n_s,)

    @property
    def n_scatterers(self) -> int:
        return int(self.tau_s.shape[1])


def rotor_scatterers(
    target_xyz_m: np.ndarray | Sequence[float],
    t_sec: np.ndarray | Sequence[float] | float,
    tx_xyz_m: Sequence[float],
    rx_xyz_m: Sequence[float],
    config: RotorConfig,
    *,
    rcs_sqm: float,
    fc_hz: float,
) -> RotorScatterers:
    """Exact bistatic state of every blade scatterer for every row.

    ``target_xyz_m`` is (n_t, 3) or (3,); ``t_sec`` matches the row count.
    RCS is split equally over the scatterers (documented simplification).
    """
    positions = np.asarray(target_xyz_m, dtype=float)
    if positions.ndim == 1:
        positions = positions[None, :]
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("target_xyz_m must be (n_t, 3) or (3,)")
    n_t = positions.shape[0]

    t = np.asarray(t_sec, dtype=float)
    if t.ndim == 0:
        t = np.full(n_t, float(t))
    if t.shape != (n_t,):
        raise ValueError(f"t_sec has shape {t.shape}, expected ({n_t},)")

    tx = np.asarray(tx_xyz_m, dtype=float)
    rx = np.asarray(rx_xyz_m, dtype=float)
    if tx.shape != (3,) or rx.shape != (3,):
        raise ValueError("tx_xyz_m and rx_xyz_m must be 3-vectors")
    rcs_sqm = _validate_scalar("rcs_sqm", rcs_sqm, low=np.finfo(float).tiny)
    fc_hz = _validate_scalar("fc_hz", fc_hz, low=np.finfo(float).tiny)

    relative = scatterer_positions(t, config)  # (n_t, n_s, 3)
    absolute = positions[:, None, :] + relative
    rt = np.linalg.norm(absolute - tx[None, None, :], axis=2)
    rr = np.linalg.norm(rx[None, None, :] - absolute, axis=2)
    lt = float(np.linalg.norm(rx - tx))
    if (rt <= 0).any() or (rr <= 0).any():
        raise ValueError("scatterer coincides with Tx or Rx — geometry undefined")

    tau = (rt + rr - lt) / C_MPS
    sigma = rcs_sqm / float(config.n_scatterers)
    alpha_mag = np.sqrt(sigma) / (rt * rr)
    alpha_phase = np.mod(-2.0 * np.pi * fc_hz * tau + np.pi, 2.0 * np.pi) - np.pi

    blade_index = np.repeat(np.arange(config.blades), len(config.scatterer_fractions))
    radius_fraction = np.tile(np.asarray(config.scatterer_fractions, dtype=float), config.blades)
    return RotorScatterers(
        relative_positions_m=relative,
        positions_m=absolute,
        rt_m=rt,
        rr_m=rr,
        tau_s=tau,
        alpha_mag=alpha_mag,
        alpha_phase_rad=alpha_phase,
        blade_index=blade_index,
        radius_fraction=radius_fraction,
    )


def scatterer_row(
    target_xyz_m: Sequence[float],
    t_sec: float,
    tx_xyz_m: Sequence[float],
    rx_xyz_m: Sequence[float],
    config: RotorConfig,
    *,
    rcs_sqm: float,
    fc_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convenience wrapper: one row -> (tau_s, alpha_mag, alpha_phase_rad)."""
    states = rotor_scatterers(
        target_xyz_m=np.asarray(target_xyz_m, dtype=float)[None, :],
        t_sec=np.asarray([t_sec], dtype=float),
        tx_xyz_m=tx_xyz_m,
        rx_xyz_m=rx_xyz_m,
        config=config,
        rcs_sqm=rcs_sqm,
        fc_hz=fc_hz,
    )
    return states.tau_s[0], states.alpha_mag[0], states.alpha_phase_rad[0]
