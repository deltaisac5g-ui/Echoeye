"""S5 — Realism configuration loader and contract validation.

Loads ``configs/realism.yaml`` the same way S1 guards ``scene.yaml``:

- the ONLY sanctioned entry point is ``load_realism()`` (nothing downstream
  may parse the YAML on its own — same law as ``load_scene``);
- every physical value must be a real number, never a string (the
  unsigned-scientific-notation YAML trap);
- ``scenario_id`` must agree with the scene loaded in the same run — the
  scene remains the single source of truth (team rule 2026-11-14).

Level vocabulary (cumulative, documented in the plan S5 section):
    L0 clean S4 record · L1 thermal NF noise + ADC · L2 IQ/CFO/SFO ·
    L3 + clutter with suppression metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, BeforeValidator, Field, ValidationError

from echoeye.config import Number, SceneError  # the shared anti-text number type

DEFAULT_REALISM_PATH = Path(__file__).resolve().parents[3] / "configs" / "realism.yaml"

# The realism ladder shipped with the plan (S5 → S6 contract: four levels).
LEVELS = ("L0", "L1", "L2", "L3")


class RealismError(ValueError):
    """Raised when a realism file violates the S5 contract."""


class ThermalSpec(BaseModel):
    """Receiver thermal model — the Level-1 noise floor."""

    noise_figure_db: Number = Field(ge=0, le=30)
    bandwidth_hz: Number = Field(gt=0)
    reference_temperature_k: Number = Field(gt=0, le=1000)


class AdcSpec(BaseModel):
    """ADC quantizer — the source of the SQNR law 6.02·b + 1.76."""

    enabled: bool
    bits: int = Field(ge=4, le=24)
    backoff_db: Number = Field(ge=0, le=20)
    dither: bool


class IqImbalanceSpec(BaseModel):
    """r[n] = α·s[n] + β·s*[n] (plan equation). β=0 → image frequency absent."""

    alpha: Number = Field(gt=0, le=10.0)
    beta: Number = Field(ge=0.0, lt=1.0)


class CfoSpec(BaseModel):
    """Carrier frequency offset — a FIXED constant per experiment (plan p.28)."""

    delta_f_hz: Number = Field(gt=-1.0e+5, lt=1.0e+5)
    phase0_rad: Number = Field(ge=-3.141592653589793, le=3.141592653589793)


class SfoSpec(BaseModel):
    """Sampling frequency offset ε (dimensionless clock error, quoted in ppm)."""

    eps_ppm: Number = Field(ge=-1000.0, le=1000.0)


class ClutterSpec(BaseModel):
    """Urban ground clutter: point patches (static+moving) + diffuse floor."""

    n_static: int = Field(gt=0, le=2000)
    delay_min_us: Number = Field(gt=0)
    delay_max_us: Number = Field(gt=0)
    n_moving: int = Field(ge=0, le=1000)
    moving_doppler_hz: tuple[Number, Number]
    scr_db: Number = Field(ge=-20, le=80)
    amplitude_shape: str = Field(pattern="^(rayleigh|uniform)$")
    diffuse_fraction: Number = Field(ge=0.0, le=1.0)
    doppler_width_hz: Number = Field(gt=0, le=100.0)

    def model_post_init(self, __context) -> None:
        if self.delay_max_us <= self.delay_min_us:
            raise ValueError("clutter delay_max_us must exceed delay_min_us")
        lo, hi = self.moving_doppler_hz
        if hi <= lo:
            raise ValueError("moving_doppler_hz must be an increasing (lo, hi) pair")


class SuppressionSpec(BaseModel):
    """Slow-time Doppler notch (MTI-style clutter cancellation)."""

    notch_hz: Number = Field(gt=0, lt=500.0)


class MetricsSpec(BaseModel):
    subset_rows: int = Field(gt=16, le=100000)
    if_rows_cpi: int = Field(gt=16, le=100000)
    visibility_threshold_db: Number


class RealismConfig(BaseModel):
    """Validated S5 realism configuration."""

    stage: str = Field(pattern="^S5-realism$")
    scenario_id: str
    sensor_id: str
    channel_id: str
    sample_start_utc: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    levels: list[str]
    thermal: ThermalSpec
    adc: AdcSpec
    iq_imbalance: IqImbalanceSpec
    cfo: CfoSpec
    sfo: SfoSpec
    clutter: ClutterSpec
    suppression: SuppressionSpec
    metrics: MetricsSpec

    def model_post_init(self, __context) -> None:
        bad = [lvl for lvl in self.levels if lvl not in LEVELS or lvl == "L0"]
        if bad or not self.levels:
            raise ValueError(f"levels must be a non-empty subset of {LEVELS[1:]} (L0 is the parent file itself)")
        if list(self.levels) != sorted(set(self.levels), key=LEVELS.index):
            raise ValueError(f"levels must be ascending, got {self.levels}")

    @property
    def eps(self) -> float:
        """Sampling offset ε as a dimensionless ratio (ppm → 1e-6)."""
        return float(self.sfo.eps_ppm) * 1e-6

    @property
    def noise_factor(self) -> float:
        """Linear noise factor F = 10^(NF/10)."""
        return 10.0 ** (float(self.thermal.noise_figure_db) / 10.0)


def load_realism(path: str | Path | None = None, scenario_id: str | None = None) -> dict:
    """Load, validate, and return the realism config as a plain dict.

    ``scenario_id`` (when given, e.g. from ``load_scene()``) must match the
    file — mixing configs across scenarios is rejected on the spot.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_REALISM_PATH

    if not cfg_path.is_file():
        raise RealismError(f"realism config not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise RealismError(f"realism config must contain a YAML mapping, got {type(raw).__name__}")

    try:
        cfg = RealismConfig.model_validate(raw)
    except ValidationError as exc:
        for err in exc.errors():
            if err.get("type") == "value_error" and "explicit sign" in str(err.get("msg", "")):
                raise RealismError(
                    f"{err['loc']}: value arrived as text, not a number — "
                    "write scientific notation with an explicit sign "
                    "(e.g. 1.0e+08, not 1e8)"
                ) from exc
        raise RealismError(f"realism config violates the S5 contract: {exc}") from exc

    if scenario_id is not None and cfg.scenario_id != scenario_id:
        raise RealismError(
            f"realism.yaml scenario_id {cfg.scenario_id!r} does not match the "
            f"loaded scene {scenario_id!r} — mixing scenarios is forbidden"
        )

    return cfg.model_dump()
