"""S1 — Scene configuration loader and data-contract validation.

Loads ``configs/scene.yaml`` (data contract #1 of the master plan) and enforces
the contract before anything downstream runs:

- mandatory sections: scenario_id, seed, geometry (ENU), nr, channel, targets
- every physical value must be a real number, never a string — this closes the
  YAML trap where ``3.75e9`` (no sign) is parsed as text while ``3.75e+09``
  is parsed as a float
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, BeforeValidator, Field, ValidationError

# Default scene file shipped with the repo (override per experiment).
DEFAULT_SCENE_PATH = Path(__file__).resolve().parents[2] / "configs" / "scene.yaml"

# Top-level keys every scene must carry (master plan, data contract 2.4).
REQUIRED_TOP_LEVEL_KEYS = ("scenario_id", "seed", "geometry", "nr", "channel", "targets")


def _text_rejected(value: object) -> object:
    """Reject any string arriving for a numeric field.

    Pydantic's lax mode silently coerces ``"3.75e9"`` to a float, which would
    let the unsigned-notation YAML trap pass unnoticed. Numbers must be numbers.
    """
    if isinstance(value, str):
        raise ValueError(
            "value arrived as text, not a number — write scientific notation "
            "with an explicit sign (e.g. 3.75e+09, not 3.75e9)"
        )
    return value


Number = Annotated[float, BeforeValidator(_text_rejected)]


class SceneError(ValueError):
    """Raised when a scene file violates the data contract."""


class RotorSpec(BaseModel):
    """Rotor parameters consumed by S9 (micro-Doppler).

    Phase 2 adds the blade radius, pitch, and an explicit enable flag. The
    defaults keep legacy scenes (blades + rpm only) loading unchanged; the
    rotor is OFF unless a scene opts in, so production ``iq.h5`` stays
    bit-identical to Phase 1.
    """

    blades: int = Field(gt=0, le=8)
    rpm: Number = Field(ge=0)
    radius_m: Number = Field(default=0.12, gt=0)
    pitch_deg: Number = Field(default=0.0, ge=0.0, le=90.0)
    enabled: bool = False


class TargetSpec(BaseModel):
    """One simulated target (drone-class by default)."""

    target_id: str
    motion: str
    p0_m: tuple[Number, Number, Number]
    v0_mps: tuple[Number, Number, Number]
    rcs_sqm: Number = Field(gt=0)
    rotor: RotorSpec | None = None


class GeometrySpec(BaseModel):
    """Sensor geometry in one declared coordinate frame (ENU here)."""

    frame: str
    tx_xyz_m: tuple[Number, Number, Number]
    rx_xyz_m: tuple[Number, Number, Number]


class NrSpec(BaseModel):
    """5G NR numerology (n78 / SCS 30 kHz / 100 MHz baseline)."""

    fc_hz: Number = Field(gt=0)
    scs_khz: Number = Field(gt=0)
    bw_hz: Number = Field(gt=0)
    n_fft: int = Field(gt=0)


class ChannelSpec(BaseModel):
    """Impairment level for the run: L0 clean ... L2 hard."""

    snr_db: Number
    impairments_level: str


class Scene(BaseModel):
    """Validated scene — the single source of truth every stage starts from."""

    scenario_id: str
    seed: int = Field(ge=0)
    geometry: GeometrySpec
    nr: NrSpec
    channel: ChannelSpec
    targets: list[TargetSpec] = Field(min_length=1)


def load_scene(path: str | Path | None = None) -> dict:
    """Load, validate, and return the scene as a plain dict.

    ``load_scene()`` is the entry point every stage (S2..S11) must use —
    nothing is allowed to parse ``scene.yaml`` on its own.

    Raises:
        SceneError: if the file is missing, not a mapping, missing required
            keys, or any physical value arrives as a string (e.g. ``3.75e9``).
    """
    scene_path = Path(path) if path is not None else DEFAULT_SCENE_PATH

    if not scene_path.is_file():
        raise SceneError(f"scene file not found: {scene_path}")

    with scene_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise SceneError(f"scene file must contain a YAML mapping, got {type(raw).__name__}")

    missing = [key for key in REQUIRED_TOP_LEVEL_KEYS if key not in raw]
    if missing:
        raise SceneError(f"scene is missing required keys: {missing}")

    try:
        scene = Scene.model_validate(raw)
    except ValidationError as exc:
        # Surface the classic trap explicitly: a scientific value written
        # without a sign ("3.75e9") reaches us as a string.
        for err in exc.errors():
            if err.get("type") == "value_error" and "explicit sign" in str(err.get("msg", "")):
                raise SceneError(
                    f"{err['loc']}: value arrived as text, not a number — "
                    "write scientific notation with an explicit sign "
                    "(e.g. 3.75e+09, not 3.75e9)"
                ) from exc
        raise SceneError(f"scene violates the data contract: {exc}") from exc

    return scene.model_dump()
