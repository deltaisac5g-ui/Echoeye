"""Shared pytest fixtures: make the src-layout importable from the repo root."""

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


def pytest_report_header(config):
    """Data-file status at a glance — the two regeneration-required inputs.

    Non-invasive: never changes pass/fail, just makes the classic
    «why are S5/S6 erroring?» visible before the traceback wall.
    """
    parent = _DATA / "iq.h5"
    level = _DATA / "iq_L2.h5"
    lines = ["EchoEye data files:"]
    lines.append(f"  iq.h5 (S4 parent)   : {'FOUND' if parent.is_file() else 'MISSING'}")
    lines.append(f"  iq_L2.h5 (S5 level) : {'FOUND' if level.is_file() else 'MISSING'}")
    if not parent.is_file():
        lines.append("  → S5/S6 module tests will ERROR until you generate it:")
        lines.append("    python src/echoeye/channel/synthesis.py const_v")
    if not level.is_file():
        lines.append("  → the S6 demo needs the levels too:")
        lines.append("    python src/echoeye/realism/pipeline.py")
    return lines


@pytest.fixture()
def scene_path() -> Path:
    """Path to the shipped default scene S-0001."""
    from echoeye.config import DEFAULT_SCENE_PATH

    return DEFAULT_SCENE_PATH
