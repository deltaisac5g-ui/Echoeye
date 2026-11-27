"""S1 acceptance tests — scene config loading and data-contract validation.

Phase 0 exit criterion: a fresh environment runs `pytest tests/ -v` green.
"""

from pathlib import Path

import pytest
import yaml

from echoeye.config import SceneError, load_scene


class TestSceneLoads:
    """The shipped scene S-0001 loads and honours the contract."""

    def test_load_returns_dict_with_scenario_id(self, scene_path):
        scene = load_scene(scene_path)
        assert isinstance(scene, dict)
        assert scene["scenario_id"] == "S-0001"

    def test_seed_is_fixed_for_reproducibility(self, scene_path):
        scene = load_scene(scene_path)
        assert scene["seed"] == 42

    def test_all_required_sections_present(self, scene_path):
        scene = load_scene(scene_path)
        for key in ("scenario_id", "seed", "geometry", "nr", "channel", "targets"):
            assert key in scene

    def test_geometry_frame_declared_and_enu(self, scene_path):
        scene = load_scene(scene_path)
        assert scene["geometry"]["frame"] == "ENU"
        assert len(scene["geometry"]["tx_xyz_m"]) == 3
        assert len(scene["geometry"]["rx_xyz_m"]) == 3

    def test_at_least_one_target(self, scene_path):
        scene = load_scene(scene_path)
        assert len(scene["targets"]) >= 1
        target = scene["targets"][0]
        assert target["motion"] == "const_v"
        assert len(target["p0_m"]) == 3 and len(target["v0_mps"]) == 3


class TestScientificNotationTrap:
    """The YAML trap: unsigned scientific notation is read as text.

    A float that arrives as a string must be rejected with a clear error,
    never silently passed downstream.
    """

    def test_fc_hz_is_a_real_number_not_string(self, scene_path):
        scene = load_scene(scene_path)
        assert isinstance(scene["nr"]["fc_hz"], float)
        assert scene["nr"]["fc_hz"] == pytest.approx(3.75e9)

    def test_unsigned_scientific_notation_rejected(self, tmp_path: Path):
        bad = tmp_path / "bad_scene.yaml"
        bad.write_text(
            "scenario_id: S-0001\n"
            "seed: 42\n"
            "geometry:\n  frame: ENU\n"
            "  tx_xyz_m: [0, 0, 30]\n"
            "  rx_xyz_m: [500, 0, 10]\n"
            "nr:\n"
            "  fc_hz: 3.75e9\n"  # ← بدون إشارة: YAML يقرأها نصًا
            "  scs_khz: 30\n"
            "  bw_hz: 1.0e+08\n"
            "  n_fft: 1024\n"
            "channel:\n  snr_db: 15.0\n  impairments_level: L0\n"
            "targets:\n"
            "  - target_id: T-01\n    motion: const_v\n"
            "    p0_m: [250, 100, 60]\n    v0_mps: [0, -20, 0]\n    rcs_sqm: 0.05\n",
            encoding="utf-8",
        )
        #sanity: YAML itself hands us the trap as a string
        assert isinstance(yaml.safe_load(bad.read_text(encoding="utf-8"))["nr"]["fc_hz"], str)
        with pytest.raises(SceneError, match="sign"):
            load_scene(bad)


class TestContractRejection:
    """Scenes that violate the contract are rejected, not repaired."""

    def test_missing_required_key_rejected(self, tmp_path: Path):
        bad = tmp_path / "incomplete.yaml"
        bad.write_text("scenario_id: S-0002\nseed: 7\n", encoding="utf-8")
        with pytest.raises(SceneError, match="missing required keys"):
            load_scene(bad)

    def test_missing_file_rejected(self, tmp_path: Path):
        with pytest.raises(SceneError, match="not found"):
            load_scene(tmp_path / "nope.yaml")

    def test_negative_rcs_rejected(self, tmp_path: Path):
        bad = tmp_path / "bad_rcs.yaml"
        bad.write_text(
            "scenario_id: S-0001\nseed: 42\n"
            "geometry:\n  frame: ENU\n"
            "  tx_xyz_m: [0, 0, 30]\n  rx_xyz_m: [500, 0, 10]\n"
            "nr:\n  fc_hz: 3.75e+09\n  scs_khz: 30\n  bw_hz: 1.0e+08\n  n_fft: 1024\n"
            "channel:\n  snr_db: 15.0\n  impairments_level: L0\n"
            "targets:\n"
            "  - target_id: T-01\n    motion: const_v\n"
            "    p0_m: [250, 100, 60]\n    v0_mps: [0, -20, 0]\n    rcs_sqm: -0.05\n",
            encoding="utf-8",
        )
        with pytest.raises(SceneError, match="data contract"):
            load_scene(bad)
