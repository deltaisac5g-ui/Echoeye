"""Phase 2 integration tests — rotor echo inside the S4 synthesis path.

The default path must stay bit-identical (rotor OFF); the rotor path must
write a separate record with provenance, and S5 must be able to consume it.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from echoeye.channel.synthesis import (
    echo_grid,
    synth_echo_multi_row,
    synth_echo_row,
    write_iq_h5,
)
from echoeye.config import load_scene
from echoeye.realism.pipeline import run_s5_pipeline

BEACON = np.ones(64, dtype=complex)
SCS_KHZ = 30.0


def _scene_with_rotor() -> dict:
    scene = load_scene()
    scene["targets"][0]["rotor"]["enabled"] = True
    return scene


def test_multi_row_equals_single_row_for_one_component():
    grid = echo_grid(BEACON, 1.5e-6, 0.03, 0.2, SCS_KHZ)
    expected = np.fft.ifft(np.fft.ifftshift(grid)) * np.sqrt(BEACON.size)
    single = synth_echo_row(BEACON, 1.5e-6, 0.03, 0.2, SCS_KHZ)
    multi = synth_echo_multi_row(BEACON, [(1.5e-6, 0.03, 0.2)], SCS_KHZ)
    assert np.array_equal(single, expected)
    assert np.allclose(multi, single, rtol=0, atol=1e-12)


def test_multi_row_is_linear_in_components():
    c1 = (1.5e-6, 0.03, 0.2)
    c2 = (1.5001e-6, 0.01, -0.4)
    summed = synth_echo_multi_row(BEACON, [c1, c2], SCS_KHZ)
    separate = synth_echo_row(BEACON, *c1, SCS_KHZ) + synth_echo_row(BEACON, *c2, SCS_KHZ)
    assert np.allclose(summed, separate, rtol=0, atol=1e-12)


def test_rotor_flag_requires_enabled_scene(tmp_path):
    with pytest.raises(ValueError, match="enabled"):
        write_iq_h5(mode="const_v", n_rows=10, rotor=True, output_dir=tmp_path)


def test_rotor_record_has_provenance_and_changes_the_echo(tmp_path):
    n_rows = 30
    off = write_iq_h5(mode="const_v", n_rows=n_rows, output_dir=tmp_path / "off")
    on = write_iq_h5(
        mode="const_v",
        n_rows=n_rows,
        rotor=True,
        output_dir=tmp_path / "on",
        scene=_scene_with_rotor(),
    )

    assert on["path"].name == "iq_rotor.h5"
    assert on["rotor"] is True
    assert on["n_rotor_scatterers"] == 2

    with h5py.File(off["path"]) as a, h5py.File(on["path"]) as b:
        echo_off = a["echo"][:]
        echo_on = b["echo"][:]
        assert echo_on.shape == echo_off.shape
        assert not np.array_equal(echo_on, echo_off)
        assert bool(b.attrs["rotor_enabled"]) is True
        assert int(b.attrs["rotor_blades"]) == 2
        assert float(b.attrs["rotor_radius_m"]) == pytest.approx(0.12)
        assert int(b.attrs["n_rotor_scatterers"]) == 2
        assert "rotor-enabled" in str(b.attrs["health_flags"])
        assert "rotor" in str(b.attrs["echo_model"])
        assert bool(a.attrs["rotor_enabled"]) is False


def test_rotor_is_deterministic(tmp_path):
    kwargs = dict(mode="const_v", n_rows=20, rotor=True, scene=_scene_with_rotor())
    a = write_iq_h5(output_dir=tmp_path / "a", **kwargs)
    b = write_iq_h5(output_dir=tmp_path / "b", **kwargs)
    with h5py.File(a["path"]) as fa, h5py.File(b["path"]) as fb:
        assert np.array_equal(fa["echo"][:], fb["echo"][:])
        for key in ("rotor_enabled", "rotor_blades", "rotor_rpm", "rotor_radius_m",
                    "rotor_pitch_deg", "n_rotor_scatterers"):
            assert fa.attrs[key] == fb.attrs[key]


def test_rotor_rejects_misaligned_trajectory(tmp_path):
    scene = _scene_with_rotor()
    import pandas as pd

    traj = pd.read_parquet("data/processed/trajectory_const_v.parquet").head(10).copy()
    traj["t_sec"] = traj["t_sec"] + 1.0
    with pytest.raises(ValueError, match="time-aligned"):
        write_iq_h5(
            mode="const_v", n_rows=10, rotor=True, output_dir=tmp_path,
            scene=scene, trajectory_df=traj,
        )


def test_rotor_rejects_multi_target_scenario(tmp_path):
    with pytest.raises(NotImplementedError, match="single-target"):
        write_iq_h5(
            mode="crossing", rotor=True, output_dir=tmp_path,
            scene=_scene_with_rotor(),
        )


def test_s5_preserves_rotor_provenance(tmp_path):
    rotor = write_iq_h5(
        mode="const_v", n_rows=12, rotor=True,
        output_dir=tmp_path / "rotor", scene=_scene_with_rotor(),
    )
    run_s5_pipeline(
        mode="const_v", levels=("L1",), n_rows=12,
        output_dir=tmp_path / "levels", iq_path=rotor["path"],
    )
    l1_path = tmp_path / "levels" / "iq_L1.h5"
    with h5py.File(rotor["path"]) as parent, h5py.File(l1_path) as child:
        assert bool(child.attrs["rotor_enabled"]) is True
        assert float(child.attrs["rotor_radius_m"]) == pytest.approx(0.12)
        assert int(child.attrs["n_rotor_scatterers"]) == 2
        assert child.attrs["sha256_scene"] == parent.attrs["sha256_scene"]
        assert "rotor-enabled" in str(child.attrs["health_flags"])
