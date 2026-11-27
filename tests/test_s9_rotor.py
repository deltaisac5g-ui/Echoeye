"""Phase 2 acceptance tests — physical rotor micro-Doppler model.

The model is judged against closed-form physics, not against the Phase 1 toy:
tip velocity, the plan's +/-1.9 kHz bound, RPM/radius scaling, exact bistatic
delays (never c*tau/2), and determinism.
"""

from __future__ import annotations

import numpy as np
import pytest

from echoeye.config import load_scene
from echoeye.microdoppler.rotor import (
    C_MPS,
    RotorConfig,
    angular_speed_rad_s,
    blade_pass_frequency_hz,
    blade_positions,
    config_from_scene,
    max_micro_doppler_hz,
    rotor_scatterers,
    scatterer_positions,
    tip_velocity_mps,
)

FC_HZ = 3.75e9
TX = np.array([0.0, 0.0, 30.0])
RX = np.array([500.0, 0.0, 10.0])
P0 = np.array([250.0, 100.0, 60.0])
RCS = 0.05


def _config(**kwargs) -> RotorConfig:
    base = dict(blades=2, rpm=6000.0, radius_m=0.12, pitch_deg=0.0, enabled=True)
    base.update(kwargs)
    return RotorConfig(**base)


def test_tip_velocity_matches_omega_r():
    omega = angular_speed_rad_s(6000.0)
    assert omega == pytest.approx(2.0 * np.pi * 100.0)
    assert tip_velocity_mps(6000.0, 0.12) == pytest.approx(omega * 0.12)


def test_max_micro_doppler_matches_plan_bound():
    # 2 * 75.4 m/s / 0.0799 m ~= 1.89 kHz (the plan's +/-1.9 kHz discriminator)
    assert max_micro_doppler_hz(6000.0, 0.12, FC_HZ) == pytest.approx(1887.0, abs=3.0)


def test_blade_pass_frequency_scales_with_rpm():
    assert blade_pass_frequency_hz(2, 6000.0) == pytest.approx(200.0)
    assert blade_pass_frequency_hz(2, 3000.0) == pytest.approx(100.0)
    assert blade_pass_frequency_hz(3, 6000.0) == pytest.approx(300.0)


def test_two_blade_tips_are_opposite_at_t0():
    pos = blade_positions(0.0, _config(blades=2))
    assert pos.shape == (1, 2, 3)
    assert np.allclose(pos[0, 0], -pos[0, 1])
    assert np.linalg.norm(pos[0, 0]) == pytest.approx(0.12)


def test_blade_rotates_by_omega_t():
    period = 60.0 / 6000.0
    p0 = blade_positions(0.0, _config(blades=1))[0, 0]
    p_quarter = blade_positions(period / 4.0, _config(blades=1))[0, 0]
    assert np.linalg.norm(p_quarter) == pytest.approx(0.12)
    assert float(np.dot(p0, p_quarter)) == pytest.approx(0.0, abs=1e-9)


def test_radius_scales_blade_positions():
    small = blade_positions(0.0, _config(radius_m=0.06))[0, 0]
    large = blade_positions(0.0, _config(radius_m=0.12))[0, 0]
    assert np.allclose(large, 2.0 * small)


def test_pitch_lifts_blades_out_of_plane():
    flat = blade_positions(0.0, _config(pitch_deg=0.0))[0, 0]
    vertical = blade_positions(0.0, _config(pitch_deg=90.0))[0, 0]
    assert flat[2] == pytest.approx(0.0, abs=1e-12)
    assert vertical[2] == pytest.approx(0.12, abs=1e-12)
    assert np.linalg.norm(vertical) == pytest.approx(0.12)


def test_scatterer_count_and_ordering():
    states = rotor_scatterers(
        P0, 0.0, TX, RX, _config(blades=2, scatterer_fractions=(0.5, 1.0)),
        rcs_sqm=RCS, fc_hz=FC_HZ,
    )
    assert states.n_scatterers == 4
    assert states.blade_index.tolist() == [0, 0, 1, 1]
    assert states.radius_fraction.tolist() == [0.5, 1.0, 0.5, 1.0]
    # Fraction 0.5 is exactly half the tip offset for the same blade/time.
    assert np.allclose(states.relative_positions_m[0, 1], 2.0 * states.relative_positions_m[0, 0])


def test_scatterer_delays_use_the_exact_bistatic_path():
    states = rotor_scatterers(P0, 0.0, TX, RX, _config(), rcs_sqm=RCS, fc_hz=FC_HZ)
    d = states.relative_positions_m[0, 0]
    q = P0 + d
    expected = (np.linalg.norm(q - TX) + np.linalg.norm(RX - q) - np.linalg.norm(RX - TX)) / C_MPS
    assert states.tau_s[0, 0] == pytest.approx(expected, rel=1e-12)

    center_dl = np.linalg.norm(P0 - TX) + np.linalg.norm(RX - P0) - np.linalg.norm(RX - TX)
    monostatic_shortcut = center_dl / (2.0 * C_MPS)
    assert not np.isclose(states.tau_s[0, 0], monostatic_shortcut, rtol=1e-6)


def test_zero_rpm_is_static_and_has_zero_modulation():
    cfg = _config(rpm=0.0)
    p_a = blade_positions(0.0, cfg)
    p_b = blade_positions(1.0, cfg)
    assert np.allclose(p_a, p_b)
    assert max_micro_doppler_hz(0.0, 0.12, FC_HZ) == 0.0
    assert blade_pass_frequency_hz(2, 0.0) == 0.0


def test_model_is_deterministic():
    cfg = _config()
    a = rotor_scatterers(P0, 0.0, TX, RX, cfg, rcs_sqm=RCS, fc_hz=FC_HZ)
    b = rotor_scatterers(P0, 0.0, TX, RX, cfg, rcs_sqm=RCS, fc_hz=FC_HZ)
    for field in ("tau_s", "alpha_mag", "alpha_phase_rad", "positions_m"):
        assert np.array_equal(getattr(a, field), getattr(b, field))


def test_amplitude_scales_with_sqrt_rcs():
    low = rotor_scatterers(P0, 0.0, TX, RX, _config(), rcs_sqm=0.05, fc_hz=FC_HZ)
    high = rotor_scatterers(P0, 0.0, TX, RX, _config(), rcs_sqm=0.20, fc_hz=FC_HZ)
    assert np.allclose(high.alpha_mag, 2.0 * low.alpha_mag)


def test_scatterers_move_when_the_target_moves():
    t = np.array([0.0, 1.0])
    targets = np.vstack([P0, P0 + np.array([0.0, -20.0, 0.0])])
    states = rotor_scatterers(targets, t, TX, RX, _config(), rcs_sqm=RCS, fc_hz=FC_HZ)
    assert states.tau_s.shape == (2, 2)
    assert not np.allclose(states.tau_s[0], states.tau_s[1])


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(radius_m=0.0),
        dict(radius_m=-0.1),
        dict(blades=9),
        dict(blades=0),
        dict(pitch_deg=91.0),
        dict(pitch_deg=-1.0),
        dict(axis=(0.0, 0.0, 0.0)),
        dict(scatterer_fractions=(0.0,)),
        dict(scatterer_fractions=(1.5,)),
    ],
)
def test_invalid_configs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        _config(**kwargs)


def test_config_from_scene_reads_the_contract(scene_path):
    cfg = config_from_scene(load_scene(scene_path))
    assert cfg.blades == 2
    assert cfg.rpm == pytest.approx(6000.0)
    assert cfg.radius_m == pytest.approx(0.12)
    assert cfg.pitch_deg == pytest.approx(0.0)
    assert cfg.enabled is False
