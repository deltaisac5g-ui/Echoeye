"""S4 acceptance tests — link budget (M3) & echo ground-truth (M4).

Oracles are independent hand values: FSPL at d=100 m / λ(3.75 GHz),
the plan's α = √σ/(Rt·Rr), and a measured SNR that must land on the
scene contract value. The echo_gt answer-key frames are rebuilt from the
S2 generator and every physical column is re-derived equation-by-equation.
"""

import numpy as np
import pandas as pd
import pytest

from echoeye.channel import (
    C_MPS,
    ECHO_GT_COLUMNS,
    build_echo_gt,
    compute_geometry,
    compute_link,
    fspl_db,
    make_noise,
    write_echo_gt_files,
)
from echoeye.config import load_scene
from echoeye.motion.trajectory import SCENARIOS, generate_all


@pytest.fixture(scope="module")
def scene():
    return load_scene()


@pytest.fixture(scope="module")
def traj_frames(tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    return {mode: pd.read_parquet(p) for mode, p in generate_all(out).items()}


@pytest.fixture(scope="module")
def echo_frames(scene, traj_frames):
    return {mode: build_echo_gt(df, scene) for mode, df in traj_frames.items()}


# ---------------------------------------------------------------------------
# M3 — FSPL
# ---------------------------------------------------------------------------

def test_fspl_hand_value_100m(scene):
    """d=100 m, λ=c/3.75 GHz → 20·log10(4π·100/0.07994) ≈ 83.93 dB."""
    lam = C_MPS / scene["nr"]["fc_hz"]
    assert fspl_db(100.0, lam) == pytest.approx(83.930, abs=0.01)


def test_fspl_distance_decade_is_20db(scene):
    """×10 the distance → exactly +20 dB (and the km-vs-m trap this catches)."""
    lam = C_MPS / scene["nr"]["fc_hz"]
    assert fspl_db(1000.0, lam) - fspl_db(100.0, lam) == pytest.approx(20.0, abs=1e-9)


def test_fspl_rejects_nonpositive_distance(scene):
    lam = C_MPS / scene["nr"]["fc_hz"]
    with pytest.raises(ValueError, match="positive"):
        fspl_db(np.array([100.0, -1.0]), lam)


# ---------------------------------------------------------------------------
# M3 — echo strength α
# ---------------------------------------------------------------------------

def test_link_alpha_oracle_hover(scene, traj_frames):
    """Hover first row: α_mag = √σ/(Rt·Rr) with the paper-exercise ranges."""
    geom = compute_geometry(
        traj_frames["hover"],
        scene["geometry"]["tx_xyz_m"],
        scene["geometry"]["rx_xyz_m"],
    )
    link = compute_link(geom, scene["targets"][0]["rcs_sqm"], scene["nr"]["fc_hz"])

    rt, rr = geom["rt_m"].iloc[0], geom["rr_m"].iloc[0]
    expected_mag = np.sqrt(0.05) / (rt * rr)
    assert link["alpha_mag"].iloc[0] == pytest.approx(expected_mag, rel=1e-9)
    # stationary target → strength constant across the file
    assert link["alpha_mag"].nunique() == 1


def test_link_phase_reconstructs_complex_alpha(scene, traj_frames):
    """mag·e^{j·phase} must reconstruct α = √σ/(Rt·Rr)·e^{−j2πfcτ}."""
    geom = compute_geometry(
        traj_frames["hover"],
        scene["geometry"]["tx_xyz_m"],
        scene["geometry"]["rx_xyz_m"],
    )
    link = compute_link(geom, scene["targets"][0]["rcs_sqm"], scene["nr"]["fc_hz"])

    tau = geom["tau_s"].iloc[0]
    expected_complex = np.sqrt(0.05) / (geom["rt_m"].iloc[0] * geom["rr_m"].iloc[0]) * np.exp(
        -2j * np.pi * scene["nr"]["fc_hz"] * tau
    )
    got = link["alpha_mag"].iloc[0] * np.exp(1j * link["alpha_phase_rad"].iloc[0])
    assert abs(got - expected_complex) < 1e-4 * abs(expected_complex) + 1e-4


def test_link_rejects_bad_inputs(scene, traj_frames):
    geom = compute_geometry(
        traj_frames["hover"],
        scene["geometry"]["tx_xyz_m"],
        scene["geometry"]["rx_xyz_m"],
    )
    with pytest.raises(ValueError, match="positive"):
        compute_link(geom, rcs_sqm=-0.05, fc_hz=scene["nr"]["fc_hz"])
    with pytest.raises(ValueError, match="contract columns"):
        compute_link(geom.drop(columns=["tau_s"]), 0.05, scene["nr"]["fc_hz"])


# ---------------------------------------------------------------------------
# M3 — noise calibration to the scene SNR
# ---------------------------------------------------------------------------

def test_noise_meets_scene_snr(scene):
    """Measured 10·log10(P_echo/P_noise) must land on scene snr_db."""
    snr_db = scene["channel"]["snr_db"]
    echo_power = 1e-6
    noise = make_noise(200_000, echo_power, snr_db, seed=scene["seed"])
    measured = 10.0 * np.log10(echo_power / np.mean(np.abs(noise) ** 2))
    assert measured == pytest.approx(snr_db, abs=0.1)


def test_noise_seed_reproducibility(scene):
    """Same seed → identical noise, bit for bit (the reproducibility law)."""
    a = make_noise(1000, 1.0, scene["channel"]["snr_db"], seed=42)
    b = make_noise(1000, 1.0, scene["channel"]["snr_db"], seed=42)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# M4 — echo_gt answer key
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", SCENARIOS)
def test_echo_gt_columns_exact(echo_frames, mode):
    assert list(echo_frames[mode].columns) == list(ECHO_GT_COLUMNS)
    num = echo_frames[mode].select_dtypes(include=[np.number])
    assert not num.isna().any().any()
    assert not np.isinf(num.to_numpy()).any()


@pytest.mark.parametrize("mode", SCENARIOS)
def test_echo_gt_physics_consistency(echo_frames, mode):
    """Every answer-key row re-derives from the plan equations."""
    df = echo_frames[mode]
    assert np.allclose(df["dl_m"], df["rt_m"] + df["rr_m"] - df["lt_m"], atol=0.003)
    assert np.allclose(df["tau_s"], df["dl_m"] / C_MPS, atol=1e-11)
    assert (df["alpha_mag"] > 0).all()


def test_echo_gt_hover_zero_doppler_constant_geometry(echo_frames):
    df = echo_frames["hover"]
    assert (df["fd_hz"] == 0.0).all()
    for col in ("dl_m", "tau_s", "alpha_mag"):
        assert df[col].nunique() == 1


def test_echo_gt_rows_align_with_trajectory(scene, traj_frames, echo_frames):
    for mode in SCENARIOS:
        assert np.array_equal(
            echo_frames[mode]["t_sec"].to_numpy(), traj_frames[mode]["t_sec"].to_numpy()
        )
        assert (
            echo_frames[mode]["target_id"].to_numpy()
            == traj_frames[mode]["target_id"].to_numpy()
        ).all()


def test_echo_gt_writer_files(scene, traj_frames, tmp_path):
    """Writer produces the six contract files, readable back unchanged."""
    for mode, df in traj_frames.items():
        df.to_parquet(tmp_path / f"trajectory_{mode}.parquet", index=False)
    out = write_echo_gt_files(
        output_dir=tmp_path / "out", traj_dir=tmp_path, scene=scene
    )
    assert sorted(p.name for p in out.values()) == sorted(
        f"echo_gt_{m}.parquet" for m in SCENARIOS
    )
    for mode, path in out.items():
        df = pd.read_parquet(path)
        assert list(df.columns) == list(ECHO_GT_COLUMNS)
        assert len(df) == len(traj_frames[mode])


def test_echo_gt_is_deterministic(scene, traj_frames):
    """Two builds from identical inputs → identical answer key (no RNG)."""
    a = build_echo_gt(traj_frames["const_v"], scene)
    b = build_echo_gt(traj_frames["const_v"], scene)
    pd.testing.assert_frame_equal(a, b)
