"""S2 acceptance tests — trajectory generation (SIM-01).

The oracle here is deliberately independent: positions are recomputed from
the documented kinematic equations inside this test module (not by calling
the generator's internals) and compared against the stored Parquet values.
Tolerance is 2 mm — the stored positions are rounded to 3 decimal places.

Locked decisions (team lead, 2026-11-14): Tx from scene.yaml S-0001 ([0,0,30] m),
one file per scenario (6 files), contract target IDs (UAV001 / UAV001+UAV002).
"""

import numpy as np
import pandas as pd
import pytest

from echoeye.config import load_scene
from echoeye.motion.trajectory import (
    COLUMNS,
    DT,
    DURATION,
    NEAR_CROSSING_SEPARATION_M,
    NUM_STEPS,
    SCENARIOS,
    generate_all,
    time_grid,
)

SINGLE_TARGET_SCENARIOS = ("hover", "const_v", "circle", "approach_recede")
TWO_TARGET_SCENARIOS = ("crossing", "near_crossing")

TOL_M = 2e-3  # stored positions are rounded to 3 dp → max rounding error 0.5 mm


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("processed")
    return generate_all(out_dir)


@pytest.fixture(scope="module")
def frames(generated):
    return {mode: pd.read_parquet(path) for mode, path in generated.items()}


@pytest.fixture(scope="module")
def scene():
    return load_scene()


# ---------------------------------------------------------------------------
# Time grid
# ---------------------------------------------------------------------------

def test_time_grid_uniform_1ms():
    """t = arange(n) * dt → dt is exactly 1 ms everywhere (no linspace slippage)."""
    t = time_grid()
    assert len(t) == NUM_STEPS == 10_000
    assert t[0] == 0.0
    assert t[-1] == pytest.approx(DURATION - DT)
    dts = np.round(np.diff(t), 6)
    assert np.all(dts == DT)


def test_timestamps_unique_per_target(frames):
    """No duplicated timestamps inside any single target."""
    for mode, df in frames.items():
        for tid, g in df.groupby("target_id"):
            t = g["t_sec"].to_numpy()
            assert len(np.unique(t)) == len(t), f"{mode}/{tid}: duplicated timestamps"


# ---------------------------------------------------------------------------
# Schema & data quality
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", SCENARIOS)
def test_schema_columns_exact(frames, mode):
    """Columns match data contract 2.4 exactly, in order."""
    df = frames[mode]
    assert list(df.columns) == list(COLUMNS)
    num = df.select_dtypes(include=[np.number])
    assert not num.isna().any().any(), f"{mode}: NaN found"
    assert not np.isinf(num.to_numpy()).any(), f"{mode}: Inf found"


@pytest.mark.parametrize("mode", SINGLE_TARGET_SCENARIOS)
def test_single_target_files_use_contract_id(frames, mode):
    assert set(frames[mode]["target_id"].unique()) == {"UAV001"}


@pytest.mark.parametrize("mode", TWO_TARGET_SCENARIOS)
def test_crossing_files_use_contract_ids(frames, mode):
    assert set(frames[mode]["target_id"].unique()) == {"UAV001", "UAV002"}


# ---------------------------------------------------------------------------
# Physics invariants
# ---------------------------------------------------------------------------

def test_hover_zero_motion(frames):
    """Acceptance: zero motion → velocity exactly 0 everywhere."""
    df = frames["hover"]
    for col in ("vx_mps", "vy_mps", "vz_mps"):
        assert (df[col] == 0.0).all()
    for col in ("x_m", "y_m", "z_m"):
        assert df[col].nunique() == 1


def test_const_v_derived_velocity_matches_stored(frames, scene):
    """d(y)/d(t) from the stored file must equal the scene.yaml v0 of T-01."""
    v0_y = scene["targets"][0]["v0_mps"][1]
    df = frames["const_v"]
    v_der = np.diff(df["y_m"].to_numpy()) / np.diff(df["t_sec"].to_numpy())
    err = np.abs(v_der - df["vy_mps"].to_numpy()[1:])
    assert err.max() < 0.05, f"derived velocity mismatch: {err.max():.3f} m/s"
    # const_v IS the official scene scenario — its velocity must come from the contract
    assert df["vy_mps"].iloc[0] == pytest.approx(v0_y), (
        f"const_v velocity {df['vy_mps'].iloc[0]} != scene.yaml v0_y {v0_y} "
        "(const_v must be built from the scene target, not hard-coded)"
    )


def test_const_v_matches_scene_target_exactly(frames, scene):
    """The official scenario file must reproduce T-01's p0_m/v0_mps exactly."""
    t01 = scene["targets"][0]
    df = frames["const_v"]
    first = df.iloc[0]
    last = df.iloc[-1]
    t_end = float(last["t_sec"])
    for i, col in enumerate(("x_m", "y_m", "z_m")):
        assert first[col] == pytest.approx(t01["p0_m"][i]), f"{col}: start != p0_m"
        assert last[col] == pytest.approx(t01["p0_m"][i] + t01["v0_mps"][i] * t_end), (
            f"{col}: end != p0_m + v0_mps·t — trajectory does not follow the scene contract"
        )
    for i, col in enumerate(("vx_mps", "vy_mps", "vz_mps")):
        assert df[col].nunique() == 1 and df[col].iloc[0] == pytest.approx(t01["v0_mps"][i])


def test_circle_sweep_is_286_5_deg(frames):
    """ω = 0.5 rad/s × 10 s ≈ 286.5° — documented, not a full revolution."""
    df = frames["circle"]
    ang = np.arctan2(df["y_m"].to_numpy() - 100.0, df["x_m"].to_numpy())
    sweep = float(np.degrees(np.unwrap(ang)[-1] - np.unwrap(ang)[0]))
    assert abs(sweep - 286.5) < 1.0


def test_crossing_exact_collision_is_intended(frames):
    """The two drones occupy the same point at CPA — intentional edge case for S10."""
    df = frames["crossing"]
    g1 = df[df.target_id == "UAV001"][["x_m", "y_m", "z_m"]].to_numpy()
    g2 = df[df.target_id == "UAV002"][["x_m", "y_m", "z_m"]].to_numpy()
    min_sep = float(np.min(np.linalg.norm(g1 - g2, axis=1)))
    assert min_sep < 0.01


def test_near_crossing_min_separation_is_5m(frames):
    """Near-miss variant: minimum inter-target distance = 5 m, no collision."""
    df = frames["near_crossing"]
    g1 = df[df.target_id == "UAV001"][["x_m", "y_m", "z_m"]].to_numpy()
    g2 = df[df.target_id == "UAV002"][["x_m", "y_m", "z_m"]].to_numpy()
    min_sep = float(np.min(np.linalg.norm(g1 - g2, axis=1)))
    assert NEAR_CROSSING_SEPARATION_M - 0.01 <= min_sep <= NEAR_CROSSING_SEPARATION_M + 0.01


def test_rt_m_is_distance_to_scene_tx(frames, scene):
    """rt_m = ‖p − p_Tx‖ with Tx taken from scene.yaml (locked: [0,0,30] m)."""
    tx = scene["geometry"]["tx_xyz_m"]
    df = frames["hover"]
    expected = np.sqrt(
        (df["x_m"] - tx[0]) ** 2 + (df["y_m"] - tx[1]) ** 2 + (df["z_m"] - tx[2]) ** 2
    )
    assert np.allclose(df["rt_m"].to_numpy(), np.round(expected, 3), atol=1e-9)


# ---------------------------------------------------------------------------
# Oracle — independent manual recomputation (S2 acceptance criterion #1)
# ---------------------------------------------------------------------------

def _expected_positions(mode: str, df: pd.DataFrame, scene: dict | None = None):
    """Independent recomputation from the documented kinematics (test-side only).

    ``const_v`` (the official scenario) is recomputed from the scene contract
    values — never from hard-coded numbers.
    """
    t = df["t_sec"].to_numpy()
    one = lambda v: np.full_like(t, v, dtype=float)
    if mode == "hover":
        return one(40.0), one(40.0), one(30.0)
    if mode == "const_v":
        assert scene is not None, "const_v oracle requires the scene contract"
        t01 = scene["targets"][0]
        px0, py0, pz0 = t01["p0_m"]
        vx0, vy0, vz0 = t01["v0_mps"]
        return px0 + vx0 * t, py0 + vy0 * t, pz0 + vz0 * t
    if mode == "circle":
        return 40.0 * np.cos(0.5 * t), 100.0 + 40.0 * np.sin(0.5 * t), one(40.0)
    if mode == "approach_recede":
        return one(30.0), 80.0 - 16.0 * t, one(50.0)
    # crossing / near_crossing: per-target recomputation, concatenated in file order
    z2 = 50.0 if mode == "near_crossing" else 45.0
    d1 = df[df.target_id == "UAV001"]
    d2 = df[df.target_id == "UAV002"]
    t1, t2 = d1["t_sec"].to_numpy(), d2["t_sec"].to_numpy()
    x_e = np.concatenate([-60.0 + 12.0 * t1, np.zeros(len(t2))])
    y_e = np.concatenate([np.full(len(t1), 50.0), -10.0 + 12.0 * t2])
    z_e = np.concatenate([np.full(len(t1), 45.0), np.full(len(t2), z2)])
    return x_e, y_e, z_e


@pytest.mark.parametrize("mode", SCENARIOS)
def test_oracle_matches_stored_positions(frames, scene, mode):
    """Manual recomputation must match the stored file within 2 mm."""
    df = frames[mode]
    x_e, y_e, z_e = _expected_positions(mode, df, scene)
    stored = df[["x_m", "y_m", "z_m"]].to_numpy()
    expect = np.column_stack([x_e, y_e, z_e])
    err = float(np.max(np.abs(stored - expect)))
    assert err <= TOL_M, f"{mode}: oracle mismatch — max error {err * 1000:.2f} mm"
