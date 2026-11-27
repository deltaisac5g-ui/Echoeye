"""S4 acceptance tests — bistatic geometry & Doppler (SIM-03 core).

Oracle philosophy (same as S2): every expected value is recomputed here
from the documented equations — independently of the implementation — and
compared against the module output. The forbidden monostatic shortcuts are
tested explicitly: ``cτ/2`` and ``2v/λ`` must NOT appear in the numbers.

Locked with the plan (S4 section): ΔL = |Tx−T| + |T−Rx| − |Tx−Rx|,
τ = ΔL/c, fD = −(1/λ)·vᵀ(u_t+u_r); Tx/Rx/fc come from scene.yaml via
load_scene(); trajectories come from the S2 generator.
"""

import numpy as np
import pandas as pd
import pytest

from echoeye.channel import (
    C_MPS,
    DOPPLER_COLUMNS,
    GEOMETRY_COLUMNS,
    compute_doppler,
    compute_geometry,
)
from echoeye.config import load_scene
from echoeye.motion.trajectory import SCENARIOS, generate_all

TWO_TARGET_SCENARIOS = ("crossing", "near_crossing")


@pytest.fixture(scope="module")
def scene():
    return load_scene()


@pytest.fixture(scope="module")
def traj_frames(tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    return {mode: pd.read_parquet(p) for mode, p in generate_all(out).items()}


@pytest.fixture(scope="module")
def geom_frames(scene, traj_frames):
    tx = scene["geometry"]["tx_xyz_m"]
    rx = scene["geometry"]["rx_xyz_m"]
    return {mode: compute_geometry(df, tx, rx) for mode, df in traj_frames.items()}


@pytest.fixture(scope="module")
def fd_frames(scene, traj_frames, geom_frames):
    tx = scene["geometry"]["tx_xyz_m"]
    rx = scene["geometry"]["rx_xyz_m"]
    fc = scene["nr"]["fc_hz"]
    return {
        mode: compute_doppler(traj_frames[mode], geom_frames[mode], tx, rx, fc)
        for mode in traj_frames
    }


# ---------------------------------------------------------------------------
# Scene-derived constants
# ---------------------------------------------------------------------------

def test_wavelength_follows_scene_fc(scene):
    lam = C_MPS / scene["nr"]["fc_hz"]
    assert lam == pytest.approx(0.07994465547, rel=1e-9)  # ≈ 0.08 m @ 3.75 GHz


# ---------------------------------------------------------------------------
# Geometry — oracle & contract
# ---------------------------------------------------------------------------

def test_hover_geometry_oracle(scene, geom_frames):
    """Hand-recomputed hover geometry (the M0 paper exercise, machine-checked).

    Hover target sits at (40, 40, 30); Tx=[0,0,30], Rx=[500,0,10]:
    Rt=√3200≈56.57 m, Rr=√213600≈462.17 m, L=√250400≈500.40 m,
    ΔL≈18.34 m, τ≈61.2 ns — and the monostatic shortcut would say 377 ns.
    """
    tx = np.asarray(scene["geometry"]["tx_xyz_m"], dtype=float)
    rx = np.asarray(scene["geometry"]["rx_xyz_m"], dtype=float)
    tgt = np.array([40.0, 40.0, 30.0])

    rt = float(np.linalg.norm(tgt - tx))
    rr = float(np.linalg.norm(tgt - rx))
    lt = float(np.linalg.norm(rx - tx))
    dl = rt + rr - lt

    g = geom_frames["hover"]
    assert g["rt_m"].iloc[0] == pytest.approx(rt, abs=5e-4)
    assert g["rr_m"].iloc[0] == pytest.approx(rr, abs=5e-4)
    assert g["lt_m"].iloc[0] == pytest.approx(lt, abs=5e-4)
    assert g["lt_m"].nunique() == 1
    assert g["dl_m"].iloc[0] == pytest.approx(dl, abs=5e-4)
    assert g["tau_s"].iloc[0] == pytest.approx(dl / C_MPS, abs=1e-12)
    # stationary target → geometry identical on every row
    for col in ("rt_m", "rr_m", "dl_m", "tau_s"):
        assert g[col].nunique() == 1, f"hover {col} must be constant"


@pytest.mark.parametrize("mode", SCENARIOS)
def test_rt_column_matches_s2_stored(mode, traj_frames, geom_frames):
    """Tx→target distance must match S2's stored rt_m within rounding.

    S2 stores rt_m computed from EXACT positions (e.g. 40·cos(ωt) before
    rounding); we recompute from the stored 3-dp positions — the two agree
    within the 2 mm rounding bound (the same tolerance S2's oracle uses).
    """
    assert np.allclose(
        geom_frames[mode]["rt_m"], traj_frames[mode]["rt_m"], atol=2e-3
    )


def test_hover_delay_is_not_monostatic(geom_frames):
    """The explicit anti-cτ/2 proof: hover delay ≠ 2·Rt/c (differs by ~6×)."""
    g = geom_frames["hover"]
    tau_bistatic = g["tau_s"].iloc[0]
    tau_monostatic = 2.0 * g["rt_m"].iloc[0] / C_MPS
    assert tau_monostatic / tau_bistatic > 5.0, (
        "monostatic and bistatic delays must differ strongly — "
        "if they match, cτ/2 leaked into the geometry"
    )


@pytest.mark.parametrize("mode", SCENARIOS)
def test_excess_path_is_positive(mode, geom_frames):
    """ΔL > 0 everywhere (triangle inequality — targets are off the baseline)."""
    assert (geom_frames[mode]["dl_m"] > 0).all()


@pytest.mark.parametrize("mode", SCENARIOS)
def test_geometry_rows_align_with_trajectory(mode, traj_frames, geom_frames):
    g, t = geom_frames[mode], traj_frames[mode]
    assert list(g.columns) == list(GEOMETRY_COLUMNS)
    assert np.array_equal(g["t_sec"].to_numpy(), t["t_sec"].to_numpy())
    assert (g["target_id"].to_numpy() == t["target_id"].to_numpy()).all()


def test_crossing_geometry_covers_both_targets(traj_frames, geom_frames):
    """2 targets × 10,000 samples — geometry computed per row, no NaN."""
    g = geom_frames["crossing"]
    assert len(g) == 20_000
    assert set(g["target_id"]) == {"UAV001", "UAV002"}
    assert not g.drop(columns=["target_id"]).isna().any().any()


def test_target_on_tx_is_rejected(scene):
    """A target sitting exactly on Tx breaks the geometry — must be refused."""
    df = pd.DataFrame({
        "t_sec": [0.0],
        "target_id": ["X"],
        "x_m": [0.0],
        "y_m": [0.0],
        "z_m": [30.0],  # == tx_xyz_m
    })
    with pytest.raises(ValueError, match="coincides"):
        compute_geometry(
            df, scene["geometry"]["tx_xyz_m"], scene["geometry"]["rx_xyz_m"]
        )


# ---------------------------------------------------------------------------
# Doppler — oracle, identity, sign convention
# ---------------------------------------------------------------------------

def test_hover_zero_doppler(fd_frames):
    """Zero motion → Doppler exactly 0 everywhere (physics invariant table)."""
    assert (fd_frames["hover"]["fd_hz"] == 0.0).all()


def test_const_v_doppler_oracle_first_row(scene, fd_frames):
    """First-row Doppler recomputed independently from the scene contract.

    fD = −(1/λ)·vᵀ(u_t+u_r) at p0 — expected ≈ +184 Hz for S-0001
    (target approaching the bistatic geometry → path shrinking → positive).
    """
    t01 = scene["targets"][0]
    tx = np.asarray(scene["geometry"]["tx_xyz_m"], dtype=float)
    rx = np.asarray(scene["geometry"]["rx_xyz_m"], dtype=float)
    p0 = np.asarray(t01["p0_m"], dtype=float)
    v0 = np.asarray(t01["v0_mps"], dtype=float)
    lam = C_MPS / scene["nr"]["fc_hz"]

    u_t = (p0 - tx) / np.linalg.norm(p0 - tx)
    u_r = (p0 - rx) / np.linalg.norm(p0 - rx)
    expected = -np.dot(v0, u_t + u_r) / lam

    got = fd_frames["const_v"]["fd_hz"].iloc[0]
    assert got == pytest.approx(expected, rel=1e-3)


def test_doppler_matches_delta_L_rate(scene, traj_frames, geom_frames, fd_frames):
    """Physics identity: fD = −(1/λ)·dΔL/dt (numerically, on const_v).

    This is what makes the time-varying delay produce the Doppler for free.
    """
    lam = C_MPS / scene["nr"]["fc_hz"]
    g = geom_frames["const_v"]
    f = fd_frames["const_v"]
    t = g["t_sec"].to_numpy()
    ddl_dt = np.gradient(g["dl_m"].to_numpy(), t)
    expected = -ddl_dt / lam

    fd = f["fd_hz"].to_numpy()
    mask = np.abs(fd) > 10.0  # skip the zero crossing: rounding noise dominates there
    err = np.abs(fd[mask] - expected[mask])
    assert err.max() < 0.1 * np.abs(expected[mask]).max(), (
        f"Doppler/geometry identity broken: max |ΔfD| = {err.max():.2f} Hz"
    )


def test_approach_recede_doppler_sign_flip_at_cpa(scene, fd_frames):
    """approach_recede: Doppler positive → vanishes at CPA → negative.

    The fly-by passes the closest point at t = 5 s (y = 80 − 16t → y = 0).
    Sign convention (documented in doppler.py): approaching → fD > 0.
    """
    f = fd_frames["approach_recede"]
    t = f["t_sec"].to_numpy()
    fd = f["fd_hz"].to_numpy()
    assert fd[0] > 0, "approaching target must give positive Doppler (convention)"
    assert fd[-1] < 0, "receding target must give negative Doppler (convention)"
    window = np.abs(t - 5.0) <= 0.03  # CPA region
    assert np.abs(fd[window]).max() < 5.0, "Doppler must vanish at closest approach"


def test_doppler_columns_contract(fd_frames):
    assert list(fd_frames["hover"].columns) == list(DOPPLER_COLUMNS)


def test_doppler_rejects_misaligned_geometry(scene, traj_frames, geom_frames):
    """Doppler is row-coupled to geometry — a shortened frame must be refused."""
    tx = scene["geometry"]["tx_xyz_m"]
    rx = scene["geometry"]["rx_xyz_m"]
    fc = scene["nr"]["fc_hz"]
    g = geom_frames["hover"]
    with pytest.raises(ValueError, match="row-aligned"):
        compute_doppler(traj_frames["hover"], g.iloc[:-1], tx, rx, fc)
