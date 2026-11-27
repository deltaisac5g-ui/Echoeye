"""S3 acceptance tests — NR OFDM waveform + SRS beacon (SIM-02).

The oracle here is independent: the CP structure is re-derived from the
documented 38.211 values inside this module and the received grid is
replayed from the raw tx samples without calling the generator's demod.

Reference alignment (S1 is the law): fc / scs / bw / n_fft come from
scene.yaml exactly. RESOLVED 2026-11-17: the earlier 1024-vs-4096 deviation
ended by S1-owner decision — scene.yaml now declares 4096 directly and
waveform/scene are consistent; the consistency is pinned by
test_nfft_matches_scene.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from echoeye.config import load_scene
from echoeye.nr.waveform import (
    CP_LONG_SAMPLES,
    CP_NORMAL_SAMPLES,
    N_SYM,
    SRS_COMB,
    SRS_N_RB,
    SRS_SYMBOL_INDEX,
    WAVEFORM_N_FFT,
    generate,
)

TOL = 1e-12  # loopback is analytic — replay must be exact to float noise


@pytest.fixture(scope="module")
def scene():
    return load_scene()


@pytest.fixture(scope="module")
def gen(tmp_path_factory):
    root = tmp_path_factory.mktemp("s3_out")
    return generate(scene=load_scene(), output_root=root)


@pytest.fixture(scope="module")
def config(gen):
    with open(gen["config_path"], encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Scene alignment (the numbers reconciliation)
# ---------------------------------------------------------------------------

def test_nfft_matches_scene(scene):
    """CONSISTENCY, pinned — scene.yaml and the waveform agree on n_fft.

    History: scene.yaml originally declared 1024 while its own bw_hz
    (100 MHz) needs ≥3276 subcarriers (1024 SCs carry only 30.72 MHz); the
    waveform ran 4096 as a documented deviation (HANDOVER_S3.md decision 1).
    RESOLVED 2026-11-17 by S1-owner decision: scene.yaml declares 4096
    directly. If either number changes again by decision, update THIS test
    consciously.
    """
    assert scene["nr"]["n_fft"] == 4096  # reference aligned by decision
    assert WAVEFORM_N_FFT == 4096        # waveform's locked size
    assert scene["nr"]["n_fft"] == WAVEFORM_N_FFT  # deviation closed


def test_s3_numbers_come_from_scene(gen, scene):
    """fc / SCS / BW / n_fft come from scene.yaml exactly (S1 is the law)."""
    nr = scene["nr"]
    assert gen["fc_hz"] == nr["fc_hz"]
    assert gen["scs_khz"] == nr["scs_khz"]
    assert gen["bw_hz"] == nr["bw_hz"]
    assert gen["n_fft"] == WAVEFORM_N_FFT == 4096
    assert gen["scene_n_fft"] == nr["n_fft"] == 4096


def test_config_mirrors_scene(config, scene):
    """nr_config.yaml mirrors the scene contract (fc/scs/bw/n_fft)."""
    nr = scene["nr"]
    assert config["scenario_id"] == scene["scenario_id"]
    assert config["seed"] == scene["seed"]
    assert config["fc_hz"] == nr["fc_hz"]
    assert config["scs_khz"] == nr["scs_khz"]
    assert config["bw_hz"] == nr["bw_hz"]
    assert config["n_fft"] == 4096                       # waveform's locked size
    assert config["n_fft_scene_declared"] == nr["n_fft"] == 4096
    assert config["n_fft_deviation"] is None             # deviation closed 2026-11-17


def test_fs_is_nfft_times_scs(gen, scene):
    assert gen["fs_hz"] == gen["n_fft"] * gen["scs_khz"] * 1e3
    assert gen["fs_hz"] == pytest.approx(122.88e6)  # standard NR rate @ 100 MHz, μ=1


# ---------------------------------------------------------------------------
# TX structure & independent replay oracle
# ---------------------------------------------------------------------------

def test_tx_length_matches_cp_structure(gen):
    """len(tx) = 14·n_fft + ΣCP = 14·4096 + 352 + 13·288 = 61440."""
    n_fft = gen["n_fft"]
    expected = N_SYM * n_fft + CP_LONG_SAMPLES + (N_SYM - 1) * CP_NORMAL_SAMPLES
    tx = np.load(gen["tx_path"])
    assert len(tx) == expected == gen["total_tx_samples"] == 61440


def test_tx_is_complex_finite(gen):
    tx = np.load(gen["tx_path"])
    assert np.iscomplexobj(tx)
    assert np.isfinite(tx).all()
    assert (np.abs(tx) > 0).any()  # non-trivial signal


def test_independent_replay_reproduces_grid(gen):
    """Oracle: strip CP with the documented 288/352 structure and FFT÷√N —
    the received grid must equal the stored grid without the generator's help."""
    n_fft = gen["n_fft"]
    tx = np.load(gen["tx_path"])
    grid = np.load(gen["grid_path"])

    cp_lengths = np.full(N_SYM, CP_NORMAL_SAMPLES, dtype=int)
    cp_lengths[0] = CP_LONG_SAMPLES

    rx_symbols = []
    cursor = 0
    for i in range(N_SYM):
        start = cursor + cp_lengths[i]
        segment = tx[start:start + n_fft]
        assert len(segment) == n_fft
        rx_symbols.append(np.fft.fftshift(np.fft.fft(segment) / np.sqrt(n_fft)))
        cursor += cp_lengths[i] + n_fft
    assert cursor == len(tx)

    rx = np.stack(rx_symbols)
    assert np.max(np.abs(rx - grid)) <= TOL


def test_cp_of_symbol0_is_long_tail_copy(gen):
    """CP = tail copy of the symbol body; symbol 0 uses the long CP."""
    n_fft = gen["n_fft"]
    tx = np.load(gen["tx_path"])
    body0 = tx[CP_LONG_SAMPLES:CP_LONG_SAMPLES + n_fft]
    assert np.array_equal(tx[:CP_LONG_SAMPLES], body0[-CP_LONG_SAMPLES:])
    # symbol 1 CP is the normal length
    body1_start = CP_LONG_SAMPLES + n_fft + CP_NORMAL_SAMPLES
    body1 = tx[body1_start:body1_start + n_fft]
    assert np.array_equal(
        tx[CP_LONG_SAMPLES + n_fft:CP_LONG_SAMPLES + n_fft + CP_NORMAL_SAMPLES],
        body1[-CP_NORMAL_SAMPLES:],
    )


def test_loopback_evm(gen):
    """Acceptance: loopback EVM < 1e-6 (plan bar is 0.1% — we hold 1e-6)."""
    assert gen["evm"] < 1e-6


def test_tx_power_convention(gen):
    """TX amplitude convention guard: mod = IFFT·√N (plan pitfall W2-1).

    The √N factor CANCELS inside the loopback, so EVM alone cannot catch a
    missing/extra scaling — this test pins the absolute level instead
    (Parseval): the active symbol body must carry mean power
    n_pilots / n_fft = 1632/4096 ≈ 0.398.
    """
    n_fft = gen["n_fft"]
    pos = np.load(gen["pilot_positions_path"])
    tx = np.load(gen["tx_path"])
    cp = np.full(N_SYM, CP_NORMAL_SAMPLES, dtype=int)
    cp[0] = CP_LONG_SAMPLES
    active_start = int(cp[:SRS_SYMBOL_INDEX].sum() + SRS_SYMBOL_INDEX * n_fft)
    body = tx[active_start + CP_NORMAL_SAMPLES: active_start + CP_NORMAL_SAMPLES + n_fft]
    expected_power = len(pos) / n_fft
    actual_power = float(np.mean(np.abs(body) ** 2))
    assert actual_power == pytest.approx(expected_power, rel=1e-9), (
        f"TX power {actual_power:.6f} != sqrt-N convention {expected_power:.6f} — "
        "the mod/demod scaling was tampered with"
    )


# ---------------------------------------------------------------------------
# SRS beacon structure
# ---------------------------------------------------------------------------

def test_srs_beacon_only_symbol_13(gen):
    """Locked decision: exactly one active symbol (the SRS beacon on 13)."""
    grid = np.load(gen["grid_path"])
    active = [i for i in range(grid.shape[0]) if (np.abs(grid[i]) > 1e-12).any()]
    assert active == [SRS_SYMBOL_INDEX] == [13]


def test_srs_pilot_count_and_comb(gen):
    """272 RB × 12 SC / comb-2 = 1632 pilots, uniformly comb-2 spaced."""
    pos = np.load(gen["pilot_positions_path"])
    n_fft = gen["n_fft"]
    assert len(pos) == SRS_N_RB * 12 // SRS_COMB == 1632
    assert set(pos[:, 0]) == {SRS_SYMBOL_INDEX}
    sc = np.sort(pos[:, 1])
    assert np.all(np.diff(sc) == SRS_COMB)
    # centered: first pilot at (n_fft - n_sc)/2
    assert sc[0] == (n_fft - SRS_N_RB * 12) // 2 == 416
    assert sc[-1] <= n_fft - 1


def test_srs_occupied_bw_within_scene_bw(gen, scene):
    """272 RB @ 30 kHz = 97.92 MHz ≤ 100 MHz declared by the scene."""
    occupied = SRS_N_RB * 12 * gen["scs_khz"] * 1e3
    assert gen["occupied_bw_hz"] == pytest.approx(occupied)
    assert occupied <= scene["nr"]["bw_hz"]


def test_srs_sequence_unit_modulus(gen):
    seq = np.load(gen["sequence_path"])
    assert np.iscomplexobj(seq)
    assert np.allclose(np.abs(seq), 1.0, atol=1e-12)


def test_pilot_positions_map_grid_to_sequence(gen):
    """grid[symbol, sc] == sequence value at every pilot position."""
    grid = np.load(gen["grid_path"])
    pos = np.load(gen["pilot_positions_path"])
    seq = np.load(gen["sequence_path"])
    assert np.allclose(grid[pos[:, 0], pos[:, 1]], seq, atol=1e-12)


# ---------------------------------------------------------------------------
# Reproducibility & config hygiene
# ---------------------------------------------------------------------------

def test_generation_is_deterministic(tmp_path, scene):
    """Same scene → bit-for-bit identical tx (reproducibility rule 6)."""
    r1 = generate(scene=scene, output_root=tmp_path / "run1")
    r2 = generate(scene=scene, output_root=tmp_path / "run2")
    assert (tmp_path / "run1" / "data" / "processed" / "tx_samples.npy").read_bytes() == (
        tmp_path / "run2" / "data" / "processed" / "tx_samples.npy"
    ).read_bytes()
    assert r1["evm"] == r2["evm"]


class NoDupLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [k.value for k, _ in node.value]
        if len(keys) != len(set(keys)):
            raise ValueError(f"duplicate YAML keys found: {keys}")
        return super().construct_mapping(node, deep=False)


def test_config_file_is_clean(config, gen):
    """No duplicate keys, no stale legacy keys, CP values match the code constants."""
    with open(gen["config_path"], encoding="utf-8") as fh:
        yaml.load(fh, Loader=NoDupLoader)  # raises on duplicates
    assert "cp_len" not in config  # retired legacy key from the pre-merge version
    assert config["cp_normal_samples"] == CP_NORMAL_SAMPLES == 288
    assert config["cp_long_samples"] == CP_LONG_SAMPLES == 352
    assert config["cp_long_symbol_indices"] == [0]
    assert config["total_tx_samples"] == gen["total_tx_samples"]
    assert config["loopback"]["evm"] == pytest.approx(gen["evm"])


# ---------------------------------------------------------------------------
# Shipped-artifact integrity — the files stored in data/processed + configs
# must equal a fresh regeneration bit-for-bit (tamper guard; S11 formalises
# this with sha256 manifests later). Red-team drill A6/A7/A8 escaped until
# these existed — do not remove them.
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_shipped_tx_samples_match_regeneration(tmp_path, scene):
    """A6 guard: the shipped tx_samples.npy is exactly what the code generates."""
    gen = generate(scene=scene, output_root=tmp_path)
    shipped = _REPO_ROOT / "data" / "processed" / "tx_samples.npy"
    assert shipped.is_file(), "shipped tx_samples.npy missing from data/processed"
    assert np.array_equal(np.load(shipped), np.load(gen["tx_path"]))


def test_shipped_srs_artifacts_match_regeneration(tmp_path, scene):
    """A7 guard: shipped grid / pilots / sequence are the untampered originals."""
    gen = generate(scene=scene, output_root=tmp_path)
    for shipped_rel, fresh_key in (
        ("srs_grid.npy", "grid_path"),
        ("srs_pilot_positions.npy", "pilot_positions_path"),
        ("srs_sequence.npy", "sequence_path"),
    ):
        shipped = _REPO_ROOT / "data" / "processed" / shipped_rel
        assert shipped.is_file(), f"shipped {shipped_rel} missing"
        assert np.array_equal(np.load(shipped), np.load(gen[fresh_key])), (
            f"shipped {shipped_rel} differs from regeneration — tampered?"
        )


def test_shipped_config_matches_code(tmp_path, scene):
    """A8 guard: the shipped nr_config.yaml is clean, current, and consistent."""
    shipped = _REPO_ROOT / "configs" / "nr_config.yaml"
    assert shipped.is_file(), "shipped nr_config.yaml missing from configs"
    with shipped.open(encoding="utf-8") as fh:
        cfg = yaml.load(fh, Loader=NoDupLoader)  # raises on duplicate keys
    assert "cp_len" not in cfg  # legacy key from the pre-merge version
    assert cfg["cp_normal_samples"] == CP_NORMAL_SAMPLES
    assert cfg["cp_long_samples"] == CP_LONG_SAMPLES
    assert cfg["total_tx_samples"] == 61440
    fresh = generate(scene=scene, output_root=tmp_path)
    assert cfg["loopback"]["evm"] == pytest.approx(fresh["evm"], rel=1e-9)
    assert cfg["fs_hz"] == fresh["fs_hz"]
    assert cfg["n_fft"] == fresh["n_fft"] == 4096
    assert cfg["n_fft_scene_declared"] == 4096  # aligned by S1 decision 2026-11-17


def test_config_yaml_uses_explicit_sign_convention(config):
    """Values written by the module parse as real floats, never text."""
    for key in ("fc_hz", "bw_hz", "fs_hz"):
        assert isinstance(config[key], float), f"{key} must be a float, not text"
