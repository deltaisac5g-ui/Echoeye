"""S3 — 5G NR OFDM waveform + SRS pilot generation (SIM-02).

Single consolidated module (locked decision 2026-11-16): the generator,
modulator, demodulator, and config writer live here — no sibling variants.

Data flow (plan contract): S1 scene → S3 waveform → S4 channel (M5: iq.h5).

Physics / structure (matching the audited S3 delivery byte-for-byte):
- OFDM numerology from scene.yaml: fc 3.75 GHz, SCS 30 kHz (μ=1), BW 100 MHz.
  n_fft: 4096 (fs = 122.88 MHz, the standard NR rate for 100 MHz @ μ=1).
  RESOLVED 2026-11-17: the earlier 1024-vs-4096 documented deviation ended by
  S1-owner decision — scene.yaml now declares 4096 directly (HANDOVER_S3.md
  decision 1 closed). The waveform and the scene are consistent again.
- Normal CP per TS 38.211 Table 5.3.1-2 scaled with the FFT size:
  288 samples (352 for symbol 0) at n_fft 4096.
- mod = IFFT(ifftshift(grid))·√N, CP = tail copy; demod = fftshift(FFT/√N).
- SRS low-PAPR sequence Type 1 (Zadoff-Chu, TS 38.211 §5.2.2): u = 0,
  v = 0, α = 0, comb-2, 272 RB centered (97.92 MHz ≤ declared 100 MHz),
  mapped on symbol 13 — the ONLY active symbol (SRS beacon, locked
  decision for sensing; a full data grid is a future team decision).

Artifacts written by ``generate()``:
- ``data/processed/tx_samples.npy``   complex128 time-domain waveform (S4 M5 input)
- ``data/processed/srs_grid.npy``     centered resource grid (14 × n_fft)
- ``data/processed/srs_pilot_positions.npy``  (N,2) int [symbol, subcarrier]
- ``data/processed/srs_sequence.npy`` unit-modulus pilot values
- ``configs/nr_config.yaml``          the S3 config contract (clean, no duplicates)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Locked numerology constants (μ=1 baseline — scene.yaml is the authority for
# fc_hz / scs_khz / bw_hz / n_fft; these are structural, not scene numbers).
# ---------------------------------------------------------------------------
N_SYM = 14  # OFDM symbols per slot (normal CP)

CP_NORMAL_SAMPLES = 288  # TS 38.211 Table 5.3.1-2 at n_fft 4096, μ=1
CP_LONG_SAMPLES = 352    # long CP — applied at symbol 0 only (locked deviation:
                         # spec puts it at symbols 0 AND 7; kept as delivered so
                         # the audited tx_samples stay authoritative)
CP_LONG_SYMBOL_INDICES = (0,)

# SRS configuration (locked 2026-11-16 — one beacon symbol per slot)
SRS_N_RB = 272            # max SRS bandwidth per TS 38.211 §6.4.1.4.3 → 97.92 MHz
SRS_COMB = 2              # K_TC comb factor (allowed: 2/4/8)
SRS_COMB_OFFSET = 0
SRS_SYMBOL_INDEX = N_SYM - 1  # beacon on the last slot symbol
SRS_SEQUENCE_ID = 0       # n_ID_SRS → u = n_ID mod 30 (group/sequence hopping off)

EVM_LOOPBACK_LIMIT = 1e-6  # plan acceptance: EVM < 0.1% — we enforce 1e-6

# Waveform FFT size — RESOLVED 2026-11-17 (S1 owner decision).
# History: scene.yaml originally declared 1024, which was internally
# inconsistent with its own bw_hz (100 MHz needs ≥3276 subcarriers (273 RB
# × 12); 1024 SCs carry only 30.72 MHz). S3 ran 4096 as a documented
# deviation pending adjudication; the S1 owner then aligned scene.yaml to
# 4096 (the NR-standard rate for 100 MHz @ μ=1, fs = 122.88 MHz) — the
# deviation is CLOSED and waveform/scene are consistent (HANDOVER_S3.md
# decision 1). M5 must take fs_hz from nr_config.yaml.
WAVEFORM_N_FFT = 4096

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_OUT = _REPO_ROOT / "data" / "processed"
_DEFAULT_CONFIG = _REPO_ROOT / "configs" / "nr_config.yaml"


# ---------------------------------------------------------------------------
# Cyclic prefix
# ---------------------------------------------------------------------------
def cyclic_prefix_lengths(n_fft: int, n_sym: int = N_SYM) -> np.ndarray:
    """Normal-CP lengths scaled with the FFT size (spec values at 4096).

    Base values at the 2048 reference FFT are 144 (normal) and 176 (long);
    scaling by n_fft/2048 reproduces the standard 288 / 352 at n_fft 4096.
    """
    scale = n_fft / 2048
    normal = round(144 * scale)
    long = round(176 * scale)
    lengths = np.full(n_sym, normal, dtype=int)
    for idx in CP_LONG_SYMBOL_INDICES:
        if idx < n_sym:
            lengths[idx] = long
    return lengths


# ---------------------------------------------------------------------------
# SRS low-PAPR sequence — TS 38.211 §5.2.2 (Type 1)
# ---------------------------------------------------------------------------
def _largest_prime_below(n: int) -> int:
    def is_prime(k: int) -> bool:
        if k < 2:
            return False
        for d in range(2, int(math.isqrt(k)) + 1):
            if k % d == 0:
                return False
        return True

    candidate = n - 1
    while candidate >= 2:
        if is_prime(candidate):
            return candidate
        candidate -= 1
    raise ValueError("no prime found below the requested length")


def srs_low_papr_sequence(
    m_sc: int, u: int = 0, v: int = 0, alpha: float = 0.0
) -> tuple[np.ndarray, int, int]:
    """Zadoff-Chu low-PAPR reference sequence (cyclically extended to m_sc).

    Returns (sequence, n_zc, q); sequence is unit-modulus by construction.
    """
    if m_sc < 36:
        raise ValueError("SRS sequence requires M_sc >= 36")
    if not 0 <= u <= 29:
        raise ValueError("u must be in [0, 29]")
    if v not in (0, 1):
        raise ValueError("v must be 0 or 1")

    n_zc = _largest_prime_below(m_sc)
    q_bar = n_zc * (u + 1) / 31
    q = int(math.floor(q_bar + 0.5)) + v * ((-1) ** int(math.floor(2 * q_bar)))

    m = np.arange(n_zc)
    x_q = np.exp(-1j * np.pi * q * m * (m + 1) / n_zc)
    n = np.arange(m_sc)
    return x_q[n % n_zc] * np.exp(1j * alpha * n), n_zc, q


# ---------------------------------------------------------------------------
# Resource grid — SRS beacon on one symbol
# ---------------------------------------------------------------------------
def build_srs_grid(n_fft: int, n_sym: int = N_SYM):
    """Centered resource grid: zeros everywhere except the SRS beacon symbol.

    Returns (grid, pilot_positions, sequence):
    - grid            (n_sym, n_fft) complex128, centered ordering (DC at n_fft//2)
    - pilot_positions (N, 2) int64 rows [symbol_index, subcarrier_index]
    - sequence        (N,) complex128 unit-modulus pilot values
    """
    n_sc = SRS_N_RB * 12
    if n_sc > n_fft:
        raise ValueError(f"SRS bandwidth {SRS_N_RB} RB does not fit n_fft={n_fft}")
    if n_sc % SRS_COMB != 0:
        raise ValueError("SRS bandwidth invalid for the configured comb")

    grid = np.zeros((n_sym, n_fft), dtype=complex)

    m_sc = n_sc // SRS_COMB
    u = SRS_SEQUENCE_ID % 30  # group hopping disabled → u = n_ID mod 30
    sequence, _n_zc, _q = srs_low_papr_sequence(m_sc, u=u, v=0, alpha=0.0)

    start = (n_fft - n_sc) // 2
    active_bins = np.arange(start, start + n_sc)
    if not 0 <= SRS_COMB_OFFSET < SRS_COMB:
        raise ValueError("SRS comb offset invalid")
    pilot_bins = active_bins[SRS_COMB_OFFSET::SRS_COMB]
    if len(pilot_bins) != len(sequence):
        raise ValueError("SRS sequence and mapping length mismatch")

    grid[SRS_SYMBOL_INDEX, pilot_bins] = sequence

    pilot_positions = np.column_stack(
        (np.full(len(pilot_bins), SRS_SYMBOL_INDEX, dtype=np.int64), pilot_bins)
    )
    return grid, pilot_positions, sequence


# ---------------------------------------------------------------------------
# OFDM modulation / demodulation (centered grid ⇄ numpy FFT ordering)
# ---------------------------------------------------------------------------
def ofdm_modulate(grid: np.ndarray, cp_lengths: np.ndarray, n_fft: int) -> np.ndarray:
    """IFFT·√N per symbol with cyclic prefix from the symbol tail."""
    tx_symbols = []
    for i in range(grid.shape[0]):
        time_signal = np.fft.ifft(np.fft.ifftshift(grid[i])) * np.sqrt(n_fft)
        cp_len = int(cp_lengths[i])
        # NB: ``x[-0:]`` is the whole array (Python -0 == 0) — guard cp_len == 0
        prefix = time_signal[-cp_len:] if cp_len > 0 else time_signal[:0]
        tx_symbols.append(np.concatenate((prefix, time_signal)))
    return np.concatenate(tx_symbols)


def ofdm_demodulate(
    tx: np.ndarray, cp_lengths: np.ndarray, n_fft: int, n_sym: int = N_SYM
) -> np.ndarray:
    """CP-aware FFT÷√N demodulation back to the centered grid."""
    rx_symbols = []
    cursor = 0
    for i in range(n_sym):
        start = cursor + cp_lengths[i]
        rx_symbols.append(
            np.fft.fftshift(np.fft.fft(tx[start:start + n_fft]) / np.sqrt(n_fft))
        )
        cursor += cp_lengths[i] + n_fft
    if cursor != len(tx):
        raise ValueError("TX length does not match the CP structure")
    return np.stack(rx_symbols)


def loopback_evm(grid: np.ndarray, rx: np.ndarray) -> float:
    """EVM against the transmitted grid (loopback acceptance metric)."""
    reference_power = np.mean(np.abs(grid) ** 2)
    if reference_power <= 0:
        raise ValueError("empty resource grid")
    return float(np.sqrt(np.mean(np.abs(rx - grid) ** 2) / reference_power))


# ---------------------------------------------------------------------------
# Full generation — the sanctioned entry point
# ---------------------------------------------------------------------------
def generate(scene: dict | None = None, output_root: str | Path | None = None) -> dict:
    """Build the S3 waveform from the scene contract and write the artifacts.

    ``scene`` defaults to the shipped ``configs/scene.yaml`` loaded through
    ``echoeye.config.load_scene`` — the only sanctioned entry point (S1 rule).
    Writes into ``<output_root>/data/processed/`` and ``<output_root>/configs/``.

    Returns a dict with paths, evm, and the key numbers (for tests/handover).
    """
    if scene is None:
        from echoeye.config import load_scene  # local import: standalone-importable

        scene = load_scene()

    nr = scene["nr"]
    fc_hz = float(nr["fc_hz"])
    scs_khz = float(nr["scs_khz"])
    bw_hz = float(nr["bw_hz"])
    n_fft = WAVEFORM_N_FFT
    scene_n_fft = int(nr["n_fft"])
    n_sym = N_SYM

    delta_f = scs_khz * 1e3
    fs_hz = n_fft * delta_f

    cp_lengths = cyclic_prefix_lengths(n_fft, n_sym)
    grid, pilot_positions, sequence = build_srs_grid(n_fft, n_sym)

    tx = ofdm_modulate(grid, cp_lengths, n_fft)
    rx = ofdm_demodulate(tx, cp_lengths, n_fft, n_sym)
    evm = loopback_evm(grid, rx)
    if not evm < EVM_LOOPBACK_LIMIT:
        raise AssertionError(f"loopback EVM {evm:.3e} exceeds limit {EVM_LOOPBACK_LIMIT:.0e}")

    occupied_bw_hz = SRS_N_RB * 12 * delta_f
    if occupied_bw_hz > bw_hz:
        raise AssertionError("SRS occupied bandwidth exceeds the scene bandwidth")

    out_root = Path(output_root) if output_root is not None else _REPO_ROOT
    data_dir = out_root / "data" / "processed"
    configs_dir = out_root / "configs"
    data_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)

    tx_path = data_dir / "tx_samples.npy"
    grid_path = data_dir / "srs_grid.npy"
    positions_path = data_dir / "srs_pilot_positions.npy"
    sequence_path = data_dir / "srs_sequence.npy"
    config_path = configs_dir / "nr_config.yaml"

    np.save(tx_path, tx)
    np.save(grid_path, grid)
    np.save(positions_path, pilot_positions)
    np.save(sequence_path, sequence)

    config = {
        "stage": "S3-waveform",
        "scenario_id": scene["scenario_id"],
        "seed": scene["seed"],
        # scene contract numbers (mirrored for downstream convenience)
        "fc_hz": fc_hz,
        "scs_khz": scs_khz,
        "bw_hz": bw_hz,
        "n_fft": n_fft,
        # scene/waveform consistency (resolved 2026-11-17 — deviation closed)
        "n_fft_scene_declared": scene_n_fft,
        "n_fft_scene_fits_own_bw": scene_n_fft >= SRS_N_RB * 12,
        "n_fft_deviation": (
            "documented — scene n_fft 1024 carries 85 RB (30.72 MHz) while its "
            "own bw_hz 100 MHz needs ≥273 RB (3276 SC); waveform uses "
            "WAVEFORM_N_FFT=4096 (HANDOVER_S3.md decision 1, pending S1 owner)"
            if scene_n_fft != n_fft else None
        ),
        # S3-derived structure
        "numerology_mu": 1,
        "n_sym": n_sym,
        "fs_hz": fs_hz,
        "slot_duration_s": len(tx) / fs_hz,
        "cyclic_prefix": "normal",
        "cp_normal_samples": int(cp_lengths[1]),
        "cp_long_samples": int(cp_lengths[0]),
        "cp_long_symbol_indices": list(CP_LONG_SYMBOL_INDICES),
        "total_tx_samples": int(len(tx)),
        "occupied_bw_hz": occupied_bw_hz,
        "srs": {
            "n_rb": SRS_N_RB,
            "comb": SRS_COMB,
            "comb_offset": SRS_COMB_OFFSET,
            "symbol_index": SRS_SYMBOL_INDEX,
            "sequence_id": SRS_SEQUENCE_ID,
            "group_index_u": SRS_SEQUENCE_ID % 30,
            "pilot_count": int(len(pilot_positions)),
            "active_symbols": [SRS_SYMBOL_INDEX],  # locked: SRS beacon, rest empty
        },
        "loopback": {
            "evm": evm,
            "evm_limit": EVM_LOOPBACK_LIMIT,
            "evm_percent": evm * 100.0,
        },
        "files": {
            "tx_samples": "data/processed/tx_samples.npy",
            "srs_grid": "data/processed/srs_grid.npy",
            "pilot_positions": "data/processed/srs_pilot_positions.npy",
            "srs_sequence": "data/processed/srs_sequence.npy",
        },
    }
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, sort_keys=False, allow_unicode=True)

    return {
        "tx_path": tx_path,
        "config_path": config_path,
        "grid_path": grid_path,
        "pilot_positions_path": positions_path,
        "sequence_path": sequence_path,
        "fc_hz": fc_hz,
        "scs_khz": scs_khz,
        "bw_hz": bw_hz,
        "n_fft": n_fft,
        "scene_n_fft": scene_n_fft,
        "fs_hz": fs_hz,
        "total_tx_samples": int(len(tx)),
        "occupied_bw_hz": occupied_bw_hz,
        "pilot_count": int(len(pilot_positions)),
        "evm": evm,
    }


if __name__ == "__main__":  # standalone: python src/echoeye/nr/waveform.py
    import sys

    sys.path.insert(0, str(_REPO_ROOT / "src"))
    result = generate()
    print("=" * 60)
    print("EchoEye | S3 waveform generated (scene S-0001 contract)")
    print("=" * 60)
    print(f"fc_hz            : {result['fc_hz']:.3e}")
    print(f"scs_khz          : {result['scs_khz']:.0f}")
    print(f"bw_hz            : {result['bw_hz']:.3e}")
    print(f"n_fft            : {result['n_fft']}")
    print(f"fs_hz            : {result['fs_hz']:.3e}")
    print(f"occupied_bw_hz   : {result['occupied_bw_hz']:.3e}")
    print(f"total_tx_samples : {result['total_tx_samples']}")
    print(f"pilot_count      : {result['pilot_count']}")
    print(f"loopback EVM     : {result['evm']:.3e}")
    print(f"tx_samples.npy   : {result['tx_path']}")
    print(f"nr_config.yaml   : {result['config_path']}")
