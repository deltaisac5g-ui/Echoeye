"""S4 demo — see geometry & Doppler work with your own eyes.

Standalone tour (not part of the acceptance tests): loads the scene (S1),
a trajectory (S2), and prints what each S4 module computes, row by row.

Run from the project root:
    python tools/demo_s4_channel.py
"""

import sys
from pathlib import Path

# Standalone run: point Python at the src/ layout (same pattern as trajectory.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from echoeye.channel import compute_doppler, compute_geometry
from echoeye.config import load_scene


def hr(title: str) -> None:
    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)


# ---------------------------------------------------------------- S1 inputs
scene = load_scene()
tx = scene["geometry"]["tx_xyz_m"]
rx = scene["geometry"]["rx_xyz_m"]
fc = scene["nr"]["fc_hz"]

hr("[1] INPUT FROM S1 — scene.yaml (via load_scene)")
print(f"Tx (5G tower)      : {tx} m")
print(f"Rx (us)            : {rx} m")
print(f"Carrier frequency  : {fc:.3e} Hz  ->  lambda = 299792458/fc = {299792458.0/fc:.4f} m")

# ---------------------------------------------------------------- S2 input
hr("[2] INPUT FROM S2 — trajectory_hover.parquet (first 3 rows)")
traj = pd.read_parquet("data/processed/trajectory_hover.parquet")
print(traj.head(3).to_string(index=False))
print("(... 10,000 rows total: the drone's position every 1 ms)")

# ------------------------------------------------- geometry.py in action
hr("[3] geometry.py — the wave's journey for every moment")
geom = compute_geometry(traj, tx, rx)
print("Columns: rt_m = tower->drone | rr_m = drone->us")
print("         dl_m = excess path (Rt+Rr-L) | tau_s = delay = dl/c")
print(geom.head(3).to_string(index=False))
rt0, rr0, lt0, dl0 = (geom[c].iloc[0] for c in ("rt_m", "rr_m", "lt_m", "dl_m"))
print(f"\nHand check (hover): {rt0:.2f} + {rr0:.2f} - {lt0:.2f} = DL {dl0:.2f} m")
print(f"Delay tau = {dl0:.2f} m / c = {geom['tau_s'].iloc[0]*1e9:.1f} nanoseconds")
print("NOTE: hover is stationary -> every row identical, and NO division by 2 anywhere.")

# -------------------------------------------------- doppler.py in action
hr("[4] doppler.py — the tone shift (approach_recede: the fly-by)")
traj_ar = pd.read_parquet("data/processed/trajectory_approach_recede.parquet")
geom_ar = compute_geometry(traj_ar, tx, rx)
fd_ar = compute_doppler(traj_ar, geom_ar, tx, rx, fc)

view = pd.DataFrame({"t_sec": fd_ar["t_sec"], "fd_hz": fd_ar["fd_hz"]})
print("First row (far, approaching) / mid (closest point) / last (receding):")
print(view.iloc[[0, 5000, 9999]].to_string(index=False))
print("\nSign convention: approaching -> fD > 0 | receding -> fD < 0")
print("The drone never changed speed — the flip comes from geometry alone.")

# ------------------------------------------- official scenario const_v
hr("[5] OFFICIAL SCENARIO — const_v (S-0001): first moment, full story")
traj_cv = pd.read_parquet("data/processed/trajectory_const_v.parquet")
geom_cv = compute_geometry(traj_cv, tx, rx)
fd_cv = compute_doppler(traj_cv, geom_cv, tx, rx, fc)
row = pd.concat(
    [traj_cv.iloc[0][["t_sec", "x_m", "y_m", "z_m"]],
     geom_cv.iloc[0][["rt_m", "rr_m", "dl_m"]],
     fd_cv.iloc[0][["fd_hz"]]]
)
print(row.to_string())
print(f"\ntau = {geom_cv['tau_s'].iloc[0]*1e9:.1f} ns | Doppler = {fd_cv['fd_hz'].iloc[0]:+.1f} Hz")
print("This row IS the answer key S6/S7 will be measured against.")

# --------------------------------------------------- link budget (M3)
hr("[6] link.py — how loud is the echo? (FSPL + alpha, hover)")
from echoeye.channel import compute_link, fspl_db, make_noise  # noqa: E402

lam = 299792458.0 / fc
geom_hv = compute_geometry(traj, tx, rx)
link = compute_link(geom_hv, scene["targets"][0]["rcs_sqm"], fc)
print(f"FSPL tower->drone : {link['fspl_t_db'].iloc[0]:.2f} dB  (Rt={geom_hv['rt_m'].iloc[0]} m)")
print(f"FSPL drone->us    : {link['fspl_r_db'].iloc[0]:.2f} dB  (Rr={geom_hv['rr_m'].iloc[0]} m)")
print(f"alpha_mag = sqrt(sigma)/(Rt*Rr) = {link['alpha_mag'].iloc[0]:.3e}")
noise = make_noise(200_000, 1e-6, scene["channel"]["snr_db"], seed=scene["seed"])
measured_snr = 10 * np.log10(1e-6 / np.mean(np.abs(noise) ** 2))
print(f"Noise calibrated -> measured SNR = {measured_snr:.2f} dB "
      f"(scene demands {scene['channel']['snr_db']} dB)")

# ---------------------------------------------- answer key written (M4)
hr("[7] echo_gt.parquet — the official answer key (already on disk)")
gt = pd.read_parquet("data/processed/echo_gt_const_v.parquet")
cols = ["t_sec", "dl_m", "tau_s", "fd_hz", "fspl_t_db", "fspl_r_db", "alpha_mag"]
print(f"Columns ({len(gt.columns)}): {', '.join(gt.columns)}")
print("const_v: approaching -> CPA -> receding, in one table:")
print(gt[cols].iloc[[0, 5000, 9999]].to_string(index=False))
print("Notice fD: +183.7 Hz -> ~0 (CPA at t=5s) -> -183.7 Hz — geometry alone flips it.")

hr("DONE — your S4 core is alive. Acceptance gate: pytest tests/ -v")
