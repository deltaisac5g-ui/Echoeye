"""E07b — St Andrews/MathWorks spectrogram images (external validation).

Zenodo 18553708 (CC BY 4.0, University of St Andrews / MathWorks) publishes
the processed micro-Doppler spectrogram IMAGES of their three real FMCW
radars (24 / 94 / 207 GHz) for drone / bird / clutter / noise trials, plus
label CSVs. No raw IQ ships in this subset, so the external validation
replays THEIR published images through the S9 feature contract:

    PNG (512x512 RGB, jet colourmap, clim [-60, -10] dB)
      → invert jet via an empirical LUT calibrated from the images themselves
      → dB matrix (rows = velocity m/s, columns = slow time)
      → time-averaged velocity profile
      → centroid / bandwidth / entropy (+ peak, noise floor, SNR, flatness)
      → classical baselines under their official trial-disjoint split
        and our grouped-by-trial re-split.

Their MATLAB chain (uint16 .dat → range FFT → Gauss-256 slow-time STFT) is
read as documentation only — never executed. The colour-map inversion is an
approximation: pixel colours are matched to an empirical jet LUT, so dB
values carry a small calibration error; the match distance is reported.

Every row carries the same governance columns as E07/KTH: MEASURED,
PRE-GATE, sign-off false, and the mandatory domain-gap note (24/94/207 GHz
FMCW is NOT the 3.75 GHz passive bistatic 5G-NR radar EchoEye models).
"""

from __future__ import annotations

import colorsys
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from echoeye.microdoppler.stft import (
    spectral_bandwidth,
    spectral_centroid,
    spectral_entropy,
)

DATA_STATUS = "MEASURED"
GATE_STATUS = "PRE_GATE_OWNER_DECISION"
OFFICIAL_SIGNOFF = False
SCHEMA_VERSION = 1
SOURCE_DATASET = "st_andrews_mathworks"
CLIM = (-60.0, -10.0)
IMAGE_SIZE = 512
FOUR_CLASSES = ("drone", "bird", "clutter", "noise")

DOMAIN_GAP_NOTE = (
    "Domain gap: St Andrews/MathWorks radars are active monostatic FMCW at "
    "24/94/207 GHz (Blunderbuss/T220/Theseus); EchoEye is a passive bistatic "
    "5G-NR radar at 3.75 GHz. Same micro-Doppler physics, different radar — "
    "never claim equivalence. Features here are image-derived from the "
    "authors' published spectrograms."
)


@dataclass(frozen=True)
class BandSpec:
    name: str
    lambda_m: float
    chirp_period_s: float
    range_bins: int
    range_resolution_m: float

    @property
    def fc_hz(self) -> float:
        return 299792458.0 / self.lambda_m

    @property
    def fs_slow_hz(self) -> float:
        return 1.0 / self.chirp_period_s

    @property
    def v_max_mps(self) -> float:
        """Unambiguous velocity: λ · fs_slow / 4 (±v_max window)."""
        return self.lambda_m * self.fs_slow_hz / 4.0


BANDS: dict[str, BandSpec] = {
    "24GHz": BandSpec("24GHz", 0.0125, 200e-6, 512, 0.6),
    "94GHz": BandSpec("94GHz", 0.0032, 77.269e-6, 1024, 0.2),
    "207GHz": BandSpec("207GHz", 0.0014, 67.58e-6, 4096, 0.075),
}


def velocity_axis(band: BandSpec, n: int) -> np.ndarray:
    """Velocity axis top-row → bottom-row: +v_max … −v_max (from their flipud)."""
    return np.linspace(band.v_max_mps, -band.v_max_mps, n)


# ---------------------------------------------------------------------------
# Jet calibration / inversion
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class JetCalibration:
    colors: np.ndarray  # (K, 3) uint8, sorted along the jet path
    fracs: np.ndarray   # (K,) fraction along the path, 0..1
    mean_dist: float
    max_dist: float


def _sample_paths(image_paths: Sequence[Path], max_images: int, seed: int) -> list[Path]:
    paths = list(image_paths)
    if len(paths) <= max_images:
        return paths
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(paths), size=max_images, replace=False))
    return [paths[i] for i in idx]


def calibrate_jet(
    image_paths: Sequence[Path],
    *,
    max_images: int = 40,
    seed: int = 42,
    max_colors: int = 4096,
) -> JetCalibration:
    """Build an empirical jet LUT from the images themselves.

    Samples dominant pixel colours, orders them along the jet path (hue runs
    240° blue → 0° red; the two dark ramps are ordered by B then R), and
    returns the colour → fraction mapping used to invert every image.
    """
    sample = _sample_paths(image_paths, max_images, seed)
    counts: Counter[tuple[int, int, int]] = Counter()
    for path in sample:
        if isinstance(path, (str, Path)):
            arr = np.asarray(Image.open(Path(path)).convert("RGB"))
        else:
            arr = np.asarray(path).convert("RGB") if np.asarray(path).dtype != np.uint8 else np.asarray(path)
        flat = arr.reshape(-1, 3)[::4]
        counts.update(map(tuple, flat.tolist()))
    if not counts:
        raise ValueError("no pixels sampled — cannot calibrate the jet LUT")

    max_count = max(counts.values())
    keep = [c for c, n in counts.most_common(max_colors) if n >= max(4, 0.002 * max_count)]
    if len(keep) < 8:
        keep = [c for c, _ in counts.most_common(256)]
    colors = np.asarray(keep, dtype=np.uint8)

    params = []
    for color in colors:
        hue, _sat, _val = colorsys.rgb_to_hsv(
            color[0] / 255.0, color[1] / 255.0, color[2] / 255.0
        )
        hue_deg = hue * 360.0
        if hue_deg < 15.0 or hue_deg > 345.0:
            # red ramp: bright orange fades to dark red, R decreases — order
            # by brightness so pure red precedes the dark tail
            param = 0.95 + (255.0 - color[0]) / 255.0 * 0.05
        else:
            param = ((240.0 - hue_deg) % 360.0) / 240.0 * 0.95
        params.append((min(max(param, 0.0), 1.0), int(color[1]), int(color[0])))
    order = sorted(range(len(colors)), key=lambda i: params[i])
    # The colourmap index is what imagesc maps linearly to data — so the
    # fraction must be rank-based over the ordered LUT, not the hue value.
    fracs = np.linspace(0.0, 1.0, len(colors))
    if fracs.max() - fracs.min() < 0.5:
        raise ValueError("degenerate jet calibration: colours do not span the jet path")
    return JetCalibration(
        colors=colors[order],
        fracs=fracs,
        mean_dist=0.0,
        max_dist=0.0,
    )


def invert_jet(
    img_rgb: np.ndarray,
    cal: JetCalibration,
) -> tuple[np.ndarray, float, float]:
    """RGB image → dB matrix via nearest calibrated jet colour."""
    flat = img_rgb.reshape(-1, 3).astype(np.int16)
    codes, inverse = np.unique(flat, axis=0, return_inverse=True)
    colors = cal.colors.astype(np.int16)
    d2 = ((codes[:, None, :].astype(float) - colors[None, :, :].astype(float)) ** 2).sum(-1)
    nearest = d2.argmin(1)
    dist = np.sqrt(d2.min(1))
    frac = cal.fracs[nearest]
    db = CLIM[0] + frac * (CLIM[1] - CLIM[0])
    db_matrix = db[inverse].reshape(img_rgb.shape[0], img_rgb.shape[1])
    return db_matrix, float(dist.mean()), float(dist.max())


def image_doppler_features(
    db: np.ndarray,
    band: BandSpec,
) -> dict[str, float]:
    """S9 features from a dB matrix (rows = velocity, columns = slow time)."""
    power = np.power(10.0, db / 10.0)
    profile = power.mean(axis=1)
    total = profile.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("degenerate spectrogram image: zero energy profile")
    velocity = velocity_axis(band, profile.size)
    centroid = spectral_centroid(velocity, profile[:, None])
    bandwidth = spectral_bandwidth(velocity, profile[:, None])
    entropy = spectral_entropy(profile[:, None])
    peak_index = int(np.argmax(profile))
    peak_power_db = float(10.0 * np.log10(profile[peak_index]))
    noise_floor_db = float(10.0 * np.log10(np.median(profile)))
    flatness = float(np.exp(np.mean(np.log(np.maximum(profile, np.finfo(float).tiny)))) / total * profile.size)
    return {
        "doppler_centroid_mps": round(float(centroid), 4),
        "doppler_bandwidth_mps": round(float(bandwidth), 4),
        "doppler_entropy": round(float(entropy), 6),
        "peak_velocity_mps": round(float(velocity[peak_index]), 4),
        "peak_power_db": round(peak_power_db, 3),
        "noise_floor_db": round(noise_floor_db, 3),
        "snr_db": round(peak_power_db - noise_floor_db, 3),
        "spectral_flatness": round(flatness, 8),
    }


# ---------------------------------------------------------------------------
# Labels + contract
# ---------------------------------------------------------------------------
def load_label_frames(root: Path) -> pd.DataFrame:
    """Union of the authors' official 4cls train/eval CSVs, split-tagged."""
    root = Path(root)
    frames = []
    for split, name in (("train", "train_4cls.csv"), ("eval", "eval_4cls.csv")):
        frame = pd.read_csv(root / name)
        frame["split_published"] = split
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df["trial"] = df["filename"].str.rsplit("/", n=1).str[0]
    df["band"] = df["filename"].str.split("/", n=1).str[0]
    df["image"] = "data/" + df["filename"]
    if not df["band"].isin(BANDS).all():
        unknown = sorted(set(df["band"]) - set(BANDS))
        raise ValueError(f"unknown bands in labels: {unknown}")
    if df["trial"].groupby(df["image"]).nunique().max() != 1:
        raise ValueError("image maps to more than one trial")
    return df


def grouped_split_by_trial(
    df: pd.DataFrame,
    *,
    seed: int = 42,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> pd.DataFrame:
    """Trial-disjoint 60/20/20, stratified by four-class label (deterministic)."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    trials = (
        df.groupby("trial", sort=True)["label"]
        .agg(lambda values: values.value_counts().index[0])
        .reset_index()
    )
    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    for cls in sorted(trials["label"].unique()):
        rows = trials.loc[trials["label"] == cls, "trial"].to_numpy()
        rows = np.sort(rows)
        rng.shuffle(rows)
        n = len(rows)
        if n < 3:
            raise ValueError(f"class {cls!r} has {n} trial(s); grouped split needs >= 3")
        n_train = max(1, int(round(n * fractions[0])))
        n_val = max(1, int(round(n * fractions[1])))
        n_test = max(1, n - n_train - n_val)
        for trial in rows[:n_train]:
            assignment[str(trial)] = "train"
        for trial in rows[n_train : n_train + n_val]:
            assignment[str(trial)] = "val"
        for trial in rows[n_train + n_val :]:
            assignment[str(trial)] = "test"
    out = df.copy()
    out["split_grouped"] = out["trial"].map(assignment)
    if out["split_grouped"].isna().any():
        raise RuntimeError("grouped split left unassigned trials")
    return out


def canonical_features_hash(df: pd.DataFrame, columns: Sequence[str]) -> str:
    h = hashlib.sha256()
    for sample_id in df["sample_id"].astype(str):
        h.update(sample_id.encode("utf-8"))
        h.update(b"\0")
    numeric = df[list(columns)].to_numpy(dtype=np.float64)
    h.update(np.ascontiguousarray(np.round(numeric, 6)).tobytes())
    return h.hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk):
            h.update(block)
    return h.hexdigest()


FEATURE_COLUMNS = [
    "doppler_centroid_mps",
    "doppler_bandwidth_mps",
    "doppler_entropy",
    "peak_velocity_mps",
    "peak_power_db",
    "noise_floor_db",
    "snr_db",
    "spectral_flatness",
]


def build_contract(
    root: str | Path,
    out_dir: str | Path,
    *,
    calibrate_images: int = 40,
    seed: int = 42,
    progress_every: int = 500,
) -> dict[str, Any]:
    """Extract features for every labelled image and write the E07b contract."""
    root = Path(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_label_frames(root)

    image_paths = [root / rel for rel in df["image"]]
    missing = [rel for rel, path in zip(df["image"], image_paths) if not path.is_file()]
    if missing:
        raise ValueError(f"{len(missing)} labelled images are missing on disk (e.g. {missing[0]})")

    cal = calibrate_jet(image_paths, max_images=calibrate_images, seed=seed)

    feature_rows: list[dict[str, Any]] = []
    distances: list[float] = []
    for index, (rel, path, band_name, cls, binary, model, split_pub, trial) in enumerate(
        zip(
            df["image"],
            image_paths,
            df["band"],
            df["four_cls"],
            df["drone_1_else_0"],
            df["drone_model"],
            df["split_published"],
            df["trial"],
        )
    ):
        band = BANDS[band_name]
        img = np.asarray(Image.open(path).convert("RGB"))
        db, mean_dist, max_dist = invert_jet(img, cal)
        distances.append(mean_dist)
        feats = image_doppler_features(db, band)
        feature_rows.append(
            {
                "sample_id": "SA-" + hashlib.sha256(rel.encode("utf-8")).hexdigest()[:12],
                "source_dataset": SOURCE_DATASET,
                "radar_type": "fmcw_multiband_measured",
                "data_status": DATA_STATUS,
                "gate_status": GATE_STATUS,
                "official_signoff": OFFICIAL_SIGNOFF,
                "image": rel,
                "band": band_name,
                "fc_hz": round(band.fc_hz, 1),
                "fs_slow_hz": round(band.fs_slow_hz, 2),
                "v_max_mps": round(band.v_max_mps, 4),
                "trial": trial,
                "label": cls,
                "four_cls": cls,
                "binary": "drone" if int(binary) == 1 else "non-drone",
                "drone_model": model if isinstance(model, str) and model else None,
                "split_published": split_pub,
                "jet_match_mean_dist": round(mean_dist, 2),
                "window_interval_s": 0.25,
                "window_overlap_s": 0.1,
                "feature_basis": "authors_spectrogram_image",
                "domain_gap_note": DOMAIN_GAP_NOTE,
                **feats,
            }
        )
        if progress_every and (index + 1) % progress_every == 0:
            print(f"  features: {index + 1:,}/{len(df):,} images")

    contract = pd.DataFrame(feature_rows)
    features_path = out / "st_andrews_features.parquet"
    contract.to_parquet(features_path, index=False)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "source_dataset": SOURCE_DATASET,
        "radar_type": "fmcw_multiband_measured",
        "data_status": DATA_STATUS,
        "gate_status": GATE_STATUS,
        "official_signoff": OFFICIAL_SIGNOFF,
        "domain_gap_note": DOMAIN_GAP_NOTE,
        "processing": {
            "feature_basis": "authors published spectrogram images (512x512 jet PNG)",
            "clim_db": list(CLIM),
            "jet_calibration_images": calibrate_images,
            "jet_lut_colors": int(len(cal.colors)),
            "jet_match_mean_dist": round(float(np.mean(distances)), 3),
            "velocity_axis": "v = -f*lambda/2, +v_max at image top (their flipud)",
            "feature_definitions": "same as E07/KTH (centroid/bandwidth/entropy on the time-averaged profile)",
        },
        "counts": {
            "images": int(len(contract)),
            "published_train": int((contract["split_published"] == "train").sum()),
            "published_eval": int((contract["split_published"] == "eval").sum()),
            "trials": int(contract["trial"].nunique()),
            "by_class": contract["four_cls"].value_counts().to_dict(),
            "by_band": contract["band"].value_counts().to_dict(),
        },
        "columns": {name: "" for name in contract.columns},
        "hashes": {
            "features_sha256": canonical_features_hash(contract, FEATURE_COLUMNS),
            "features_parquet_sha256": sha256_file(features_path),
            "labels_train_sha256": sha256_file(root / "train_4cls.csv"),
            "labels_eval_sha256": sha256_file(root / "eval_4cls.csv"),
        },
    }
    contract_path = out / "st_andrews_contract.json"
    contract_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "features": features_path,
        "contract": contract_path,
        "n_images": int(len(contract)),
        "features_sha256": payload["hashes"]["features_sha256"],
        "jet_mean_dist": payload["processing"]["jet_match_mean_dist"],
    }
