"""S7 — Range–Doppler Processing (DSP-B): the secret image.

This is the stage that produces "the most famous image in the project": a
range–Doppler map whose horizontal axis is distance (metres, near→far) and
whose vertical axis is speed (Hz, slow→fast), with every moving object
appearing as a bright point. The plan (PLAN_COMPLETE p.5/p.13, S7 role)
calls it the picture that converts every number the chain has produced into
a single readable image — the one the doctor is shown first.

Plan equation (the heart of the role):

    Z[p, q] = Σ_k Σ_l Ĥ[k, l] · e^(+j2πkp/K) · e^(−j2πlq/L)

Read it as a 2D transform of the channel estimate Ĥ over (subcarrier k,
slow-time l): one IFFT/FFT pair whose output bins are range (delay) and
Doppler (slow-time frequency). The Ĥ[f, t] block the plan says S6 hands S7
is ``channel_estimate_model`` (HANDOVER_S6 §5 — "the Ĥ[f,t] parametric —
the one E09 asks S6 to hand to S7").

The pipeline that turns S6's Ĥ into the map, axis by axis:

    S6 Ĥ[m, p] (n_rows × n_pilots)
        │  · range-window on the pilot axis (suppress delay sidelobes)
        │  · slow-time window on the row axis (suppress Doppler sidelobes)
        ▼
    IFFT(range axis)  →  delay bins  →  × c/2  →  range bins in METRES
        (the inverse transform: e^(+j2πkp/K) — a delay is a phase ramp
         in frequency, so delay lives in the IFFT of the spectrum)
        ▼
    FFT(slow-time axis) →  Doppler bins  →  × 1/TCPI  →  Hz
        (slow-time is the t_sec grid from the record, one snapshot per row;
         the Doppler frequency f_D lives in the slow-time FFT of |Ĥ|)
        ▼
    Z[range_m, doppler_hz]  — the Range–Doppler map (axes in m / Hz)

Acceptance (PLAN_COMPLETE p.5 DoD + p.13 role sheet, the gates S7 must pass):
- target peak inside the CORRECT range-Doppler bin ±1 (single-target case)
- two targets SEPARATE when the bandwidth is sufficient (BW law, E03)
- axes are METRES and HERTZ — never raw bins (the most common S7 bug,
  R2 in the rescue guide: "the axes say bins not metres")
- the measured Doppler peak ≈ the S6 oracle fd_hz (the plan-law cross-check,
  p.29: Doppler read AFTER sync — we never re-derive Doppler here, we
  verify the map carries it where the law put it)

The CPI trade-off (PLAN_COMPLETE p.13 / rescue guide R2): a longer CPI gives
finer Doppler resolution (ΔfD = 1/TCPI) but smears a moving target across
range bins if the per-row delay walk is significant relative to a range
bin. The documented sweep is 50 / 100 / 200 ms — the demo measures the
smearing for each and writes the trade-off numbers S8/S9 inherit.

What this module deliberately does NOT do:
- it does NOT re-sync the record (S6 owns that; we consume ``sync_record``
  output or the L0 parent directly — both already corrected).
- it does NOT classify or detect (S8 CFAR owns detection; S9 owns the
  micro-Doppler features). This module produces the MAP and the axes —
  everything downstream is a downstream decision.
- it does NOT read realism.yaml (the gate discipline inherited from S5/S6:
  only ``load_realism()`` reads that file, and only for tests).

The oracle philosophy (S2/S4/S5/S6 style): the answer key (τ, fd_hz) lives
in the record's per-row datasets — the test suite reads them to judge the
map's peak location. The MAP-FORMING code here never touches them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Physics constants (mirroring channel/geometry.py — single source would be
# ideal, but importing a heavier module for two constants is not worth the
# coupling; the value is the speed of light, used only for axis scaling).
# ---------------------------------------------------------------------------
C_MPS = 299_792_458.0  # speed of light, m/s — for range-axis scaling only


# ---------------------------------------------------------------------------
# Axis builders — the "bins → metres / hertz" conversion (rescue guide R2)
# ---------------------------------------------------------------------------

def pilot_frequencies(pilot_bins: np.ndarray, n_fft: int, scs_khz: float) -> np.ndarray:
    """Physical subcarrier frequencies at the pilot positions.

    Forwarded from ``echoeye.dsp.channel_est.pilot_frequencies`` so this
    module stays self-contained for the axis math — the convention (DC at
    n_fft/2, Δf = scs_khz·1e3 Hz) is the S3 waveform contract.
    """
    bins = np.asarray(pilot_bins, dtype=float)
    delta_f = float(scs_khz) * 1e3
    return (bins - int(n_fft) / 2.0) * delta_f


def range_axis(delay_bins: np.ndarray, n_pilots: int, pilot_spacing_hz: float,
               bistatic: bool = False, dl_m: np.ndarray | None = None) -> np.ndarray:
    """Convert delay-bin indices to physical range in METRES.

    The range axis is the IFFT of the (windowed) pilot spectrum over the
    ``n_pilots`` SRS pilot subcarriers. The pilot spacing on the S3 contract
    is comb × SCS = 2 × 30 kHz = 60 kHz (comb-2, μ=1), so each delay bin
    corresponds to:

        Δτ = 1 / (n_pilots · pilot_spacing_hz)        (the IFFT bin width)
        ΔR = (c · Δτ) / 2      (monostatic)  ·  ΔR = c · Δτ  (bistatic)

    For S-0001 (1632 pilots, 60 kHz spacing) that gives Δτ = 10.2 ns and
    ΔR ≈ 1.53 m (monostatic) — the plan's documented value.

    The S-0001 scene is bistatic (TX at [0,0,30], RX at [500,0,10]); the
    echo_gt column ``dl_m`` is the bistatic path excess (lt - rt - rr) and
    IS the natural range axis for this geometry. When ``dl_m`` is supplied
    (the record carries it), we use it directly — the rescue-guide rule
    "x: delay × c/2 (monostatic) or ΔL × c (bistatic)" — and only fall back
    to the τ-derived delay when the bistatic excess is not available.

    ``bistatic=True`` (the S-0001 default) divides by 1 instead of 2.
    """
    delay_bins = np.asarray(delay_bins, dtype=float)
    if dl_m is not None:
        # the record's bistatic path excess is the physically-correct axis
        return np.asarray(dl_m, dtype=float)
    # delay in seconds: bin_index / (n_pilots · pilot_spacing_hz)
    # (the IFFT convention — each bin spans 1/(N·Δf_pilot) of delay)
    tau_s = delay_bins / (int(n_pilots) * float(pilot_spacing_hz))
    factor = 1.0 if bistatic else 0.5
    return factor * C_MPS * tau_s


def doppler_axis(n_doppler: int, t_sec: np.ndarray) -> np.ndarray:
    """Slow-time Doppler frequencies in HERTZ.

    The slow-time grid is the record's ``t_sec`` (one snapshot per row);
    the Doppler resolution is the slow-time sample rate's reciprocal:

        Δf_D = 1 / T_CPI        where  T_CPI = n_rows · dt  (or the span)

    We compute the bin centres on the FFT-shifted slow-time axis: with N
    samples spaced by dt = median(diff(t_sec)), the FFT frequencies run
    [−N/2, +N/2) · 1/(N·dt) = [−N/2, +N/2) · Δf_D.
    """
    n = int(n_doppler)
    if n < 1:
        raise ValueError("n_doppler must be a positive integer")
    t = np.asarray(t_sec, dtype=float)
    if t.size < 2:
        # a single row has no slow-time extent — DC only
        return np.zeros(n, dtype=float)
    dt = float(np.median(np.diff(t)))
    if dt <= 0.0:
        raise ValueError("t_sec must be strictly increasing for a Doppler axis")
    dfd = 1.0 / (n * dt)              # Doppler bin width (Hz)
    # Bin centres of the *shifted* FFT: for even n the DC bin sits exactly at
    # index n//2 and the frequencies run [−N/2, +N/2−1]·Δf_D (the grid in the
    # docstring above). numpy's own shifted fftfreq is the reference for both
    # parities — a hand-rolled (i − (n−1)/2) grid puts DC halfway between bins
    # for even n and biases every readout by +Δf_D/2.
    return np.fft.fftshift(np.fft.fftfreq(n, d=dt))


def doppler_to_velocity(f_doppler_hz: np.ndarray, fc_hz: float) -> np.ndarray:
    """Convert Doppler frequency to radial velocity in m/s.

    f_D = (2·v_r) / λ  ⇒  v_r = f_D · λ / 2,  λ = c / fc.

    Useful for the dashboard's secondary axis; the canonical map uses Hz
    (the rescue-guide acceptance: "axes metres/hertz"), but S9/S10 may
    prefer m/s — provided here so the conversion lives in one place.
    """
    lam = C_MPS / float(fc_hz)
    return np.asarray(f_doppler_hz, dtype=float) * lam / 2.0


# ---------------------------------------------------------------------------
# The 2D transform — the heart of the role (plan equation, line by line)
# ---------------------------------------------------------------------------

def _next_fast_len(n: int) -> int:
    """A reasonable FFT length for the slow-time axis.

    ``np.fft.fftfreq`` needs an integer length; we use the natural row
    count (zero-padded only if explicitly requested) — the plan's law
    Δf_D = 1/T_CPI is exact on the natural grid and pad-padded FFTs
    interpolate rather than resolve. Keeping the natural count keeps the
    physics honest.
    """
    return int(n)


def apply_window_2d(Ĥ: np.ndarray, range_window: np.ndarray | None,
                    doppler_window: np.ndarray | None) -> np.ndarray:
    """Apply one window per axis to suppress transform sidelobes.

    Windows are mandatory on BOTH axes (rescue guide R7/S7 bullets —
    "جهّز windowing"): the range window controls delay sidelobes that
    would mask a weak target near a strong one, and the slow-time window
    controls Doppler sidelobes that would smear the peak across rows. We
    default to Hann (the standard radar choice — a clean mainlobe/sidelobe
    trade); the demo passes the chosen windows explicitly so the trade-off
    is documented per run.
    """
    Ĥ = np.atleast_2d(np.asarray(Ĥ, dtype=np.complex128))
    out = Ĥ.copy()
    if range_window is not None:
        w = np.asarray(range_window, dtype=float)
        if w.size != out.shape[1]:
            raise ValueError(
                f"range_window length {w.size} ≠ pilot count {out.shape[1]}")
        out = out * w[None, :]
    if doppler_window is not None:
        w = np.asarray(doppler_window, dtype=float)
        if w.size != out.shape[0]:
            raise ValueError(
                f"doppler_window length {w.size} ≠ row count {out.shape[0]}")
        out = out * w[:, None]
    return out


def hann_window(n: int) -> np.ndarray:
    """The standard radar Hann window — symmetric, unit peak.

    A pure convenience wrapper kept here so the demo and tests name ONE
    source for the window choice; passing ``np.hanning(n)`` directly is
    equivalent and the API accepts any real vector of the right length.
    """
    n = int(n)
    if n < 1:
        raise ValueError("window length must be positive")
    if n == 1:
        return np.ones(1, dtype=float)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / (n - 1))


def range_doppler_map(
    Ĥ: np.ndarray,
    t_sec: np.ndarray,
    pilot_spacing_hz: float,
    fc_hz: float,
    range_window: np.ndarray | None = None,
    doppler_window: np.ndarray | None = None,
    bistatic: bool = False,
) -> "RangeDopplerMap":
    """Build the Range–Doppler map from S6's channel estimate.

    Parameters
    ----------
    Ĥ : (n_rows, n_pilots) complex
        The parametric channel estimate from
        ``echoeye.dsp.channel_est.channel_estimate_model`` — the H(f, t)
        block the plan says S6 hands S7. (The snapshot-LS estimate works
        too, but the parametric fit passes the S6 NMSE gate by ~30 dB and
        is the documented choice for the map.)
    t_sec : (n_rows,) float
        The slow-time grid (the record's ``t_sec`` dataset). Must be
        strictly increasing — the Doppler axis is its reciprocal span.
    pilot_spacing_hz : float
        The pilot subcarrier spacing on the SRS contract = comb × SCS
        (60 kHz for comb-2 μ=1). Sets the range-axis bin width:
        ΔR = c / (2 · n_pilots · pilot_spacing_hz).
    fc_hz : float
        Carrier frequency (from ``nr_config.yaml``) — used for the
        optional Hz → m/s conversion (radial velocity).
    range_window, doppler_window : optional real vectors
        Hann by default (the radar standard); pass ``None`` for a boxcar
        (no windowing — used in tests to verify the raw peak location).
    bistatic : bool
        If True, range = c · τ (one-way excess); if False, range = c·τ/2.
        The S-0001 scene is bistatic; the record's ``dl_m`` overrides
        either choice when supplied (the physically-correct axis).

    Returns
    -------
    RangeDopplerMap
        The map + the two axes + the parameters that built it. ``.map``
        is (n_doppler, n_range) complex (the convention: range on the
        columns so a matplotlib ``imshow`` reads naturally).
    """
    Ĥ = np.atleast_2d(np.asarray(Ĥ, dtype=np.complex128))
    if Ĥ.ndim != 2:
        raise ValueError(f"Ĥ must be 2D (rows, pilots), got shape {Ĥ.shape}")
    n_rows, n_pilots = Ĥ.shape
    t = np.asarray(t_sec, dtype=float).ravel()
    if t.size != n_rows:
        raise ValueError(
            f"t_sec length {t.size} ≠ Ĥ row count {n_rows}")
    pilot_spacing_hz = float(pilot_spacing_hz)
    if pilot_spacing_hz <= 0.0:
        raise ValueError("pilot_spacing_hz must be positive")

    # 1. window both axes (the plan's "جهّز windowing" task)
    if range_window is None:
        range_window = hann_window(n_pilots)
    if doppler_window is None:
        doppler_window = hann_window(n_rows)
    Ĥ_win = apply_window_2d(Ĥ, range_window, doppler_window)

    # 2. range axis: IFFT along the pilot (subcarrier) axis. A delay τ
    #    multiplies the spectrum by e^(−j2πfτ), so the delay is recovered
    #    by the INVERSE Fourier transform of Ĥ (the +j2πkp/K exponent in
    #    the plan equation). fftshift centres delay 0 in the middle.
    range_spec = np.fft.fftshift(
        np.fft.ifft(Ĥ_win, axis=1), axes=1)
    # Delay bins of the shifted IFFT — exact for both parities (identical to
    # arange(n) − n/2 for the even n_pilots this contract ships; the old
    # hand-rolled form was half a bin off for odd n).
    delay_bins = np.fft.fftshift(np.fft.fftfreq(n_pilots, d=1.0 / n_pilots))

    # 3. Doppler axis: FFT along slow-time (the −j2πlq/L exponent).
    #    The slow-time samples are uniformly spaced (dt = median diff t_sec);
    #    fftshift centres zero Doppler in the middle row.
    rd = np.fft.fftshift(np.fft.fft(range_spec, axis=0), axes=0)

    # 4. physical axes. The range axis uses the pilot-axis sample rate
    #    (n_pilots · pilot_spacing_hz = the SRS occupied BW); the Doppler
    #    axis is the centered FFT-bin frequency in Hz.
    range_m = range_axis(delay_bins, n_pilots, pilot_spacing_hz, bistatic=bistatic)
    doppler_hz = doppler_axis(n_rows, t)

    occupied_bw_hz = float(n_pilots) * pilot_spacing_hz
    return RangeDopplerMap(
        map=rd,
        range_m=range_m,
        doppler_hz=doppler_hz,
        delay_bins=delay_bins,
        t_sec=t,
        pilot_spacing_hz=pilot_spacing_hz,
        fc_hz=float(fc_hz),
        n_rows=n_rows,
        n_pilots=n_pilots,
        range_window=range_window,
        doppler_window=doppler_window,
        bistatic=bistatic,
        occupied_bw_hz=occupied_bw_hz,
    )


@dataclass
class RangeDopplerMap:
    """The Range–Doppler map + its physical axes + provenance.

    Fields:
    - ``map``        : (n_doppler, n_range) complex — the RD image
    - ``range_m``    : (n_range,) — range-axis centres in metres
    - ``doppler_hz`` : (n_doppler,) — Doppler-axis centres in hertz
    - ``delay_bins`` : (n_range,) — the raw delay-bin indices (pre-scale)
    - ``t_sec``      : (n_rows,) — the slow-time grid (echo of the input)
    - ``pilot_spacing_hz, fc_hz`` : the numerology the map was built with
      (pilot spacing sets the range axis; fc is for Hz → m/s conversion)
    - ``occupied_bw_hz`` : the SRS occupied bandwidth (n_pilots · pilot_spacing)
    - ``n_rows, n_pilots`` : the input shape
    - ``range_window, doppler_window`` : the windows applied (for the report)
    - ``bistatic``   : whether the range axis uses one-way (True) or two-way (False)

    The map shape is (n_doppler, n_range) so that ``imshow(map, aspect='auto',
    extent=[range_m[0], range_m[-1], doppler_hz[-1], doppler_hz[0]])`` plots
    range on x and Doppler on y with the slow-time row 0 at the top — the
    conventional radar map orientation the doctor expects to see.
    """

    map: np.ndarray
    range_m: np.ndarray
    doppler_hz: np.ndarray
    delay_bins: np.ndarray
    t_sec: np.ndarray
    pilot_spacing_hz: float
    fc_hz: float
    n_rows: int
    n_pilots: int
    range_window: np.ndarray
    doppler_window: np.ndarray
    bistatic: bool
    occupied_bw_hz: float = 0.0

    @property
    def power_db(self) -> np.ndarray:
        """The map in dB — the conventional plotting quantity."""
        p = np.abs(self.map) ** 2
        p_max = float(p.max())
        if p_max <= 0.0:
            return np.full_like(p, -np.inf, dtype=float)
        return 10.0 * np.log10(p / p_max + 1e-30)

    @property
    def t_cpi_sec(self) -> float:
        """The CPI (coherent processing interval) used for the map, seconds.

        T_CPI = N · dt (NOT the span t[-1]−t[0] = (N−1)·dt). The FFT
        resolution is the reciprocal of the observation window length,
        and the observation window of N uniformly-spaced samples is N·dt,
        not (N−1)·dt — the off-by-one was a real bug: a 200-row / 1 ms
        grid reported 1/0.199 = 5.025 Hz instead of the true 5.0 Hz.
        """
        if self.t_sec.size < 2:
            return 0.0
        dt = float(np.median(np.diff(self.t_sec)))
        return float(self.t_sec.size) * dt

    @property
    def delta_range_m(self) -> float:
        """Range resolution ΔR = c / (2·B_eff) — the theoretical bound.

        The range axis is the IFFT over the pilot subcarriers, so the
        effective bandwidth B_eff is the pilot-axis sample rate, i.e. the
        SRS occupied bandwidth = N_pilots × (comb × SCS). For the S-0001
        contract that is 1632 × 60 kHz = 97.92 MHz, giving ΔR ≈ 1.53 m
        (the plan's documented value, NOT the fs-based 1.22 m).
        """
        return C_MPS / (2.0 * self.occupied_bw_hz)

    @property
    def delta_doppler_hz(self) -> float:
        """Doppler resolution Δf_D = 1 / T_CPI — the theoretical bound.

        T_CPI = N · dt (the FFT observation window), NOT (N−1)·dt — the
        off-by-one fix carried from ``t_cpi_sec``.
        """
        if self.t_cpi_sec <= 0.0:
            return float("inf")
        return 1.0 / self.t_cpi_sec

    def velocity_axis(self) -> np.ndarray:
        """Doppler axis converted to m/s (uses fc_hz and c)."""
        return doppler_to_velocity(self.doppler_hz, self.fc_hz)

    def peak(self) -> tuple[int, int, float, float, float]:
        """The brightest pixel — (i_dop, i_range, range_m, doppler_hz, power).

        The acceptance-check primitive: the brightest bin should sit on the
        target's (range, Doppler) — verified by the tests against the
        oracle τ and fd_hz. Returns the indices and the physical location
        + the peak power (linear).
        """
        p = np.abs(self.map) ** 2
        idx = int(np.argmax(p))
        i_d, i_r = np.unravel_index(idx, p.shape)
        return (i_d, int(i_r), float(self.range_m[i_r]),
                float(self.doppler_hz[i_d]), float(p[i_d, i_r]))


# ---------------------------------------------------------------------------
# Smearing measurement — the CPI trade-off (PLAN_COMPLETE p.13 / rescue guide)
# ---------------------------------------------------------------------------

def measure_smearing(
    rd_map: RangeDopplerMap,
    peak_idx: tuple[int, int] | None = None,
) -> dict:
    """Quantify how much the peak smears across range bins at the given CPI.

    The trade-off the plan names: a longer CPI resolves Doppler more finely
    but lets a moving target walk across range bins within the integration
    window, broadening the peak along range. The documented metric is the
    −3 dB width (in range bins) of the peak's range profile, plus the
    fraction of total energy inside the main lobe vs the sidelobes.

    Returns a dict the demo writes to the report — the numbers S8/S9
    inherit as the "CPI trade-off" baseline.
    """
    p = np.abs(rd_map.map) ** 2
    if peak_idx is None:
        peak_idx = rd_map.peak()[:2]
    i_d, i_r = peak_idx
    range_profile = p[i_d, :]

    # −3 dB width: count bins within 0.5·peak (a single-bin peak = 1)
    thr = 0.5 * range_profile.max()
    in_band = range_profile >= thr
    width_3db = int(np.sum(in_band))

    # energy concentration: peak bin / total range-axis energy at this Doppler
    total = float(range_profile.sum())
    peak_share = float(range_profile[i_r] / total) if total > 0 else 0.0

    return {
        "peak_range_bin": int(i_r),
        "peak_doppler_bin": int(i_d),
        "range_bin_width_3db": width_3db,
        "peak_to_total_ratio": peak_share,
        "cpi_sec": rd_map.t_cpi_sec,
        "delta_range_m": rd_map.delta_range_m,
        "delta_doppler_hz": rd_map.delta_doppler_hz,
    }


# ---------------------------------------------------------------------------
# The plan-equation forward model — for acceptance tests (oracle path)
# ---------------------------------------------------------------------------

def oracle_range_doppler(
    tau_s: np.ndarray,
    fd_hz: np.ndarray,
    alpha_mag: np.ndarray,
    alpha_phase_rad: np.ndarray,
    pilot_bins: np.ndarray,
    n_fft: int,
    scs_khz: float,
    pilot_spacing_hz: float,
    fc_hz: float,
    t_sec: np.ndarray,
    range_window: np.ndarray | None = None,
    doppler_window: np.ndarray | None = None,
    bistatic: bool = False,
    dl_m: np.ndarray | None = None,
) -> RangeDopplerMap:
    """Rebuild the RD map from the answer key — the test-side oracle.

    Mirrors ``channel_est.oracle_channel`` for the RD view: given the
    stored (τ, f_D, α, φ) the synthesizer used, build the channel block
    exactly as S4 did, then run the SAME range-Doppler transform. The
    wire-side map (built from the S6 estimate) must place its peak at the
    same (range, Doppler) as this oracle — that is the acceptance check.

    ``pilot_spacing_hz`` is the SRS pilot spacing = comb × SCS (60 kHz for
    the S-0001 contract). It is passed separately from scs_khz because the
    comb factor is what makes the occupied BW differ from the SCS-scaled
    grid; passing it explicitly keeps the contract honest.
    """
    tau = np.asarray(tau_s, dtype=float)
    fd = np.asarray(fd_hz, dtype=float)
    a_mag = np.asarray(alpha_mag, dtype=float)
    a_phase = np.asarray(alpha_phase_rad, dtype=float)
    t = np.asarray(t_sec, dtype=float)
    n_rows = tau.size
    if not (fd.size == a_mag.size == a_phase.size == t.size == n_rows):
        raise ValueError("all answer-key arrays must have the same length")

    f_p = pilot_frequencies(pilot_bins, n_fft, scs_khz)
    # Ĥ[m, p] = α_m · e^(jφ_m) · e^(−j2π·f_p·τ_m)  (the S4 synthesis law)
    # NB: the per-row Doppler is intrinsic to the carrier phase; in the
    # H(f, t) view the slow-time rotation appears as the α̂(t) complex
    # envelope carrying the fd_hz rate (e^(+j2π·f_D·t_m)). This is the
    # same model the S4 synthesizer baked into the carrier phase — the
    # oracle rebuild exposes it explicitly for the Doppler-axis check.
    alpha = a_mag[:, None] * np.exp(1j * (a_phase[:, None]
                                          + 2.0 * np.pi * fd[:, None] * t[:, None]))
    ramp = np.exp(-1j * 2.0 * np.pi * f_p[None, :] * tau[:, None])
    Ĥ_oracle = alpha * ramp

    rd = range_doppler_map(
        Ĥ_oracle, t, pilot_spacing_hz, fc_hz,
        range_window=range_window,
        doppler_window=doppler_window,
        bistatic=bistatic,
    )
    if dl_m is not None:
        # override the range axis with the physically-correct bistatic excess
        rd.range_m = np.asarray(dl_m, dtype=float)
    return rd


__all__ = (
    "C_MPS",
    "RangeDopplerMap",
    "pilot_frequencies",
    "range_axis",
    "doppler_axis",
    "doppler_to_velocity",
    "hann_window",
    "apply_window_2d",
    "range_doppler_map",
    "oracle_range_doppler",
    "measure_smearing",
)
