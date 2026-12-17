"""Simulator of the Uncut Gem's raw output. EVERYTHING THIS PRODUCES IS SIMULATED.

It copies the real device wherever there is public evidence, and draws from
ranges wherever there isn't. Sources:
  [paper]    Carney & Kumaran, "Uncut Gem", arXiv:2509.18329
  [firmware] github.com/QuantumVillage/UncutGem/firmware/src
  [real]     the two real sweeps Quantum Village published as plots in
             jupyter/uncut_measure_clean.ipynb, which we traced into numbers
             (data/real_digitized/, scripts/digitize_real_plots.py)
  [physics]  textbook NV-centre physics (physics.py)
  [guess]    no public number exists. We train over a range so the model
             does not depend on one guess.

Each simulated Uncut Gem is a "unit" with its own fixed quirks (interference
pattern, LED-on/off mismatch, stair pattern, diamond properties, noise level).
Measurements of the same unit share those quirks, with a small drift between
measurements. This is what makes self-calibration testable.

How one simulated measurement is built (all in millivolts at the ESP32 ADC):

  LED off : V_off(f) = level + pickup(f)                           + noise
  LED on  : V_on(f)  = level + pickup(f) * (1 + mismatch(f))
                       + stairs(f) - fluorescence(f)                + noise

  * f: 128 frequencies, 2614..3122 MHz in 4 MHz steps                [firmware]
  * each point is the mean of 6 ADC reads (whole mV), and the user
    averages N sweeps                                                [firmware, real]
  * level ~1362 mV with the LED off                                  [real]
  * fluorescence enters with a MINUS sign: turning the LED on LOWERS
    the reading by ~165 mV (the photodiode amplifier inverts). So an
    ODMR dip in light shows up as an UPWARD bump in the readout.     [real]
  * pickup: microwave interference with the LED off. Repeating clusters
    of sharp dips every ~134 MHz. Built from the 3 real clusters.    [real]
  * mismatch: the pickup is NOT the same with the LED on, so
    subtracting the LED-off sweep leaves residue. In the real data the
    residue is small at low frequency and large (up to ~10 mV) above
    2930 MHz.                                                        [real]
  * stairs: a ~3 mV square-wave pattern, period ~50 MHz, present only
    with the LED on.                                                 [real]
  * one-sweep noise ~4 mV: the real 200-sweep average has ~0.29 mV of
    point-to-point noise, and 0.29 * sqrt(200) ~ 4.                  [real, approx]
  * dip positions from the field vector, strain and temperature       [physics]
  * dip width, depth (contrast), field direction, MW power ripple     [guess]
"""
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np

from .physics import (D_ZFS_MHZ, DD_DT_MHZ_PER_K, random_unit_vectors,
                      transition_frequencies)

N_POINTS = 128
FREQS_MHZ = 2614.0 + 4.0 * np.arange(N_POINTS)   # exactly the firmware sweep
X01 = (FREQS_MHZ - FREQS_MHZ[0]) / (FREQS_MHZ[-1] - FREQS_MHZ[0])

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_real():
    """The two REAL sweeps traced from Quantum Village's published plots:
    (LED off without magnet, LED on with magnet minus LED off), each 128 values in mV."""
    off = np.loadtxt(DATA_DIR / "led_off_no_magnet.csv", delimiter=",")[:, 1]
    diff = np.loadtxt(DATA_DIR / "led_on_magnet_minus_led_off.csv", delimiter=",")[:, 1]
    return off, diff


def _real_cluster_templates():
    """The three complete interference clusters in the real LED-off sweep,
    each 18 points long, relative to the flat level."""
    off, _ = load_real()
    v = off - np.median(off[:12])
    starts = [13, 46, 80]  # one point before each cluster begins (indices 14, 47, 81)
    t = np.stack([v[s:s + 18] for s in starts])
    t[np.abs(t) < 0.6] = 0.0          # drop the averaging noise in flat parts
    return t


CLUSTERS = _real_cluster_templates()


@dataclass
class SimConfig:
    """Ranges each simulated measurement draws its hidden settings from
    (uniform, or log-uniform where noted). Defaults = training distribution."""
    B_mT: tuple = (0.0, 11.0)             # the quantity we want to measure; paper's magnet ~5-10 mT
    temp_offset_K: tuple = (-10.0, 10.0)  # [physics] shifts D by -74 kHz/K
    strain_E_MHz: tuple = (0.0, 5.0)      # [guess] cheap diamonds are strained
    fwhm_MHz: tuple = (4.0, 20.0)         # [guess] dip width
    contrast: tuple = (0.003, 0.04)       # [guess] log-uniform; real candidate bump ~6/165 ~ 3.6%
    fluor_mV: tuple = (120.0, 220.0)      # [real] ~165 mV
    mw_ripple: tuple = (0.0, 0.3)         # [guess] microwave power not flat over the sweep
    level_mV: tuple = (1330.0, 1390.0)    # [real] ~1362 mV
    # interference [real-shaped]
    cluster_period_pts: tuple = (31, 36)  # [real] 33-34 points (~134 MHz)
    cluster_first_pt: tuple = (10, 18)    # [real] first cluster at index 14
    cluster_scale: tuple = (0.5, 1.6)
    mismatch_low: tuple = (-0.2, 0.3)     # [real] residue at the low-frequency end
    mismatch_high: tuple = (-0.2, 0.9)    # [real] residue at the high-frequency end
    stair_mV: tuple = (0.0, 4.0)          # [real] ~3 mV
    stair_period_MHz: tuple = (44.0, 64.0)  # [real] ~52 MHz
    # noise
    sweep_noise_mV: tuple = (2.5, 6.0)    # [real, approx] ~4 mV per single sweep
    n_sweeps: tuple = (5, 500)            # log-uniform; QV's notebook uses 200 and 500
    drift_frac: tuple = (0.0, 0.0015)     # [guess, bounded by real: no visible drift] slow LED brightness drift during a sweep
    synthetic_clusters: bool = False      # stress test: use made-up cluster shapes
    p_no_signal: float = 0.0              # share of units with no quantum signal (misaligned LED, bad diamond)
    quirk_drift: float = 0.05             # [guess] how much a unit's interference changes between measurements
    mismatch_drift: float = 0.03          # [guess] same, for the LED-on/off mismatch
    earth_field_mT: tuple = (0.025, 0.065)  # [physics] what a "no magnet" calibration run still sees
    cal_sweeps: tuple = (100, 300)        # sweeps in the calibration (setup) run


def _u(rng, lohi, n):
    return rng.uniform(lohi[0], lohi[1], n)


def _logu(rng, lohi, n):
    return np.exp(rng.uniform(np.log(lohi[0]), np.log(lohi[1]), n))


def lorentzian(f, f0, fwhm):
    g = fwhm / 2
    return g ** 2 / ((f - f0) ** 2 + g ** 2)


def sample_units(n, cfg: SimConfig = SimConfig(), seed=None):
    """Draw `n` simulated Uncut Gem units, each with its own fixed quirks."""
    rng = np.random.default_rng(seed)
    f = FREQS_MHZ[None, :]
    u = {}
    u["fwhm_MHz"] = _u(rng, cfg.fwhm_MHz, n)
    u["strain_E_MHz"] = _u(rng, cfg.strain_E_MHz, n)
    u["orient_weight"] = rng.uniform(0.5, 1.0, (n, 4))  # each crystal orientation couples differently
    ripple = _u(rng, cfg.mw_ripple, n)
    u["mw_gain"] = 1 + ripple[:, None] * np.sin(2 * np.pi * (f - 2614) / rng.uniform(150, 600, n)[:, None]
                                                + rng.uniform(0, 2 * np.pi, n)[:, None])
    u["has_signal"] = rng.uniform(size=n) >= cfg.p_no_signal
    u["contrast"] = _logu(rng, cfg.contrast, n) * u["has_signal"]
    u["fluor_mV"] = _u(rng, cfg.fluor_mV, n)
    u["drift_frac"] = _u(rng, cfg.drift_frac, n)
    u["pickup"] = _pickup(rng, n, cfg)
    m_lo, m_hi = _u(rng, cfg.mismatch_low, n), _u(rng, cfg.mismatch_high, n)
    u["mismatch"] = m_lo[:, None] + (m_hi - m_lo)[:, None] * X01[None, :]
    sp = _u(rng, cfg.stair_period_MHz, n)
    u["stairs"] = _u(rng, cfg.stair_mV, n)[:, None] * (
        (np.floor(((f - 2614) / sp[:, None] + rng.uniform(0, 1, n)[:, None]) * 2) % 2) - 0.5)
    u["level_mV"] = _u(rng, cfg.level_mV, n)
    u["sweep_noise_mV"] = _u(rng, cfg.sweep_noise_mV, n)
    return u


def take(units, idx):
    """Select units by index (e.g. to measure one unit several times)."""
    return {k: v[idx] for k, v in units.items()}


def measure(units, B_vec_mT, n_sweeps, cfg: SimConfig = SimConfig(), seed=None, temp_offset_K=None):
    """Simulate one averaged measurement per unit.

    B_vec_mT: (n, 3) field in the crystal frame.
    n_sweeps: (n,) sweeps averaged, or (n, 128) readings per point (for adaptive sweeping).
    Returns dict with led_on, led_off (n, 128) mV and the ground truth.
    """
    rng = np.random.default_rng(seed)
    n = len(units["fluor_mV"])
    f = FREQS_MHZ[None, :]
    B_vec_mT = np.asarray(B_vec_mT, float)
    T = _u(rng, cfg.temp_offset_K, n) if temp_offset_K is None else np.broadcast_to(temp_offset_K, (n,))
    D = D_ZFS_MHZ + DD_DT_MHZ_PER_K * T
    lines = transition_frequencies(B_vec_mT, D=D, E=units["strain_E_MHz"])   # (n, 4, 2)
    dips = np.zeros((n, N_POINTS))
    for k in range(4):
        for j in range(2):
            dips += units["orient_weight"][:, k, None] * lorentzian(
                f, lines[:, k, j, None], units["fwhm_MHz"][:, None])
    clean = dips / dips.max(axis=1, keepdims=True)
    clean = clean * units["has_signal"][:, None]

    F0 = units["fluor_mV"]
    fluor = F0[:, None] * (1 - units["contrast"][:, None] * clean * units["mw_gain"])
    walk = np.cumsum(rng.normal(size=(n, N_POINTS)), axis=1)
    walk = (walk - walk.mean(1, keepdims=True)) / (walk.std(1, keepdims=True) + 1e-9)
    fluor = fluor * (1 + units["drift_frac"][:, None] * walk)

    # the unit's quirks, drifting a little since the last measurement
    pickup = units["pickup"] * (1 + cfg.quirk_drift * rng.normal(size=(n, 1)))
    mismatch = units["mismatch"] + cfg.mismatch_drift * rng.normal(size=(n, 1))
    level = units["level_mV"][:, None] + rng.normal(0, 2.0, (n, 1))

    counts = np.asarray(n_sweeps)
    counts = counts[:, None] if counts.ndim == 1 else counts
    counts = np.maximum(np.broadcast_to(counts, (n, N_POINTS)), 1)
    sig = units["sweep_noise_mV"][:, None] / np.sqrt(counts)
    q = 1.0 / (6 * counts)   # whole-mV ADC grid divided by 6 reads x N sweeps
    off = level + pickup + rng.normal(size=(n, N_POINTS)) * sig
    residue = pickup * mismatch + units["stairs"]
    on = level + pickup + residue - fluor + rng.normal(size=(n, N_POINTS)) * sig
    on, off = np.round(on / q) * q, np.round(off / q) * q

    B = np.linalg.norm(B_vec_mT, axis=1)
    bump = F0 * units["contrast"]
    # where the leftover microwave pickup (after LED-off subtraction) is big
    # enough to be mistaken for signal
    thr = np.maximum(0.5 * bump, 0.5)[:, None]
    return dict(led_on=on.astype(np.float32), led_off=off.astype(np.float32),
                clean_odmr=clean.astype(np.float32), B_mT=B.astype(np.float32),
                B_vec_mT=B_vec_mT, lines_MHz=lines, D_MHz=D, signal_mV=bump,
                noise_mV=sig.mean(1), n_sweeps=counts.mean(1), snr=bump / sig.mean(1),
                has_signal=units["has_signal"].astype(np.float32),
                interference_mask=(np.abs(pickup * mismatch) > thr).astype(np.float32),
                residue_mV=np.abs(residue).max(1))


def simulate(n, cfg: SimConfig = SimConfig(), seed=None, calibration=False):
    """Simulate `n` measurements, each from a different random unit.

    calibration=True also simulates each unit's setup run (no magnet, so only
    Earth's field) and returns it as cal_on / cal_off.
    Returns a dict like `measure`, plus fwhm/contrast etc. for analysis.
    """
    rng = np.random.default_rng(seed)
    s = lambda: int(rng.integers(2 ** 31))
    units = sample_units(n, cfg, seed=s())
    B = _u(rng, cfg.B_mT, n)
    bvec = random_unit_vectors(n, rng) * B[:, None]
    nsw = np.round(_logu(rng, cfg.n_sweeps, n)).astype(int)
    d = measure(units, bvec, nsw, cfg, seed=s())
    if calibration:
        be = random_unit_vectors(n, rng) * _u(rng, cfg.earth_field_mT, n)[:, None]
        ncal = np.round(_logu(rng, cfg.cal_sweeps, n)).astype(int)
        c = measure(units, be, ncal, cfg, seed=s())
        d["cal_on"], d["cal_off"] = c["led_on"], c["led_off"]
    d.update(fwhm_MHz=units["fwhm_MHz"], contrast=units["contrast"],
             strain_E_MHz=units["strain_E_MHz"])
    return d


def _pickup(rng, n, cfg):
    out = np.zeros((n, N_POINTS))
    L = CLUSTERS.shape[1]
    period = rng.integers(cfg.cluster_period_pts[0], cfg.cluster_period_pts[1] + 1, n)
    first = rng.integers(cfg.cluster_first_pt[0], cfg.cluster_first_pt[1] + 1, n)
    for i in range(n):
        start = first[i]
        while start < N_POINTS:
            if cfg.synthetic_clusters:
                tmpl = _synthetic_cluster(rng, L)
            else:
                a, b = rng.choice(len(CLUSTERS), 2, replace=False)
                w = rng.uniform(0, 1)
                tmpl = w * CLUSTERS[a] + (1 - w) * CLUSTERS[b]   # blend two real clusters
            tmpl = tmpl * rng.uniform(*cfg.cluster_scale) * rng.uniform(0.85, 1.15, L)
            end = min(start + L, N_POINTS)
            out[i, start:end] += tmpl[:end - start]
            start += period[i]
    return out


def _synthetic_cluster(rng, L):
    """Made-up interference cluster (NOT based on the real shape) for stress tests."""
    t = np.zeros(L)
    for _ in range(rng.integers(2, 5)):
        c = rng.uniform(1, L - 4)
        t -= rng.uniform(4, 16) * np.exp(-0.5 * ((np.arange(L) - c) / rng.uniform(0.5, 1.5)) ** 2)
    return t


def stress_configs():
    """Named test conditions. 'in_distribution' matches training; the rest go
    deliberately outside it to find where each method breaks."""
    base = SimConfig()
    return {
        "in_distribution": base,
        "unseen_interference_shape": replace(base, synthetic_clusters=True,
                                             cluster_period_pts=(22, 28)),
        "bad_led_off_match": replace(base, mismatch_low=(0.3, 0.8), mismatch_high=(0.9, 1.5)),
        "wider_dips": replace(base, fwhm_MHz=(20.0, 35.0)),
        "stronger_field": replace(base, B_mT=(11.0, 13.0)),
        # what a well-built lab setup looks like: no interference, lots of averaging
        "clean_lab_like": replace(base, cluster_scale=(0.0, 0.0), stair_mV=(0.0, 0.0),
                                  mismatch_low=(0.0, 0.0), mismatch_high=(0.0, 0.0),
                                  mw_ripple=(0.0, 0.0), n_sweeps=(300, 1000),
                                  contrast=(0.02, 0.04)),
        "few_sweeps": replace(base, n_sweeps=(1, 5)),
    }
