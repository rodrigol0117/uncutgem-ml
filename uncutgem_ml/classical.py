"""Classical (non-ML) ways to read the field from a sweep.

On the Uncut Gem the photodiode amplifier inverts, so a dip in light is an
UPWARD bump in the (LED on - LED off) readout. Both methods look for bumps.

1. `peak_pick`: what a hobbyist would do. Subtract the LED-off baseline,
   smooth, find the bumps, and use the outermost pair: B ~ (f_hi - f_lo) / (2*gamma).
2. `physics_fit`: the strong baseline. It uses the LED-off sweep to find where
   the interference is and down-weights those points, then fits the full NV model (8 dips from the
   exact Hamiltonian, unknown field vector, strain, width, depth, plus a smooth
   background) with a robust least-squares fit from many starting points.
   It also returns an error bar from the fit's covariance.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks, medfilt, savgol_filter

from .sim import FREQS_MHZ, lorentzian
from .physics import (_FRAMES, D_ZFS_MHZ, GAMMA_MHZ_PER_MT, NV_AXES, SX, SY, SZ,
                      transition_frequencies)

X = (FREQS_MHZ - FREQS_MHZ.mean()) / 256.0


def _prep(on, off):
    d = on.astype(float) - off.astype(float)
    d = d - medfilt(d, 41)                      # remove slow background
    return d


def _robust_sigma(x):
    return 1.4826 * np.median(np.abs(x - np.median(x))) + 1e-9


def peak_pick(on, off):
    d = savgol_filter(_prep(on, off), 7, 2)
    s = _robust_sigma(np.diff(d)) / np.sqrt(2)
    pk, props = find_peaks(d, prominence=3 * s, distance=2)
    if len(pk):
        keep = props["prominences"] >= 0.3 * props["prominences"].max()
        pk = pk[keep]
    if len(pk) == 0:
        return 0.0
    f = FREQS_MHZ[pk]
    if len(pk) == 1:
        return abs(f[0] - D_ZFS_MHZ) / GAMMA_MHZ_PER_MT
    return (f.max() - f.min()) / (2 * GAMMA_MHZ_PER_MT)


_AX = np.stack([np.stack([*_FRAMES[k], NV_AXES[k]]) for k in range(4)])  # (4, 3, 3): x, y, z per axis


def _lines_fast(b, D, E):
    """Same as physics.transition_frequencies for one field, all 4 axes in one eigh call."""
    loc = _AX @ b                                     # (4, 3) field in each NV frame
    H = (D * (SZ @ SZ - (2 / 3) * np.eye(3)) + E * (SX @ SX - SY @ SY))[None] + GAMMA_MHZ_PER_MT * (
        loc[:, 0, None, None] * SX + loc[:, 1, None, None] * SY + loc[:, 2, None, None] * SZ)
    w, v = np.linalg.eigh(H)
    i0 = np.argmax(np.abs(v[:, 1, :]) ** 2, axis=1)
    e0 = w[np.arange(4), i0]
    return np.sort(np.abs(w - e0[:, None]), axis=1)[:, 1:]   # drop the zero (self) entry


def _model(p):
    bx, by, bz, D, E, fwhm, A, c0, c1, c2, w1, w2, w3, w4 = p
    lines = _lines_fast(np.array([bx, by, bz]), D, E)
    w = np.array([w1, w2, w3, w4])
    dips = (w[:, None, None] * lorentzian(FREQS_MHZ[None, None, :], lines[:, :, None], fwhm)).sum((0, 1))
    return c0 + c1 * X + c2 * X ** 2 + A * dips


def physics_fit(on, off, n_starts=8, seed=0, artifact=None, weights=None, b_guess=None):
    """Fit the full NV model. Returns (|B| estimate in mT, 1-sigma error bar in mT).

    artifact: the unit's interference pattern from a calibration run
        (Calibration.artifact_mV). If given, it is subtracted first, and the
        LED-off down-weighting below is not needed.
    weights: optional per-point weights (e.g. sqrt of readings per point).
    b_guess: optional starting guess for |B| (default: from peak picking).
    """
    rng = np.random.default_rng(seed)
    on = np.asarray(on, float); off = np.asarray(off, float)
    if artifact is not None:
        on = on - np.asarray(artifact, float)
        wt = np.ones(len(on))
    else:
        # Interference-aware: the LED-off sweep shows where the microwave pickup is.
        # Give those points almost no weight, since subtraction leaves residue there.
        o = off - np.median(off)
        bad = np.abs(o) > max(1.0, 4 * _robust_sigma(np.diff(o)) / np.sqrt(2))
        bad = bad | np.roll(bad, 1) | np.roll(bad, -1)
        wt = np.where(bad, 0.1, 1.0)
    if weights is not None:
        wt = wt * np.asarray(weights, float) / np.mean(weights)
    y = _prep(on, off)
    s = _robust_sigma(y)
    amp0 = max(y.max(), 3 * s)
    if b_guess is None:
        b_guess = peak_pick(on, off)
    lo = [-10, -10, -10, 2866, 0, 4, 0, -50, -50, -50, 0.3, 0.3, 0.3, 0.3]
    hi = [10, 10, 10, 2874, 8, 45, 10 * amp0 + 1, 50, 50, 50, 1, 1, 1, 1]
    best = None
    for i in range(n_starts):
        mag = b_guess * rng.uniform(0.6, 1.8) if i < n_starts // 2 else rng.uniform(0, 11.5)
        v = rng.normal(size=3); v = v / np.linalg.norm(v) * mag
        p0 = [*v, D_ZFS_MHZ, 2.0, 12.0, amp0 / 2, 0, 0, 0, 0.8, 0.8, 0.8, 0.8]
        p0 = np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        try:
            r = least_squares(lambda p: wt * (_model(p) - y) / s, p0, bounds=(lo, hi),
                              loss="soft_l1", f_scale=2.0, max_nfev=400)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    b = best.x[:3]
    Bmag = float(np.linalg.norm(b))
    try:
        J = best.jac
        cov = np.linalg.pinv(J.T @ J) * max(2 * best.cost / max(len(y) - len(b), 1), 1.0)
        g = b / (Bmag + 1e-9)
        err = float(np.sqrt(max(g @ cov[:3, :3] @ g, 0)))
    except Exception:
        err = np.nan
    return Bmag, err


def _fit_one(args):
    on, off, seed, kw = args
    return physics_fit(on, off, seed=seed, **kw)


def run_physics_fit(on, off, workers=4, artifact=None, weights=None, b_guess=None):
    """physics_fit over many measurements in parallel. Optional per-measurement
    artifact (n,128), weights (n,128), b_guess (n,)."""
    from multiprocessing import Pool
    jobs = []
    for i in range(len(on)):
        kw = {}
        if artifact is not None: kw["artifact"] = artifact[i]
        if weights is not None: kw["weights"] = weights[i]
        if b_guess is not None: kw["b_guess"] = float(b_guess[i])
        jobs.append((on[i], off[i], i, kw))
    with Pool(workers) as p:
        res = p.map(_fit_one, jobs, chunksize=4)
    res = np.array(res)
    return res[:, 0], res[:, 1]
