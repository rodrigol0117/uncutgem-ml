"""Self-calibration: learn one unit's quirks from a short setup run.

Every hand-built Uncut Gem has its own electrical interference (microwave
pickup into the photodiode amplifier), its own LED-on/LED-off mismatch and its
own stair pattern. LED-off subtraction does not remove these. But they stay
roughly fixed for a given unit, so they can be measured once.

The setup run: keep magnets away (Earth's field, ~0.05 mT, is negligible
here), record LED-on and LED-off sweeps as usual (100 to 300 sweeps, one to two
minutes). With no magnet, the quantum signal is just a known pair of bumps
near 2870 MHz. We fit those bumps away, and what's left is the unit's
interference fingerprint (`artifact_mV`).

Using it:
  * GemReader gets the raw calibration sweep as an extra input (the network was
    trained to use it).
  * The classical physics fit subtracts `artifact_mV` before fitting.

Simulated tests show this is the biggest single improvement in the library,
and it also covers interference shapes the network never saw in training (see
the README). It has not been tested on real hardware yet.
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .sim import FREQS_MHZ, lorentzian


def _avg(sweeps):
    a = np.asarray(sweeps, float)
    if a.ndim == 2:
        return a.mean(0), a.shape[0], float(np.median(a.std(0, ddof=1)) / np.sqrt(a.shape[0])) if a.shape[0] > 1 else np.nan
    return a, None, np.nan


@dataclass
class Calibration:
    diff_mV: list                       # raw (LED on - LED off), averaged, 128 values
    artifact_mV: list                   # the unit's interference fingerprint, 128 values
    zero_field: dict = field(default_factory=dict)   # fitted D, E, width and height of the no-magnet signal
    n_sweeps: int = 0
    noise_mV: float = float("nan")      # per-point noise of the averaged calibration
    note: str = ""

    @classmethod
    def from_sweeps(cls, cal_on, cal_off, n_sweeps=None, note=""):
        """Build a calibration from a no-magnet setup run.

        cal_on, cal_off: either raw sweeps (k, 128) or already-averaged (128,).
        """
        on, k1, n1 = _avg(cal_on)
        off, k2, n2 = _avg(cal_off)
        diff = on - off
        y = diff - np.median(diff)
        zf, fitted = _fit_zero_field(y)
        artifact = y - fitted
        return cls(diff_mV=diff.round(4).tolist(), artifact_mV=artifact.round(4).tolist(),
                   zero_field=zf, n_sweeps=int(n_sweeps or k1 or 0),
                   noise_mV=float(np.nanmean([n1, n2])) if not (np.isnan(n1) and np.isnan(n2)) else float("nan"),
                   note=note)

    @property
    def diff(self):
        return np.asarray(self.diff_mV, float)

    @property
    def artifact(self):
        return np.asarray(self.artifact_mV, float)

    def corrected_diff(self, on, off):
        """(LED on - LED off) with this unit's interference fingerprint removed."""
        d = np.asarray(on, float) - np.asarray(off, float)
        return d - self.artifact

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


def _fit_zero_field(y):
    """Fit the no-magnet quantum signal: two bumps at D +/- E, plus an offset.
    Uses a robust loss so the interference doesn't drag the fit."""
    f = FREQS_MHZ

    def model(p):
        D, E, w, A, c = p
        return c + A * (lorentzian(f, D - E, w) + lorentzian(f, D + E, w))

    best = None
    for w0 in (6.0, 12.0, 20.0):
        p0 = [2870.0, 2.0, w0, max(y.max(), 0.1), 0.0]
        r = least_squares(lambda p: model(p) - y, p0,
                          bounds=([2862, 0, 3, 0, -20], [2878, 10, 40, 50, 20]),
                          loss="soft_l1", f_scale=0.5)
        if best is None or r.cost < best.cost:
            best = r
    D, E, w, A, c = best.x
    zf = dict(D_MHz=round(float(D), 3), E_MHz=round(float(E), 3), fwhm_MHz=round(float(w), 3),
              height_mV=round(float(A), 4))
    return zf, model(best.x) - c
