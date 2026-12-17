"""GemReader: turn Uncut Gem sweeps into a field reading you can trust (or not).

    from uncutgem_ml import GemReader, Calibration
    reader = GemReader()                       # loads the bundled model
    cal = Calibration.from_sweeps(cal_on, cal_off)   # optional, once per unit
    r = reader.read(on, off, calibration=cal)
    print(r)          # 4.12 ± 0.21 mT   trust: HIGH
    r.trust.reasons   # why

The model was trained on SIMULATED data only. See README.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .model import load, make_inputs, run
from .sim import FREQS_MHZ, SimConfig

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "gemnet.pt"
TRAIN_MAX_MT = SimConfig().B_mT[1]

# trust thresholds (mT); chosen on simulated validation data, see scripts/fit_trust.py
HIGH_SIGMA = 0.3
MEDIUM_SIGMA = 1.0


@dataclass
class TrustReport:
    level: str                       # "high", "medium", "low" or "no signal"
    reasons: list = field(default_factory=list)
    signal_probability: float = float("nan")
    unfamiliarity: float = float("nan")    # 0 = looks like training data, >1 = more unusual than 99% of it

    def __str__(self):
        return f"{self.level.upper()}" + (f" ({'; '.join(self.reasons)})" if self.reasons else "")


@dataclass
class Reading:
    field_mT: float
    sigma_mT: float
    trust: TrustReport
    clean_spectrum: np.ndarray       # the quantum signal with interference and noise removed (0..1)
    interference_probability: np.ndarray   # per frequency point, 0..1
    calibrated: bool
    freqs_MHz: np.ndarray = field(default_factory=lambda: FREQS_MHZ.copy())

    @property
    def interference_MHz(self):
        """Frequencies where leftover interference was detected."""
        return self.freqs_MHz[self.interference_probability > 0.5].tolist()

    def __str__(self):
        if self.trust.level == "no signal":
            return f"no clear quantum signal   trust: {self.trust}"
        return f"{self.field_mT:.2f} ± {self.sigma_mT:.2f} mT   trust: {self.trust}"


def _as_averaged(x):
    a = np.asarray(x, float)
    return a.mean(0) if a.ndim == 2 and a.shape[0] != 1 else a.reshape(-1)


class GemReader:
    def __init__(self, weights=DEFAULT_WEIGHTS):
        self.model, self.ood, self.meta = load(weights)

    # ---- batch interface (numpy in, numpy out), used by the evaluation ----
    def predict(self, on, off, cal_diff=None):
        """on, off: (n, 128) averaged sweeps. cal_diff: (n, 128) or (128,) or None."""
        out = run(self.model, make_inputs(on, off, cal_diff))
        out["unfamiliarity"] = self._unfamiliarity(out["features"])
        out["trust"] = np.array([self._trust(out, i).level for i in range(len(out["field_mT"]))])
        return out

    # ---- one-measurement interface ----
    def read(self, on, off, calibration=None):
        """on, off: raw sweeps (k, 128) or averaged (128,), in mV, as the device reports them.
        calibration: a Calibration for this unit, or None."""
        on, off = _as_averaged(on), _as_averaged(off)
        cal = None if calibration is None else calibration.diff
        out = self.predict(on[None], off[None], None if cal is None else cal[None])
        return Reading(field_mT=float(out["field_mT"][0]), sigma_mT=float(out["sigma_mT"][0]),
                       trust=self._trust(out, 0), clean_spectrum=out["clean_spectrum"][0],
                       interference_probability=out["interference_prob"][0],
                       calibrated=calibration is not None)

    # ---- trust check ----
    def _unfamiliarity(self, feat):
        """Mahalanobis distance of the network's internal features from the
        training data, scaled so 1.0 = the 99th percentile of training data."""
        if not self.ood:
            return np.full(len(feat), np.nan)
        d = feat - np.asarray(self.ood["mean"])
        m2 = np.einsum("ij,jk,ik->i", d, np.asarray(self.ood["precision"]), d)
        return np.sqrt(m2) / self.ood["threshold"]

    def _trust(self, out, i):
        p = float(out["signal_prob"][i]); s = float(out["sigma_mT"][i]); b = float(out["field_mT"][i])
        u = float(out["unfamiliarity"][i])
        reasons = []
        if p < 0.5:
            return TrustReport("no signal", [f"no clear quantum signal found (p={p:.2f}); average more sweeps or check the LED and diamond"], p, u)
        level = 2 if s < HIGH_SIGMA else 1 if s < MEDIUM_SIGMA else 0
        if level < 2:
            reasons.append(f"error bar is {s:.2f} mT")
        if p < 0.9:
            reasons.append(f"signal is faint (p={p:.2f})"); level = min(level, 1)
        if u > 1:
            reasons.append("data looks unlike anything in training"); level = min(level, 0)
        if b > TRAIN_MAX_MT - 0.5:
            reasons.append(f"field near or above the trained range ({TRAIN_MAX_MT:.0f} mT)"); level = 0
        spec = out["clean_spectrum"][i]; ip = out["interference_prob"][i]
        overlap = (spec > 0.3) & (ip > 0.5)
        if overlap.any():
            reasons.append("interference overlaps the resonance near "
                           + ", ".join(f"{f:.0f}" for f in FREQS_MHZ[overlap][:3]) + " MHz")
            level = min(level, 1)
        return TrustReport(["low", "medium", "high"][level], reasons, p, u)
