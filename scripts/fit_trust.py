"""Fit the trust check's "unfamiliar data" detector after training.

Runs the trained network on fresh in-distribution simulations (half with
calibration, half without), records its internal feature vectors, and stores
their mean, inverse covariance, and the 99th-percentile Mahalanobis distance
in the weights file. At read time, a measurement whose features sit further
away than that is flagged as unfamiliar.
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from uncutgem_ml.model import load, make_inputs, run, save  # noqa: E402
from uncutgem_ml.sim import SimConfig, simulate  # noqa: E402

W = ROOT / "uncutgem_ml" / "weights" / "gemnet.pt"


def main():
    model, _, meta = load(W)
    d = simulate(20000, replace(SimConfig(), p_no_signal=0.1), seed=950_000, calibration=True)
    X = make_inputs(d["led_on"], d["led_off"], d["cal_on"] - d["cal_off"])
    X[::2, 4:] = 0.0
    feat = run(model, X)["features"].astype(np.float64)
    fit, hold = feat[:15000], feat[15000:]
    mu = fit.mean(0)
    cov = np.cov(fit, rowvar=False) + 1e-3 * np.eye(fit.shape[1])
    prec = np.linalg.inv(cov)
    dist = lambda f: np.sqrt(np.einsum("ij,jk,ik->i", f - mu, prec, f - mu))
    thr = float(np.quantile(dist(fit), 0.99))
    print("threshold", thr, "held-out flagged", float(np.mean(dist(hold) > thr)))
    save(model, W, ood=dict(mean=mu.tolist(), precision=prec.tolist(), threshold=thr), meta=meta)


if __name__ == "__main__":
    main()
