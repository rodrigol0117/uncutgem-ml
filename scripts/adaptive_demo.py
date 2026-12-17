"""Smart sweeping demo (STRETCH GOAL, SIMULATED).

Same total measuring time, two strategies:
  * uniform: every frequency gets the same number of readings (today's device)
  * smart: 30% of the time on a normal sweep, then GemReader says where the
    resonances are, and the other 70% goes to the most informative frequencies
Both are read by the same estimator (GemNet + calibration), so the only
difference is where the time was spent.

Result: in this simple version smart sweeping does NOT beat a uniform sweep.
GemNet was trained only on evenly measured sweeps, and unevenly measured data
is unfamiliar to it. Making this work means training on unevenly measured
sweeps (or a Bayesian design loop), plus firmware support: that's the stretch
goal, not a finished result.

python scripts/adaptive_demo.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from uncutgem_ml.adaptive import allocate  # noqa: E402
from uncutgem_ml.physics import random_unit_vectors  # noqa: E402
from uncutgem_ml.reader import GemReader  # noqa: E402
from uncutgem_ml.sim import N_POINTS, SimConfig, measure, sample_units  # noqa: E402
from scripts.evaluate import INK2, C, tag  # noqa: E402

BUDGETS = [5, 10, 30, 100]       # in "full sweeps worth" of time
N_UNITS = 400
FIRST, FLOOR = 0.5, 0.3


def main():
    cfg = SimConfig()
    reader = GemReader()
    rng = np.random.default_rng(500)
    units = sample_units(N_UNITS, cfg, seed=500)
    cal = measure(units, random_unit_vectors(N_UNITS, rng) * 0.045, np.full(N_UNITS, 200), cfg, seed=501)
    cdiff = cal["led_on"] - cal["led_off"]
    B = rng.uniform(1.0, 10.0, N_UNITS)
    bvec = random_unit_vectors(N_UNITS, rng) * B[:, None]
    T = rng.uniform(-10, 10, N_UNITS)
    out = {"uniform": {}, "smart": {}}
    for budget in BUDGETS:
        u = measure(units, bvec, np.full(N_UNITS, budget), cfg, seed=600 + budget, temp_offset_K=T)
        eu = np.abs(reader.predict(u["led_on"], u["led_off"], cdiff)["field_mT"] - B)
        k1 = max(1, int(round(FIRST * budget)))
        first = measure(units, bvec, np.full(N_UNITS, k1), cfg, seed=700 + budget, temp_offset_K=T)
        p1 = reader.predict(first["led_on"], first["led_off"], cdiff)
        counts = np.stack([k1 + allocate(p1["clean_spectrum"][i], (budget - k1) * N_POINTS, floor=FLOOR)
                           for i in range(N_UNITS)])
        s = measure(units, bvec, counts, cfg, seed=800 + budget, temp_offset_K=T)
        es = np.abs(reader.predict(s["led_on"], s["led_off"], cdiff)["field_mT"] - B)
        out["uniform"][str(budget)] = float(np.median(eu)); out["smart"][str(budget)] = float(np.median(es))
        print(budget, out["uniform"][str(budget)], out["smart"][str(budget)], flush=True)
    (ROOT / "results" / "adaptive.json").write_text(json.dumps(dict(
        median_abs_err_mT=out, budgets_in_full_sweeps=BUDGETS, n_units=N_UNITS,
        estimator="GemNet + calibration for both strategies",
        result="NEGATIVE in this simple version: smart sweeping is not better than uniform",
        note="SIMULATED. GemNet was trained only on evenly measured sweeps."), indent=1))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax[0].plot(BUDGETS, [out["uniform"][str(b)] for b in BUDGETS], marker="o", ms=7, color=C["nn"],
               label="uniform sweep (today)")
    ax[0].plot(BUDGETS, [out["smart"][str(b)] for b in BUDGETS], marker="o", ms=7, color=C["fit"],
               label="smart sweep, simple first version")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("measuring time (in full sweeps)"); ax[0].set_ylabel("typical error (mT, median)")
    ax[0].set_title("Smart sweeping, first try: no gain yet", loc="left"); ax[0].legend(loc="lower left"); tag(ax[0])
    i = int(np.argmin(np.abs(B - 5)))
    ax[1].bar(np.arange(N_POINTS) * 4 + 2614, counts[i], width=4, color=C["fit"], label="readings per frequency")
    ax[1].axhline(BUDGETS[-1], color=INK2, lw=1, ls="--")
    ax[1].text(2620, BUDGETS[-1] * 1.05, "uniform", fontsize=8, color=INK2)
    ax[1].set_xlabel("microwave frequency (MHz)"); ax[1].set_ylabel("readings")
    ax[1].set_title(f"Where the smart sweep spent its time (one unit, {B[i]:.1f} mT)", loc="left", fontsize=10)
    tag(ax[1])
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig9_smart_sweeping.png"); plt.close(fig)


if __name__ == "__main__":
    main()
