"""Build the fixed SIMULATED test sets and run the classical methods on them.

Each test measurement comes with its unit's no-magnet calibration run, so every
method can be scored with and without self-calibration. The physics fit is slow
(~1 s per measurement), so results are cached in results/testsets/.

python scripts/run_classical.py [workers]
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from uncutgem_ml.calibration import Calibration  # noqa: E402
from uncutgem_ml.classical import peak_pick, run_physics_fit  # noqa: E402
from uncutgem_ml.physics import random_unit_vectors  # noqa: E402
from uncutgem_ml.sim import SimConfig, measure, sample_units, simulate, stress_configs, take  # noqa: E402

N_TEST = 300
SWEEP_GRID = [1, 3, 10, 30, 100, 300, 1000]
N_PER_SWEEP = 150
OUT = ROOT / "results" / "testsets"
N_UNITS, PER_UNIT = 40, 6


def test_sets():
    sets = {name: (cfg, 100 + i) for i, (name, cfg) in enumerate(stress_configs().items())}
    sets["no_signal"] = (replace(SimConfig(), p_no_signal=1.0), 150)
    for j, ns in enumerate(SWEEP_GRID):
        sets[f"sweeps_{ns}"] = (replace(SimConfig(), n_sweeps=(ns, ns)), 200 + j)
    return sets


def units_set(seed=300):
    """40 units, each calibrated once and then measured 6 times."""
    cfg = SimConfig()
    rng = np.random.default_rng(seed)
    units = sample_units(N_UNITS, cfg, seed=seed)
    be = random_unit_vectors(N_UNITS, rng) * rng.uniform(*cfg.earth_field_mT, N_UNITS)[:, None]
    cal = measure(units, be, np.full(N_UNITS, 200), cfg, seed=seed + 1)
    idx = np.repeat(np.arange(N_UNITS), PER_UNIT)
    u = take(units, idx)
    B = rng.uniform(*cfg.B_mT, len(idx))
    d = measure(u, random_unit_vectors(len(idx), rng) * B[:, None], np.full(len(idx), 100), cfg, seed=seed + 2)
    d["cal_on"], d["cal_off"] = cal["led_on"][idx], cal["led_off"][idx]
    d["unit"] = idx
    return d


def add_classical(d, workers):
    n = len(d["B_mT"])
    d["peak_pick"] = np.array([peak_pick(a, b) for a, b in zip(d["led_on"], d["led_off"])])
    d["fit_B"], d["fit_err"] = run_physics_fit(d["led_on"], d["led_off"], workers=workers)
    art = np.stack([Calibration.from_sweeps(d["cal_on"][i], d["cal_off"][i]).artifact for i in range(n)])
    d["cal_artifact"] = art
    d["fitcal_B"], d["fitcal_err"] = run_physics_fit(d["led_on"], d["led_off"], workers=workers, artifact=art)
    return d


def save(name, d):
    keep = {k: v for k, v in d.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(OUT / f"{name}.npz", **keep)


def main(workers=4):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = list(test_sets().items()) + [("units", None)]
    for name, spec in jobs:
        if (OUT / f"{name}.npz").exists():
            continue
        if name == "units":
            d = units_set()
        else:
            cfg, seed = spec
            n = N_PER_SWEEP if name.startswith("sweeps_") else N_TEST
            d = simulate(n, cfg, seed=seed, calibration=True)
        if name == "no_signal":     # only used to test the trust check
            save(name, d); continue
        d = add_classical(d, workers)
        save(name, d)
        e = lambda k: np.median(np.abs(d[k] - d["B_mT"]))
        print(f"{name}: fit {e('fit_B'):.3f}  fit+cal {e('fitcal_B'):.3f}  peak {e('peak_pick'):.3f}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
