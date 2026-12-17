# uncutgem-ml

**An open Python library that turns a home-built [Uncut Gem](https://github.com/QuantumVillage/UncutGem)
quantum sensor into a measuring instrument you can trust, or tells you when not to.**

The Uncut Gem is Quantum Village's open-source NV-diamond magnetometer, built from
off-the-shelf parts for about $100. Today it shows a live plot with dips that move when a
magnet comes close: a great demo of a real quantum effect, but not a reliable number. This
library reads the device's raw sweeps and returns:

```
4.12 ± 0.21 mT   trust: HIGH
```

> **Status: research prototype (v0.2).** The model is trained and tested on **simulated**
> data only. The simulator is anchored to the only real Uncut Gem readouts in public:
> two sweeps Quantum Village published as plots, which we traced back into numbers.
> The serial reader follows the published firmware but hasn't been run on a physical
> device. See [What this does not show](#what-this-does-not-show).

---

## Try it in 10 minutes (no hardware needed)

```bash
pip install -e .
python scripts/demo.py      # runs every step on a simulated unit and the real sweep, saves demo_output/demo.png
```

Step-by-step guide for Mac and Windows, with the real output explained: **[docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md)**.

![demo](figures/demo.png)

## Use it

```bash
pip install -e .            # or: pip install -e ".[device]" to talk to a real Uncut Gem
```

```python
from uncutgem_ml import GemReader, Calibration, load_sweeps

reader = GemReader()                                   # bundled model
cal = Calibration.from_sweeps(load_sweeps("cal_on.csv"),   # once per unit:
                              load_sweeps("cal_off.csv"))  # a no-magnet setup run
r = reader.read(load_sweeps("on.csv"), load_sweeps("off.csv"), calibration=cal)

print(r)                    # 4.12 ± 0.21 mT   trust: HIGH
r.trust.reasons             # plain-English reasons when trust is lower
r.interference_MHz          # frequencies that look like interference, not signal
r.clean_spectrum            # the quantum signal with interference and noise removed
```

Or from the command line, with a device plugged in over USB:

```bash
uncutgem capture   --port /dev/ttyUSB0 --sweeps 200 --out cal_on.csv     # LED on, no magnet
uncutgem capture   --port /dev/ttyUSB0 --sweeps 200 --out cal_off.csv    # LED off, no magnet
uncutgem calibrate --on cal_on.csv --off cal_off.csv --out my_unit.json
uncutgem read      --on on.csv --off off.csv --cal my_unit.json
```

Quickstart notebook: [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb).

## What's inside

| Module | What it does |
|---|---|
| `io.py` | Reads the firmware's USB serial output (`LOOP` + 128 readings) or saved logs |
| `calibration.py` | **Self-calibration**: learns one unit's interference fingerprint from a 1 to 2 minute no-magnet setup run |
| `reader.py`, `model.py` | **GemReader**: a 248k-parameter 1D dilated CNN (TCN-style) that returns the field, an error bar, a cleaned spectrum, a "signal present?" probability and a per-frequency interference map |
| `reader.py` | **Trust check**: HIGH / MEDIUM / LOW / NO SIGNAL, with reasons (error bar, faint signal, interference overlapping a resonance, field near the trained range, unfamiliar data) |
| `sim.py`, `physics.py` | **Simulator** of individual units, each with its own quirks, anchored to the real published sweeps ([docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md)) |
| `classical.py` | Baselines: peak picking, and a robust 8-line physics fit (with or without calibration) |
| `adaptive.py` | **Smart sweeping** (stretch goal, simulation only) |

## Why this is needed

![real vs simulated](figures/fig1_real_vs_simulated.png)

In Quantum Village's own data, the readout has 10 to 15 mV dips **with the LED off**. That
can't be a quantum signal: it's the microwave source leaking into the photodiode amplifier.
Subtracting an LED-off sweep leaves residue up to ~10 mV, plus a ~3 mV stair pattern, about
as large as the quantum signal itself. On top of that, **every hand-built unit's
interference is different.**

## Results (all on simulated data)

Typical error is the median absolute error in field strength |B|. Training range is 0 to
11 mT. Always answering 5.5 mT, ignoring the data, gives about 2.5 mT.

| Test (300 measurements each) | Peak picking | Physics fit | Physics fit + cal. | GemNet | **GemNet + cal.** |
|---|---|---|---|---|---|
| Like the real device | 2.47 | 2.47 | 1.62 | 0.34 | **0.27** |
| Clean, lab-like data | 0.92 | **0.04** | 0.07 | 0.05 | **0.04** |
| Only 1 to 5 sweeps | 2.79 | 2.88 | 2.70 | 1.57 | **1.52** |
| Interference shape never seen in training | 2.83 | 2.41 | 1.66 | 1.60 | **1.55** |
| LED-off sweep matches much worse | 2.39 | 2.55 | 1.76 | 0.47 | **0.38** |
| Dips wider than any in training | 2.78 | 2.88 | 2.07 | 0.39 | **0.33** |
| Field above training range (11 to 13 mT) | 4.92 | 3.59 | 3.58 | 4.10 | 3.57 (all fail) |

All values are in mT.

![stress tests](figures/fig4_stress_tests.png)

### 1. Accurate readings on realistic data

On 20,000 simulated measurements, GemNet with calibration has a typical error of
**0.26 mT** (0.32 mT without calibration), and 73% of readings are within 1 mT. The
standard physics fit is at 2.5 mT, barely better than guessing, because it mistakes the
interference for signal. **On clean, lab-quality data the physics fit is just as good**
(0.04 mT). So the gap comes from this hardware's interference, not from ML being better
in general.

![sweeps needed](figures/fig3_sweeps_needed.png)

More averaging barely helps the classical fit (2.3 to 3.6 mT error at any number of sweeps;
1.2 mT with calibration at 1,000 sweeps). GemNet goes from 2.1 mT at 1 sweep to 0.43 mT at
30 and 0.18 mT at 100.

### 2. Self-calibration: every unit, not just the average one

![units](figures/fig7_self_calibration_units.png)

40 simulated units, each with its own interference, LED mismatch and diamond, each measured
6 times after one 200-sweep setup run:

| Method | Median unit | Units under 0.5 mT |
|---|---|---|
| Physics fit | 2.38 mT | 10% |
| Physics fit + calibration | 1.38 mT | 28% |
| GemNet | 0.24 mT | 60% |
| **GemNet + calibration** | **0.18 mT** | **68%** |

Calibration helps the physics fit most (it cuts its error by about a third). For GemNet
the gain is smaller (about 20%), because GemNet already learned to handle typical
interference. **Honest negative:** we expected calibration to rescue GemNet on interference
shapes it never saw. It didn't (1.60 → 1.55 mT). There, the calibrated physics fit does
as well as GemNet.

### 3. The trust check

![trust](figures/fig8_trust_check.png)

| Trust label (20,000 tests) | Share of readings | Typical error | Within 1 mT |
|---|---|---|---|
| **HIGH** | 20% | **0.07 mT** | 99.7% |
| **MEDIUM** | 36% | 0.13 mT | 96% |
| **LOW** | 30% | 1.09 mT | 47% |

* **No signal:** when a unit has no quantum signal at all (a misaligned LED, a bad diamond),
  94% of readings say so. The cost: 14% of real but very faint signals are also reported
  as "no clear signal".
* **Interference map:** 87% of the frequencies it flags really are interference, and it
  finds 84% of them.
* **Out of range:** fields above the trained range get LOW or NO SIGNAL 82% of the time,
  so the trust check catches what the error bar alone misses.
* **Weakness:** the unfamiliar-data detector rarely fires (5 to 8% of stress-test readings),
  and on interference shapes never seen in training, the error bars are too narrow (30%
  coverage instead of 68%). This is the clearest thing to fix with real data.

### 4. Honest error bars (in the training distribution)

![uncertainty](figures/fig5_uncertainty.png)

GemNet's ±1σ contains the truth 71% of the time (target 68%). The physics fit's contains
it 28 to 31% of the time: confidently wrong.

### 5. Smart sweeping (stretch goal): no gain yet

![smart](figures/fig9_smart_sweeping.png)

A simple two-stage version (half the time on a normal sweep, the rest on the frequencies
GemNet marks as most informative) was **slightly worse** than a uniform sweep at every
time budget. GemNet was trained only on evenly measured sweeps, so unevenly measured data
is unfamiliar to it. Doing this properly means training on uneven sweeps or a Bayesian
design loop, plus a firmware change. That's why it's a stretch goal.

### 6. On the real device

![real device](figures/fig6_real_device.png)

On the one real magnet measurement Quantum Village published (no calibration run exists for
that unit, and there's no true value):

| Method | Answer |
|---|---|
| GemNet | **6.0 ± 2.0 mT, trust: LOW** |
| Physics fit | 8.8 ± 0.1 mT |
| Peak picking | 6.5 mT |
| Paper's rough estimate for that magnet | "≈ 0.005-0.01 T" (5 to 10 mT) |

All three land in the paper's rough range. GemNet's LOW trust is the honest answer for one
sweep traced from a plot, with no calibration. The physics fit's ±0.1 mT isn't believable.

## What this does not show

* **Real-world accuracy.** Everything is simulated, anchored to two real sweeps from one
  unit, traced from images. Several simulator inputs are guesses with wide ranges
  ([docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md)).
* **That the serial reader works on hardware.** It follows the published firmware and
  notebook but hasn't been tested on a device.
* **That ML beats physics in general.** On clean data it doesn't (see above, and
  Homrighausen et al., *Sensors* 23, 1119 (2023), a CNN on an ESP32 + ADF4351 setup).
  CNNs for ODMR spectra already exist (also Yao et al., arXiv:2603.14728, 2026).
  Adaptive measurement is standard in big NV labs.

## What is new

* A **library for an open, community-built $100 device**, built from that device's own data.
* **Per-unit self-calibration**, aimed at the real failure mode of home-built kits.
* A **trust check** that pairs every reading with an honest label and reasons, tested
  against stress cases, including where it fails.
* **Everything open and testable**: simulator, assumptions, training, evaluation, weights,
  and 11 automated tests.

## Next steps (proposed fellowship work)

1. **Hardware and real data:** test the serial reader on several Uncut Gems. Record
   calibration runs and measurements with known fields (a magnet on a ruler plus a
   reference sensor). Publish them as an open dataset.
2. **Sim-to-real:** fine-tune on real data, measure real accuracy, and check the trust labels
   against reality. Train the unfamiliar-data detector on real interference from many units.
3. **Make it usable:** one-command calibration, classroom notebooks, documentation.
4. **Stretch:** smart sweeping with firmware support, and running the model on the ESP32.

## Reproduce

```bash
pip install -e ".[dev]"
pytest -q                                   # 11 tests
python scripts/train.py                     # ~100 min on 4 CPU cores (resumable)
python scripts/fit_trust.py                 # fits the unfamiliar-data detector
python scripts/run_classical.py 4           # classical baselines (~1.5 h; cached results included)
python scripts/evaluate.py                  # results/metrics.json + figures/
python scripts/adaptive_demo.py             # smart-sweeping demo
```

Every number in this README is in `results/metrics.json` or `results/adaptive.json`.

## Credits

The Uncut Gem hardware, firmware and the two real sweeps are Quantum Village's (Mark
Carney and Victoria Kumaran, [arXiv:2509.18329](https://arxiv.org/abs/2509.18329),
[github.com/QuantumVillage/UncutGem](https://github.com/QuantumVillage/UncutGem),
AGPL-3.0). This repo contains none of their code. It uses published parameters and the
two plot images, traced, with attribution.

Licence: MIT (this repo's code).
