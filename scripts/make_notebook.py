"""Builds notebooks/quickstart.ipynb (then: jupyter nbconvert --execute --inplace)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# uncutgem-ml quickstart\n\n"
       "How to use the library, in six steps. **Everything here is SIMULATED, except Step 6**, "
       "which uses the one real sweep Quantum Village published.\n\n"
       "Results and background: `README.md`. Setup steps: `docs/HOW_TO_RUN.md`."),
    code("import sys; sys.path.insert(0, '..')   # not needed after `pip install -e .`\n"
         "import numpy as np, matplotlib.pyplot as plt\n"
         "from uncutgem_ml import GemReader, Calibration, simulate, load_real, FREQS_MHZ, SimConfig\n"
         "from dataclasses import replace\n"
         "reader = GemReader()"),
    md("## Step 1. A simulated home-built unit\n\n"
       "`simulate(..., calibration=True)` gives a measurement with a magnet, plus that same unit's "
       "**setup run**: a sweep taken once with no magnet nearby. We know the true field, so we can "
       "check the answers."),
    code("d = simulate(1, replace(SimConfig(), n_sweeps=(100, 100)), seed=14, calibration=True)\n"
         "on, off, cal_on, cal_off = d['led_on'][0], d['led_off'][0], d['cal_on'][0], d['cal_off'][0]\n"
         "fig, ax = plt.subplots(1, 2, figsize=(13, 3.5), sharey=True)\n"
         "ax[0].plot(FREQS_MHZ, on - off); ax[0].set_title('SIMULATED measurement (LED on - LED off)')\n"
         "ax[1].plot(FREQS_MHZ, cal_on - cal_off, color='C1'); ax[1].set_title('SIMULATED setup run, no magnet')\n"
         "for a in ax: a.set_xlabel('MHz')\n"
         "ax[0].set_ylabel('mV'); plt.show()\n"
         "print('true field:', round(float(d['B_mT'][0]), 3), 'mT')"),
    md("## Step 2. Read it without calibration"),
    code("r = reader.read(on, off)\nprint(r)\nprint('reasons:', r.trust.reasons)"),
    md("## Step 3. Self-calibrate the unit, then read again\n\n"
       "`Calibration.from_sweeps` learns this unit's interference fingerprint from the setup run. "
       "You can save it to a file once (`cal.save('my_unit.json')`) and reuse it."),
    code("cal = Calibration.from_sweeps(cal_on, cal_off)\n"
         "print('no-magnet signal found:', cal.zero_field)\n"
         "r = reader.read(on, off, calibration=cal)\nprint(r)\nprint('reasons:', r.trust.reasons)"),
    md("## Step 4. What GemNet saw\n\nIt cleans up the signal and marks the frequencies it thinks are interference."),
    code("fig, ax = plt.subplots(2, 1, figsize=(13, 5), sharex=True)\n"
         "ax[0].plot(FREQS_MHZ, on - off, 'k')\n"
         "for f in r.interference_MHz: ax[0].axvspan(f - 2, f + 2, color='C1', alpha=.25)\n"
         "ax[0].set_title('SIMULATED input; orange = flagged as interference')\n"
         "ax[1].plot(FREQS_MHZ, d['clean_odmr'][0], 'k--', label='truth')\n"
         "ax[1].plot(FREQS_MHZ, r.clean_spectrum, label='GemNet cleaned signal'); ax[1].legend(); plt.show()"),
    md("## Step 5. The trust check says when *not* to believe it\n\n"
       "A unit with no quantum signal at all (for example, a misaligned LED):"),
    code("z = simulate(1, replace(SimConfig(), p_no_signal=1.0), seed=3)\n"
         "print(reader.read(z['led_on'][0], z['led_off'][0]))"),
    md("## Step 6. The real device\n\n"
       "Quantum Village's notebook shows one real sweep with a magnet (LED on minus LED off) and one "
       "LED-off sweep. We traced both from the plot images. There's **no known true value** and no setup "
       "run for that unit, so this reading is uncalibrated."),
    code("off_r, diff_r = load_real()\n"
         "r = reader.read(diff_r + off_r, off_r)\nprint(r)\nprint('reasons:', r.trust.reasons)"),
    md("## With a real Uncut Gem (untested on hardware)\n\n"
       "```bash\npip install -e '.[device]'\n"
       "uncutgem capture   --port /dev/ttyUSB0 --sweeps 200 --out cal_on.csv    # LED on, no magnet\n"
       "uncutgem capture   --port /dev/ttyUSB0 --sweeps 200 --out cal_off.csv   # LED off, no magnet\n"
       "uncutgem calibrate --on cal_on.csv --off cal_off.csv --out my_unit.json\n"
       "uncutgem capture   --port /dev/ttyUSB0 --sweeps 100 --out on.csv        # LED on, magnet\n"
       "uncutgem capture   --port /dev/ttyUSB0 --sweeps 100 --out off.csv       # LED off, magnet\n"
       "uncutgem read      --on on.csv --off off.csv --cal my_unit.json\n```"),
]
nbf.write(nb, "notebooks/quickstart.ipynb")
