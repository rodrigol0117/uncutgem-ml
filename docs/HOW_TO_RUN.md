# How to run it yourself (about 10 minutes, no hardware needed)

You don't need an Uncut Gem to try this. The demo makes a pretend device (simulated),
and also runs on the one real sweep Quantum Village published.

## 1. One-time setup

**You need Python 3.9 or newer.** To check, open a terminal (Mac: "Terminal" app;
Windows: "PowerShell") and type `python3 --version` (Windows: `py --version`).
If it's missing, install it from python.org (on Windows, tick "Add Python to PATH").

Then unzip `uncutgem-ml.zip`, and in the terminal:

**Mac / Linux**
```bash
cd ~/Downloads/uncutgem-ml          # wherever you unzipped it
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"             # downloads PyTorch etc., a few minutes the first time
```

**Intel Mac (older Macs without Apple M1/M2/M3 chips)?** PyTorch's last version for
Intel Macs (2.2) only works with numpy 1.x. The install now picks that automatically.
If you installed an earlier copy and the demo crashes with
`Could not infer dtype of numpy.float32`, run this once and try again:
```bash
pip install "numpy<2"
```

**Windows (PowerShell)**
```powershell
cd $HOME\Downloads\uncutgem-ml
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## 2. Run the demo

```bash
python scripts/demo.py
```

It takes about 30 seconds and prints the steps below, then saves a picture to
`demo_output/demo.png`.

## 3. What you'll see, and what it means

This is the real output from running it:

```
STEP 0  Load the trained model
Loaded GemNet: 248294 parameters, trained on SIMULATED data only
```
The neural network is loaded from a file inside the library.

```
STEP 1  Make a pretend Uncut Gem (SIMULATED) and measure a magnet
The device swept 128 frequencies, 2614 to 3122 MHz, 100 times with the LED on and 100 times with it off.
First 5 readings (mV), LED on : [1125.7 1126.  1126.3 1126.1 1125.7]
First 5 readings (mV), LED off: [1344.3 1344.8 1343.6 1343.7 1344. ]
The TRUE magnetic field (only known because it's simulated): 3.97 mT
```
This is exactly the kind of data the real device sends: 128 voltage readings per sweep.
Because it's simulated, we know the right answer (3.97 mT) and can check the methods.

```
STEP 2  Self-calibration: learn this unit's quirks from a no-magnet setup run
Found the no-magnet quantum signal at 2870.8 MHz (textbook value: 2870), 5.3 mV tall.
Learned this unit's interference fingerprint: up to 2.8 mV. Saved to demo_output/demo_unit.json
```
Once per device, you record a short run with no magnet nearby. The library finds the
known quantum signal at 2870 MHz (a sanity check that the physics is right), then
stores everything else as this unit's interference fingerprint.

```
STEP 3  Read the magnetic field
Standard physics fit (no ML)    : 5.69 ± 0.14 mT
GemReader, no calibration       : 3.87 ± 0.09 mT   trust: HIGH
GemReader, with calibration     : 3.98 ± 0.07 mT   trust: HIGH
True field                      : 3.97 mT
```
The standard method misses by 1.7 mT, and its "± 0.14" claims it's sure. GemReader gets
3.87 on its own and 3.98 with the calibration, almost exactly right.

```
STEP 4  The trust check: a broken unit with NO quantum signal (SIMULATED)
GemReader says: no clear quantum signal   trust: NO SIGNAL (...)
```
Instead of making up a number for a broken device, it says there's no signal.

```
STEP 5  The REAL device: Quantum Village's published sweep (traced from their plot)
GemReader says: 5.97 ± 1.98 mT   trust: LOW (error bar is 1.98 mT)
```
This is real data. The answer sits inside the paper's 5 to 10 mT estimate, but the
library honestly says LOW trust: one sweep traced from a picture, with no calibration,
isn't enough to be precise.

```
STEP 6  Quick scorecard on 40 new SIMULATED measurements
Typical error, physics fit           : 3.64 mT
Typical error, GemReader + calibration: 0.28 mT
  trust high     :  8 readings, typical error 0.06 mT
  trust medium   : 16 readings, typical error 0.07 mT
  trust low      : 11 readings, typical error 0.90 mT
  trust no signal:  5 readings, typical error 1.77 mT
```
Over 40 fresh measurements, GemReader is about 10 times more accurate here. The trust
label tracks reality: HIGH readings are very accurate, and LOW ones aren't.

## 4. The picture (`demo_output/demo.png`)

![demo](../figures/demo.png)

1. What the device sends: LED-on and LED-off sweeps.
2. The difference between them: the bumps are mostly noise and interference.
3. What GemReader finds inside: its cleaned-up signal (purple) matches the hidden true signal (dashed).
4. The answers, compared with the true value (dashed line).
5. A broken unit: just noise, correctly labelled NO SIGNAL.
6. The real Quantum Village sweep: orange marks the spots GemReader flagged as interference.

## 5. The command-line tool

The same thing without writing Python, using the demo files from step 2:

```bash
cd demo_output
uncutgem calibrate --on demo_cal_on.csv --off demo_cal_off.csv --out my_unit.json
uncutgem read --on demo_on.csv --off demo_off.csv
uncutgem read --on demo_on.csv --off demo_off.csv --cal my_unit.json
```
Real output:
```
saved my_unit.json | no-magnet signal: {'D_MHz': 2870.772, 'E_MHz': 2.917, 'fwhm_MHz': 9.268, 'height_mV': 5.3434}
3.87 ± 0.09 mT   trust: HIGH
3.98 ± 0.07 mT   trust: HIGH
```

With a real Uncut Gem plugged in over USB, `uncutgem capture --port <port> --sweeps 200 --out file.csv`
records sweeps. This part follows the published firmware but hasn't been tested on a
device yet.

## 6. More

* `pytest -q` runs the 11 automated checks (should say `11 passed`).
* `jupyter notebook notebooks/quickstart.ipynb` runs the same steps as a notebook.
* The full results and stress tests are in the README.
