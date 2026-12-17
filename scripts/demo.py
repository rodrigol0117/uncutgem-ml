"""One-command demo of the whole library. Run:  python scripts/demo.py

It walks through every step with plain-English output and saves a picture to
demo_output/demo.png. Everything is SIMULATED except Step 5, which uses the
real sweep Quantum Village published. Takes about a minute on a laptop.
"""
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from uncutgem_ml import Calibration, FREQS_MHZ, GemReader, SimConfig, load_real, save_sweeps, simulate  # noqa: E402
from uncutgem_ml.classical import physics_fit  # noqa: E402

OUT = ROOT / "demo_output"


def say(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def main():
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    say("STEP 0  Load the trained model")
    reader = GemReader()
    print("Loaded GemNet:", sum(p.numel() for p in reader.model.parameters()), "parameters,",
          "trained on", reader.meta.get("trained_on", "?"))

    say("STEP 1  Make a pretend Uncut Gem (SIMULATED) and measure a magnet")
    d = simulate(1, replace(SimConfig(), n_sweeps=(100, 100)), seed=14, calibration=True)
    on, off, cal_on, cal_off = d["led_on"][0], d["led_off"][0], d["cal_on"][0], d["cal_off"][0]
    print(f"The device swept {len(FREQS_MHZ)} frequencies, {FREQS_MHZ[0]:.0f} to {FREQS_MHZ[-1]:.0f} MHz,"
          " 100 times with the LED on and 100 times with it off.")
    print("First 5 readings (mV), LED on :", np.round(on[:5], 1))
    print("First 5 readings (mV), LED off:", np.round(off[:5], 1))
    print(f"The TRUE magnetic field (only known because it's simulated): {d['B_mT'][0]:.2f} mT")
    for k, v in (("on", on), ("off", off), ("cal_on", cal_on), ("cal_off", cal_off)):
        save_sweeps(OUT / f"demo_{k}.csv", v[None])

    say("STEP 2  Self-calibration: learn this unit's quirks from a no-magnet setup run")
    cal = Calibration.from_sweeps(cal_on, cal_off)
    cal.save(OUT / "demo_unit.json")
    zf = cal.zero_field
    print(f"Found the no-magnet quantum signal at {zf['D_MHz']:.1f} MHz (textbook value: 2870), "
          f"{zf['height_mV']:.1f} mV tall.")
    print(f"Learned this unit's interference fingerprint: up to {np.abs(cal.artifact).max():.1f} mV. "
          "Saved to demo_output/demo_unit.json")

    say("STEP 3  Read the magnetic field")
    r0 = reader.read(on, off)
    r1 = reader.read(on, off, calibration=cal)
    fb, fe = physics_fit(on, off)
    print(f"Standard physics fit (no ML)    : {fb:.2f} ± {fe:.2f} mT")
    print(f"GemReader, no calibration       : {r0}")
    print(f"GemReader, with calibration     : {r1}")
    print(f"True field                      : {d['B_mT'][0]:.2f} mT")
    flagged = ", ".join(f"{f:.0f} MHz" for f in r1.interference_MHz)
    print("Frequencies GemReader flagged as interference:", flagged or "none in this measurement")

    say("STEP 4  The trust check: a broken unit with NO quantum signal (SIMULATED)")
    z = simulate(1, replace(SimConfig(), p_no_signal=1.0, n_sweeps=(100, 100)), seed=3)
    rz = reader.read(z["led_on"][0], z["led_off"][0])
    print("GemReader says:", rz)

    say("STEP 5  The REAL device: Quantum Village's published sweep (traced from their plot)")
    off_r, diff_r = load_real()
    rr = reader.read(diff_r + off_r, off_r)
    print("GemReader says:", rr)
    print("There is no true value for this one. The paper estimates its magnet at 5 to 10 mT.")

    say("STEP 6  Quick scorecard on 40 new SIMULATED measurements")
    t = simulate(40, SimConfig(), seed=77, calibration=True)
    nn = reader.predict(t["led_on"], t["led_off"], t["cal_on"] - t["cal_off"])
    fit = np.array([physics_fit(a, b, n_starts=4)[0] for a, b in zip(t["led_on"], t["led_off"])])
    e_nn, e_fit = np.abs(nn["field_mT"] - t["B_mT"]), np.abs(fit - t["B_mT"])
    print(f"Typical error, physics fit           : {np.median(e_fit):.2f} mT")
    print(f"Typical error, GemReader + calibration: {np.median(e_nn):.2f} mT")
    for lv in ("high", "medium", "low", "no signal"):
        m = nn["trust"] == lv
        if m.any():
            print(f"  trust {lv:9s}: {m.sum():2d} readings, typical error {np.median(e_nn[m]):.2f} mT")

    draw(d, on, off, r0, r1, fb, rz, z, diff_r, rr)
    print(f"\nDone in {time.time() - t0:.0f} s. Picture saved to demo_output/demo.png")


def draw(d, on, off, r0, r1, fb, rz, z, diff_r, rr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "font.size": 9, "axes.edgecolor": "#666666"})
    fig, ax = plt.subplots(3, 2, figsize=(14, 10))
    f = FREQS_MHZ
    ax[0, 0].plot(f, on, color="#257de0", label="LED on"); ax[0, 0].plot(f, off, color="#666666", label="LED off")
    ax[0, 0].set_title("1. What the device sends (SIMULATED unit)", loc="left"); ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_ylabel("mV")
    ax[0, 1].plot(f, on - off, color="#191919")
    for x in r1.interference_MHz:
        ax[0, 1].axvspan(x - 2, x + 2, color="#f47230", alpha=0.25, lw=0)
    ax[0, 1].set_title("2. LED on minus LED off. Orange = flagged as interference", loc="left")
    ax[1, 0].plot(f, d["clean_odmr"][0], "--", color="#666666", label="true quantum signal")
    ax[1, 0].plot(f, r1.clean_spectrum, color="#6a4ce2", label="GemReader's cleaned-up signal")
    ax[1, 0].set_title("3. What GemReader sees inside the noise", loc="left"); ax[1, 0].legend(fontsize=8)
    labels = ["physics fit", "GemReader", "GemReader\n+ calibration"]
    vals = [fb, r0.field_mT, r1.field_mT]; errs = [0, r0.sigma_mT, r1.sigma_mT]
    ax[1, 1].bar(range(3), vals, 0.55, yerr=errs, capsize=6, color=["#f47230", "#257de0", "#6a4ce2"])
    ax[1, 1].axhline(d["B_mT"][0], color="#191919", ls="--", lw=1.5)
    ax[1, 1].text(2.45, d["B_mT"][0], f" true {d['B_mT'][0]:.2f} mT", va="center", fontsize=8)
    ax[1, 1].set_xticks(range(3), labels); ax[1, 1].set_ylabel("field (mT)")
    ax[1, 1].set_title(f"4. The answers. GemReader trust: {r1.trust.level.upper()}", loc="left")
    ax[2, 0].plot(f, z["led_on"][0] - z["led_off"][0], color="#999999")
    ax[2, 0].set_title(f"5. Broken unit, no quantum signal (SIMULATED). Verdict: {rz.trust.level.upper()}", loc="left")
    ax[2, 0].set_xlabel("microwave frequency (MHz)"); ax[2, 0].set_ylabel("mV")
    ax[2, 1].plot(f, diff_r, color="#191919", label="REAL sweep (traced)")
    for x in rr.interference_MHz:
        ax[2, 1].axvspan(x - 2, x + 2, color="#f47230", alpha=0.25, lw=0)
    ax[2, 1].set_title(f"6. REAL device: {rr.field_mT:.1f} ± {rr.sigma_mT:.1f} mT, trust {rr.trust.level.upper()}",
                       loc="left")
    ax[2, 1].set_xlabel("microwave frequency (MHz)")
    fig.suptitle("uncutgem-ml demo (panels 1 to 5 SIMULATED, panel 6 REAL)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "demo.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
