"""Score every method on the cached SIMULATED test sets, run the trust check and
self-calibration tests, try the real traced sweep, and draw the figures.

Run after train.py, fit_trust.py and run_classical.py:
    python scripts/evaluate.py
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from uncutgem_ml.classical import peak_pick, physics_fit  # noqa: E402
from uncutgem_ml.reader import GemReader  # noqa: E402
from uncutgem_ml.sim import FREQS_MHZ, SimConfig, load_real, simulate  # noqa: E402
from scripts.run_classical import SWEEP_GRID, test_sets  # noqa: E402

FIG = ROOT / "figures"
RES = ROOT / "results"
TS = RES / "testsets"
# categorical slots from the dataviz reference palette, fixed order
C = dict(peak="#00b894", fit="#f47230", fitcal="#f2a600", nn="#257de0", nncal="#6a4ce2")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TRUST_COL = {"high": "#1f5fae", "medium": "#5b9be6", "low": "#b9d4f5", "no signal": "#bdbdbd"}
SIM_TAG = "SIMULATED DATA"
GUESS = float(np.mean(SimConfig().B_mT))
METHODS = [("peak_pick", "peak picking", "peak"), ("fit_B", "physics fit", "fit"),
           ("fitcal_B", "physics fit + calibration", "fitcal"), ("nn_B", "GemNet", "nn"),
           ("nncal_B", "GemNet + calibration", "nncal")]
STRESS = [("clean_lab_like", "clean lab-like\ndata"), ("in_distribution", "like training"),
          ("few_sweeps", "1-5 sweeps only"), ("unseen_interference_shape", "interference shape\nnever seen"),
          ("bad_led_off_match", "LED-off sweep\nmatches badly"), ("wider_dips", "wider dips than\ntraining"),
          ("stronger_field", "field above\ntraining range\n(11-13 mT)")]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 110, "savefig.bbox": "tight"})


def tag(ax, text=SIM_TAG):
    ax.text(0.99, 0.98, text, transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color=INK2, fontweight="bold")


def metrics(true, est, sig=None):
    e = np.abs(est - true)
    m = dict(median_abs_err_mT=float(np.median(e)), rmse_mT=float(np.sqrt(np.mean(e ** 2))),
             within_0p25mT=float(np.mean(e < 0.25)), within_1mT=float(np.mean(e < 1.0)))
    if sig is not None and np.all(np.isfinite(sig)):
        m["covered_by_1sigma"] = float(np.mean(e < sig))
        m["covered_by_2sigma"] = float(np.mean(e < 2 * sig))
    return m


def add_nn(reader, d):
    for key, cal in (("nn", None), ("nncal", d["cal_on"] - d["cal_off"])):
        o = reader.predict(d["led_on"], d["led_off"], cal)
        d[f"{key}_B"], d[f"{key}_err"], d[f"{key}_spec"] = o["field_mT"], o["sigma_mT"], o["clean_spectrum"]
        d[f"{key}_trust"], d[f"{key}_sig"], d[f"{key}_unfam"] = o["trust"], o["signal_prob"], o["unfamiliarity"]
        d[f"{key}_ip"] = o["interference_prob"]
    return d


def main():
    reader = GemReader()
    data, results = {}, {}
    for name in list(test_sets()) + ["units"]:
        d = add_nn(reader, dict(np.load(TS / f"{name}.npz")))
        data[name] = d
        if name == "no_signal":
            continue
        r = dict(n=int(len(d["B_mT"])), constant_guess=metrics(d["B_mT"], np.full_like(d["B_mT"], GUESS)))
        for key, _, _ in METHODS:
            err = d.get(key.replace("_B", "_err")) if key != "peak_pick" else None
            r[key.replace("_B", "")] = metrics(d["B_mT"], d[key], err)
        for key in ("nn", "nncal"):
            r[f"{key}_trust_share"] = {lv: float(np.mean(d[f"{key}_trust"] == lv)) for lv in TRUST_COL}
            r[f"{key}_flagged_unfamiliar"] = float(np.mean(d[f"{key}_unfam"] > 1))
        results[name] = r
    ns = data["no_signal"]
    results["no_signal"] = {k: float(np.mean(ns[f"{k}_trust"] == "no signal")) for k in ("nn", "nncal")}
    results["no_signal_note"] = "share of no-signal measurements correctly reported as 'no signal'"

    # big in-distribution set: GemNet only (fast)
    big = add_nn(reader, simulate(20000, SimConfig(), seed=999, calibration=True))
    results["in_distribution_20k"] = {k: metrics(big["B_mT"], big[f"{k}_B"], big[f"{k}_err"]) for k in ("nn", "nncal")}
    results["false_no_signal_20k"] = {k: float(np.mean(big[f"{k}_trust"] == "no signal")) for k in ("nn", "nncal")}
    results["trust_levels_20k"] = trust_table(big)
    results["interference_map_20k"] = interference_score(big)
    results["real_device"] = real_device(reader)
    results["units"]["per_unit"] = per_unit(data["units"])
    (RES / "metrics.json").write_text(json.dumps(results, indent=1))

    fig_motivation()
    fig_example(data["in_distribution"])
    fig_sweeps(data)
    fig_stress(results)
    fig_uncertainty(big, data)
    fig_real(results["real_device"])
    fig_units(data["units"])
    fig_trust(data, results)
    summary(results)


def trust_table(d):
    out = {}
    has = d["has_signal"] > 0.5
    for k in ("nn", "nncal"):
        out[k] = {}
        for lv in ("high", "medium", "low"):
            m = (d[f"{k}_trust"] == lv) & has
            if m.sum():
                e = np.abs(d[f"{k}_B"] - d["B_mT"])[m]
                out[k][lv] = dict(share=float(m.sum() / has.sum()), median_abs_err_mT=float(np.median(e)),
                                  within_1mT=float(np.mean(e < 1)))
    return out


def interference_score(d):
    m = d["interference_mask"] > 0.5
    out = {}
    for k in ("nn", "nncal"):
        p = d[f"{k}_ip"] > 0.5
        out[k] = dict(precision=float((p & m).sum() / max(p.sum(), 1)),
                      recall=float((p & m).sum() / max(m.sum(), 1)))
    return out


def per_unit(d):
    units = np.unique(d["unit"])
    out = {}
    for key, _, _ in METHODS[1:]:
        per = np.array([np.median(np.abs(d[key] - d["B_mT"])[d["unit"] == u]) for u in units])
        out[key.replace("_B", "")] = dict(median_of_units=float(np.median(per)), worst_unit=float(per.max()),
                                          units_under_0p5mT=float(np.mean(per < 0.5)), per_unit=per.tolist())
    return out


def real_device(reader):
    """The one real magnet measurement Quantum Village published (traced from a plot).
    No calibration run exists for that unit, so only uncalibrated methods apply."""
    off, diff = load_real()
    on = diff + off
    r = reader.read(on, off)
    fb, fe = physics_fit(on, off, n_starts=24)
    return dict(gemnet_B_mT=r.field_mT, gemnet_sigma_mT=r.sigma_mT, gemnet_trust=r.trust.level,
                gemnet_trust_reasons=r.trust.reasons, gemnet_interference_MHz=r.interference_MHz,
                physics_fit_B_mT=fb, physics_fit_sigma_mT=fe, peak_pick_B_mT=float(peak_pick(on, off)),
                gemnet_spectrum=r.clean_spectrum.round(4).tolist(),
                note="No ground truth. The paper estimates its magnet at ~5-10 mT.")


# ---------------------------------------------------------------- figures
def fig_motivation():
    off, diff = load_real()
    sim = simulate(1, replace(SimConfig(), n_sweeps=(500, 500), sweep_noise_mV=(4.0, 4.0),
                              B_mT=(4.5, 4.5), contrast=(0.03, 0.03)), seed=7)
    fig, ax = plt.subplots(2, 2, figsize=(12, 6.2), sharex=True)
    ax[0, 0].plot(FREQS_MHZ, off, color=INK)
    ax[0, 0].set_title("Real device, LED OFF (no light, so no quantum signal)", loc="left")
    ax[1, 0].plot(FREQS_MHZ, diff, color=INK)
    ax[1, 0].set_title("Real device, LED ON with magnet  minus  LED OFF", loc="left")
    for a in ax[:, 0]:
        tag(a, "REAL (traced from Quantum Village's plot)")
    ax[0, 1].plot(FREQS_MHZ, sim["led_off"][0], color=C["nn"])
    ax[0, 1].set_title("Our simulator, LED OFF", loc="left"); tag(ax[0, 1])
    d = sim["led_on"][0] - sim["led_off"][0]
    ax[1, 1].plot(FREQS_MHZ, d, color=C["nn"], label="what the device reports")
    ax[1, 1].plot(FREQS_MHZ, sim["clean_odmr"][0] * sim["signal_mV"][0] + np.median(d), color=INK2,
                  lw=1.2, ls="--", label="the true quantum signal hidden inside")
    ax[1, 1].set_title("Our simulator, LED ON minus LED OFF", loc="left"); tag(ax[1, 1])
    ax[1, 1].legend(loc="lower left", fontsize=8)
    for a in ax.flat:
        a.set_ylabel("mV")
    for a in ax[1]:
        a.set_xlabel("microwave frequency (MHz)")
    fig.suptitle("The dips with the LED off are electrical interference, not physics. "
                 "The quantum signal is about the same size as the interference.", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig1_real_vs_simulated.png"); plt.close(fig)


def fig_example(d):
    order = np.argsort(np.abs(d["snr"] - 4))
    i = next((j for j in order if abs(d["fit_B"][j] - d["B_mT"][j]) > 1
              and abs(d["nncal_B"][j] - d["B_mT"][j]) < 0.3 and d["interference_mask"][j].sum() > 5), order[0])
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    ax[0].plot(FREQS_MHZ, d["led_on"][i] - d["led_off"][i], color=INK, lw=1.5)
    for f in FREQS_MHZ[d["nncal_ip"][i] > 0.5]:
        ax[0].axvspan(f - 2, f + 2, color=C["fit"], alpha=0.2, lw=0)
    ax[0].set_title(f"Input: one simulated measurement (LED on minus LED off), {int(d['n_sweeps'][i])} sweeps. "
                    "Shaded: where GemNet flags interference", loc="left", fontsize=10)
    ax[0].set_ylabel("mV"); tag(ax[0])
    ax[1].plot(FREQS_MHZ, d["clean_odmr"][i], color=INK2, ls="--", lw=1.5, label="true quantum signal")
    ax[1].plot(FREQS_MHZ, d["nncal_spec"][i], color=C["nncal"], label="GemNet's cleaned-up signal")
    ax[1].set_ylabel("signal (0-1)"); ax[1].set_xlabel("microwave frequency (MHz)")
    txt = (f"true field {d['B_mT'][i]:.2f} mT\n"
           f"GemNet + calibration {d['nncal_B'][i]:.2f} ± {d['nncal_err'][i]:.2f} mT (trust: {d['nncal_trust'][i]})\n"
           f"physics fit {d['fit_B'][i]:.2f} ± {d['fit_err'][i]:.2f} mT\n"
           f"peak picking {d['peak_pick'][i]:.2f} mT")
    ax[1].text(0.01, 0.95, txt, transform=ax[1].transAxes, va="top", fontsize=9, color=INK)
    ax[1].legend(loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "fig2_example.png"); plt.close(fig)


def fig_sweeps(data):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for key, lab, c in METHODS:
        med = [np.median(np.abs(data[f"sweeps_{s}"][key] - data[f"sweeps_{s}"]["B_mT"])) for s in SWEEP_GRID]
        ax.plot(SWEEP_GRID, med, marker="o", ms=7, color=C[c], label=lab)
    g = np.median(np.abs(GUESS - data["sweeps_100"]["B_mT"]))
    ax.axhline(g, color=INK2, lw=1, ls="--")
    ax.text(1.1, g * 1.08, "always guessing 5.5 mT (no information)", fontsize=8, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("number of sweeps averaged (more sweeps = longer measurement)")
    ax.set_ylabel("typical error in |B| (mT, median)")
    ax.set_title("How many sweeps does each method need?", loc="left")
    ax.legend(loc="lower left", fontsize=9); tag(ax)
    fig.tight_layout(); fig.savefig(FIG / "fig3_sweeps_needed.png"); plt.close(fig)


def fig_stress(res):
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(STRESS)); w = 0.16
    for k, (key, lab, c) in enumerate(METHODS):
        v = [res[s][key.replace("_B", "")]["median_abs_err_mT"] for s, _ in STRESS]
        ax.bar(x + (k - 2) * w, v, w - 0.02, color=C[c], label=lab)
    g = [res[s]["constant_guess"]["median_abs_err_mT"] for s, _ in STRESS]
    ax.scatter(x, g, marker="_", s=1500, color=INK2, zorder=3, label="always guessing 5.5 mT")
    ax.set_yscale("log"); ax.set_ylim(top=60)
    ax.set_xticks(x, [l for _, l in STRESS])
    ax.set_ylabel("typical error in |B| (mT, median)")
    ax.set_title("Stress tests: where does each method break?", loc="left")
    ax.legend(loc="upper left", ncol=6, fontsize=9, markerscale=0.4); tag(ax); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "fig4_stress_tests.png"); plt.close(fig)


def fig_uncertainty(big, data):
    fig, ax = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw=dict(width_ratios=[1, 1.7]))
    lims = []
    has = big["has_signal"] > 0.5
    for k, lab in (("nn", "GemNet"), ("nncal", "GemNet + calibration")):
        mu, sg, tr = big[f"{k}_B"][has], big[f"{k}_err"][has], big["B_mT"][has]
        err = np.abs(mu - tr)
        bins = np.quantile(sg, np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(sg, bins) - 1, 0, 9)
        pred = [np.median(sg[idx == b]) for b in range(10)]
        actual = [np.sqrt(np.mean(err[idx == b] ** 2)) for b in range(10)]
        ax[0].plot(pred, actual, marker="o", ms=7, color=C[k], label=lab)
        lims += pred + actual
    lim = [min(lims) * 0.8, max(lims) * 1.2]
    ax[0].plot(lim, lim, color=INK2, lw=1, ls="--", label="perfectly honest")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("error bar GemNet reports (mT)"); ax[0].set_ylabel("actual error (mT, RMS)")
    ax[0].set_title("Are the error bars honest? (20,000 tests)", loc="left")
    ax[0].legend(loc="upper left"); tag(ax[0])
    names = [s for s, _ in STRESS]
    x = np.arange(len(names)); w = 0.26
    for j, (key, lab, c) in enumerate([("fit", "physics fit", "fit"), ("nn", "GemNet", "nn"),
                                        ("nncal", "GemNet + calibration", "nncal")]):
        cov = [np.mean(np.abs(data[s][f"{key}_B"] - data[s]["B_mT"]) < data[s][f"{key}_err"]) for s in names]
        ax[1].bar(x + (j - 1) * w, cov, w - 0.03, color=C[c], label=lab)
    ax[1].axhline(0.683, color=INK2, lw=1, ls="--")
    ax[1].text(len(names) - 0.5, 0.70, "68% = honest 1-sigma", ha="right", fontsize=8, color=INK2)
    ax[1].set_xticks(x, [l for _, l in STRESS], fontsize=8); ax[1].set_ylim(0, 1.1)
    ax[1].set_ylabel("share of answers inside their own error bar")
    ax[1].set_title("Error-bar honesty under stress", loc="left")
    ax[1].legend(loc="upper right", ncol=3, fontsize=9); ax[1].grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "fig5_uncertainty.png"); plt.close(fig)


def fig_real(real):
    off, diff = load_real()
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    ax[0].plot(FREQS_MHZ, diff, color=INK, lw=1.5)
    for f in real["gemnet_interference_MHz"]:
        ax[0].axvspan(f - 2, f + 2, color=C["fit"], alpha=0.2, lw=0)
    ax[0].set_title("Real Uncut Gem measurement with a magnet (LED on minus LED off). "
                    "Shaded: flagged as interference", loc="left", fontsize=10)
    ax[0].set_ylabel("mV"); tag(ax[0], "REAL (traced from Quantum Village's plot)")
    ax[1].plot(FREQS_MHZ, real["gemnet_spectrum"], color=C["nn"], label="GemNet's cleaned-up signal")
    ax[1].set_ylabel("signal (0-1)"); ax[1].set_xlabel("microwave frequency (MHz)")
    ax[1].text(0.01, 0.95,
               f"GemNet: {real['gemnet_B_mT']:.2f} ± {real['gemnet_sigma_mT']:.2f} mT, trust: {real['gemnet_trust']}\n"
               f"physics fit: {real['physics_fit_B_mT']:.2f} ± {real['physics_fit_sigma_mT']:.2f} mT\n"
               f"peak picking: {real['peak_pick_B_mT']:.2f} mT\n"
               "No true value is known. No calibration run exists for this unit.",
               transform=ax[1].transAxes, va="top", fontsize=9, color=INK)
    ax[1].legend(loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "fig6_real_device.png"); plt.close(fig)


def fig_units(d):
    """Per-unit error: does self-calibration make every home-built unit trustworthy?"""
    units = np.unique(d["unit"])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for j, (key, lab, c) in enumerate(METHODS[1:]):
        per = np.array([np.median(np.abs(d[key] - d["B_mT"])[d["unit"] == u]) for u in units])
        jitter = np.random.default_rng(j).uniform(-0.18, 0.18, len(per))
        ax.scatter(np.full(len(per), j) + jitter, per, s=36, color=C[c], edgecolor="white", lw=1, zorder=3)
        ax.plot([j - 0.3, j + 0.3], [np.median(per)] * 2, color=INK, lw=2, zorder=4)
    ax.set_yscale("log")
    ax.set_xticks(range(4), [m[1] for m in METHODS[1:]])
    ax.set_ylabel("typical error for that unit\n(mT, median of 6 readings)")
    ax.set_title("40 simulated home-built units, each with its own quirks. One dot = one unit, "
                 "black bar = median.", loc="left", fontsize=10)
    tag(ax); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "fig7_self_calibration_units.png"); plt.close(fig)


def fig_trust(data, res):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1, 1.8]))
    t = res["trust_levels_20k"]["nncal"]
    lv = [l for l in ("high", "medium", "low") if l in t]
    ax[0].bar(range(len(lv)), [t[l]["median_abs_err_mT"] for l in lv], 0.6, color=[TRUST_COL[l] for l in lv])
    for i, l in enumerate(lv):
        ax[0].text(i, t[l]["median_abs_err_mT"] * 1.12, f"{t[l]['share']:.0%} of readings",
                   ha="center", fontsize=8, color=INK)
    ax[0].set_xticks(range(len(lv)), [f"trust: {l}" for l in lv]); ax[0].set_yscale("log")
    ax[0].set_ylim(top=max(t[l]["median_abs_err_mT"] for l in lv) * 4)
    ax[0].set_ylabel("typical error (mT, median)")
    ax[0].set_title("Does the trust label mean something?\n(GemNet + calibration, 20,000 tests)", loc="left")
    tag(ax[0]); ax[0].grid(axis="x", visible=False)
    names = [s for s, _ in STRESS] + ["no_signal"]
    labels = [l for _, l in STRESS] + ["no quantum\nsignal at all"]
    bottom = np.zeros(len(names))
    for l in ("high", "medium", "low", "no signal"):
        v = np.array([np.mean(data[s]["nncal_trust"] == l) for s in names])
        ax[1].bar(range(len(names)), v, 0.7, bottom=bottom, color=TRUST_COL[l], label=l, edgecolor="white", lw=1.5)
        bottom += v
    ax[1].set_xticks(range(len(names)), labels, fontsize=8); ax[1].set_ylim(0, 1.15)
    ax[1].set_ylabel("share of readings"); ax[1].legend(ncol=4, loc="upper left", fontsize=9)
    ax[1].set_title("Which trust label does each test get?", loc="left")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "fig8_trust_check.png"); plt.close(fig)


def summary(res):
    for s, _ in STRESS:
        r = res[s]
        print(f"{s:28s} " + " | ".join(f"{k} {r[k]['median_abs_err_mT']:.2f}" for k in
                                       ("peak_pick", "fit", "fitcal", "nn", "nncal"))
              + f" | trust(nncal) {r['nncal_trust_share']} unfam {r['nncal_flagged_unfamiliar']:.2f}")
    print("20k:", json.dumps(res["in_distribution_20k"]))
    print("units:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'per_unit'}
                                for k, v in res["units"]["per_unit"].items()}))
    print("trust 20k:", json.dumps(res["trust_levels_20k"]))
    print("no signal:", res["no_signal"], "false no-signal:", res["false_no_signal_20k"])
    print("interference:", res["interference_map_20k"])
    print("real:", {k: v for k, v in res["real_device"].items() if k != "gemnet_spectrum"})


if __name__ == "__main__":
    main()
