"""Trace the two real Uncut Gem sweeps published as plot images in Quantum
Village's notebook (jupyter/uncut_measure_clean.ipynb in
github.com/QuantumVillage/UncutGem) back into 128 numbers each.

These are the only real device readouts we found in public. Tracing a PNG is
approximate: expect about +/-0.2 mV error per point.

Usage: python scripts/digitize_real_plots.py uncutgem_ml/data/real_led_off.png uncutgem_ml/data/real_led_on_magnet_minus_off.png uncutgem_ml/data
"""
import sys
import numpy as np
import matplotlib.image as mpimg

FREQS = 2614 + 4 * np.arange(128)


def digitize(path, y_top_label, y_step):
    rgb = mpimg.imread(path)[..., :3]
    blue = np.all(np.abs(rgb - np.array([0x1f, 0x77, 0xb4]) / 255) < 0.12, axis=-1)
    gray = (np.ptp(rgb, axis=-1) < 0.02) & (rgb[..., 0] > 0.6) & (rgb[..., 0] < 0.8)
    rows = np.nonzero(gray.sum(1) > 0.15 * gray.shape[1])[0]
    cols = np.nonzero(gray.sum(0) > 0.3 * gray.shape[0])[0]
    # gridlines: x every 100 MHz from 2600, y every y_step from y_top_label down
    a, b = np.polyfit(2600 + 100 * np.arange(len(cols)), cols, 1)
    xpx = a * FREQS + b
    yval = lambda py: y_top_label - y_step * (py - rows[0]) / np.mean(np.diff(rows))
    med = np.empty(128); lo = np.empty(128); hi = np.empty(128)
    for i, x in enumerate(np.round(xpx).astype(int)):
        ys = np.nonzero(blue[:, x:x + 1].any(1))[0]
        if len(ys) == 0:  # rounding put us just past the line's end
            ys = np.nonzero(blue[:, x - 1:x].any(1))[0]
        med[i], lo[i], hi[i] = np.median(ys), ys.max(), ys.min()
    out = med.copy()
    lw = 1.5  # half line width in px
    for i in range(1, 127):
        if med[i] > med[i - 1] and med[i] > med[i + 1]:
            out[i] = lo[i] - lw           # local minimum in value -> lowest pixel
        elif med[i] < med[i - 1] and med[i] < med[i + 1]:
            out[i] = hi[i] + lw
    return yval(out)


if __name__ == "__main__":
    off_png, diff_png, out = sys.argv[1:4]
    off = digitize(off_png, 1362.5, 2.5)
    diff = digitize(diff_png, -157.5, 2.5)
    np.savetxt(f"{out}/led_off_no_magnet.csv", np.c_[FREQS, off], delimiter=",",
               header="freq_MHz,mV  (REAL device, traced from published plot, ~+/-0.2 mV)", fmt="%.2f")
    np.savetxt(f"{out}/led_on_magnet_minus_led_off.csv", np.c_[FREQS, diff], delimiter=",",
               header="freq_MHz,mV  (REAL device, traced from published plot, ~+/-0.2 mV)", fmt="%.2f")
    print("saved")
