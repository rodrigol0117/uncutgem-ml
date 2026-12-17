"""Fast checks of the physics, simulator, serial parser and calibration."""
from dataclasses import replace

import numpy as np

from uncutgem_ml import Calibration, SimConfig, parse_serial_lines, simulate
from uncutgem_ml.physics import NV_AXES, transition_frequencies
from uncutgem_ml.sim import FREQS_MHZ, measure, sample_units, take


def test_field_along_nv_axis_splits_by_28_MHz_per_mT():
    f = transition_frequencies(NV_AXES[0][None] * 5.0)[0, 0]
    assert abs(f[0] - (2870 - 5 * 28.025)) < 0.5 and abs(f[1] - (2870 + 5 * 28.025)) < 0.5


def test_sweep_matches_firmware():
    assert len(FREQS_MHZ) == 128 and FREQS_MHZ[0] == 2614 and FREQS_MHZ[-1] == 3122


def test_simulate_shapes_and_no_signal():
    d = simulate(50, replace(SimConfig(), p_no_signal=1.0), seed=0, calibration=True)
    assert d["led_on"].shape == (50, 128) and d["cal_off"].shape == (50, 128)
    assert d["clean_odmr"].max() == 0 and d["has_signal"].sum() == 0


def test_same_unit_keeps_its_interference():
    u = sample_units(2, seed=1)
    a = measure(take(u, [0, 0]), np.zeros((2, 3)), [500, 500], seed=2)
    b = measure(take(u, [1, 1]), np.zeros((2, 3)), [500, 500], seed=3)
    same = np.corrcoef(a["led_off"][0], a["led_off"][1])[0, 1]
    other = np.corrcoef(a["led_off"][0], b["led_off"][0])[0, 1]
    assert same > 0.9 and same > other


def test_parse_serial_lines_skips_garbage_and_partial():
    good = ["LOOP"] + [str(1300 + i) for i in range(128)]
    lines = ["Let's cook..."] + good + ["LOOP", "12", "oops"] + good + ["LOOP", "1"]
    s = parse_serial_lines(lines)
    assert s.shape == (2, 128) and s[0, 5] == 1305


def test_calibration_removes_unit_interference():
    cfg = replace(SimConfig(), n_sweeps=(300, 300), cal_sweeps=(300, 300))
    d = simulate(20, cfg, seed=5, calibration=True)
    raw, corr = [], []
    for i in range(20):
        cal = Calibration.from_sweeps(d["cal_on"][i], d["cal_off"][i])
        truth = d["clean_odmr"][i] * d["signal_mV"][i]   # the quantum part of on - off (an upward bump)
        r = (d["led_on"][i] - d["led_off"][i]) - truth
        c = cal.corrected_diff(d["led_on"][i], d["led_off"][i]) - truth
        raw.append(np.std(r - np.median(r))); corr.append(np.std(c - np.median(c)))
    assert np.median(corr) < 0.6 * np.median(raw)


def test_calibration_roundtrip(tmp_path):
    d = simulate(1, seed=2, calibration=True)
    cal = Calibration.from_sweeps(d["cal_on"][0], d["cal_off"][0])
    cal.save(tmp_path / "c.json")
    assert np.allclose(Calibration.load(tmp_path / "c.json").artifact, cal.artifact)
