"""Checks that need the bundled model weights."""
from dataclasses import replace

import numpy as np
import pytest

from uncutgem_ml import Calibration, GemReader, SimConfig, simulate
from uncutgem_ml.cli import main as cli
from uncutgem_ml.io import save_sweeps
from uncutgem_ml.reader import DEFAULT_WEIGHTS

pytestmark = pytest.mark.skipif(not DEFAULT_WEIGHTS.exists(), reason="no model weights")


@pytest.fixture(scope="module")
def reader():
    return GemReader()


def test_read_returns_reading_with_trust(reader):
    d = simulate(1, replace(SimConfig(), n_sweeps=(300, 300), contrast=(0.03, 0.04)), seed=11, calibration=True)
    cal = Calibration.from_sweeps(d["cal_on"][0], d["cal_off"][0])
    r = reader.read(d["led_on"][0], d["led_off"][0], calibration=cal)
    assert np.isfinite(r.field_mT) and r.sigma_mT > 0 and r.calibrated
    assert r.trust.level in {"high", "medium", "low", "no signal"}
    assert abs(r.field_mT - d["B_mT"][0]) < max(4 * r.sigma_mT, 0.5)
    assert "mT" in str(r)


def test_raw_sweeps_are_averaged(reader):
    d = simulate(1, seed=3)
    on = np.repeat(d["led_on"], 5, axis=0); off = np.repeat(d["led_off"], 5, axis=0)
    a = reader.read(on, off); b = reader.read(d["led_on"][0], d["led_off"][0])
    assert abs(a.field_mT - b.field_mT) < 1e-4


def test_no_signal_is_reported(reader):
    d = simulate(200, replace(SimConfig(), p_no_signal=1.0), seed=4)
    o = reader.predict(d["led_on"], d["led_off"])
    assert np.mean(o["trust"] == "no signal") > 0.8


def test_cli_calibrate_and_read(tmp_path, capsys):
    d = simulate(1, seed=8, calibration=True)
    for k in ("led_on", "led_off", "cal_on", "cal_off"):
        save_sweeps(tmp_path / f"{k}.csv", d[k])
    cli(["calibrate", "--on", str(tmp_path / "cal_on.csv"), "--off", str(tmp_path / "cal_off.csv"),
         "--out", str(tmp_path / "unit.json")])
    cli(["read", "--on", str(tmp_path / "led_on.csv"), "--off", str(tmp_path / "led_off.csv"),
         "--cal", str(tmp_path / "unit.json"), "--json"])
    assert '"field_mT"' in capsys.readouterr().out
