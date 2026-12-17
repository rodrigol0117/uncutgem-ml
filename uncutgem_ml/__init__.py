"""uncutgem_ml: an open library that turns a home-built Uncut Gem quantum
sensor into a measuring instrument you can trust.

    from uncutgem_ml import GemReader, Calibration, load_sweeps
    reader = GemReader()
    cal = Calibration.from_sweeps(load_sweeps("cal_on.csv"), load_sweeps("cal_off.csv"))
    print(reader.read(load_sweeps("on.csv"), load_sweeps("off.csv"), calibration=cal))

The bundled model was trained on SIMULATED data only. See the README.
"""
from .calibration import Calibration
from .io import capture, load_sweeps, parse_serial_lines, save_sweeps
from .reader import GemReader, Reading, TrustReport
from .sim import FREQS_MHZ, SimConfig, load_real, measure, sample_units, simulate

__version__ = "0.2.0"
__all__ = ["GemReader", "Reading", "TrustReport", "Calibration", "simulate", "sample_units",
           "measure", "SimConfig", "FREQS_MHZ", "load_real", "load_sweeps", "save_sweeps",
           "parse_serial_lines", "capture"]
