"""Read sweeps from a real Uncut Gem.

The firmware (github.com/QuantumVillage/UncutGem, firmware/src/uncut-gem.ino)
prints "LOOP" over USB serial, then 128 lines with one ADC reading in mV each,
for 2614..3122 MHz in 4 MHz steps, and repeats. The serial settings below are
the ones in Quantum Village's own notebook.

NOTE: written against the published firmware and notebook. Not yet tested on a
physical device.
"""
from pathlib import Path

import numpy as np

N_POINTS = 128
SERIAL_SETTINGS = dict(baudrate=115200, parity="O", stopbits=2, bytesize=7, timeout=2)


def parse_serial_lines(lines):
    """Turn the firmware's text output into an array of sweeps, shape (k, 128).
    Incomplete sweeps and non-numeric lines (start-up messages) are skipped."""
    sweeps, cur = [], None
    for raw in lines:
        line = raw.decode(errors="ignore") if isinstance(raw, bytes) else raw
        line = line.strip()
        if line == "LOOP":
            if cur is not None and len(cur) == N_POINTS:
                sweeps.append(cur)
            cur = []
        elif cur is not None:
            try:
                cur.append(float(line))
            except ValueError:
                cur = None   # garbled sweep, drop it
    if cur is not None and len(cur) == N_POINTS:
        sweeps.append(cur)
    return np.array(sweeps, float).reshape(-1, N_POINTS)


def load_sweeps(path):
    """Load sweeps from a serial log (.txt/.log) or a CSV of shape (k, 128)."""
    path = Path(path)
    text = path.read_text()
    if "LOOP" in text:
        return parse_serial_lines(text.splitlines())
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    return a.reshape(-1, N_POINTS)


def save_sweeps(path, sweeps):
    np.savetxt(path, np.asarray(sweeps).reshape(-1, N_POINTS), delimiter=",", fmt="%.3f")


def capture(port, n_sweeps, settings=SERIAL_SETTINGS, progress=True):
    """Record `n_sweeps` sweeps from a connected Uncut Gem (needs `pip install pyserial`).
    Returns an array (n_sweeps, 128) in mV."""
    import serial  # optional dependency
    lines, got = [], 0
    with serial.Serial(port=port, **settings) as ser:
        started = False
        while got < n_sweeps:
            line = ser.readline()
            if not line:
                continue
            if line.strip() == b"LOOP":
                if started:
                    got += 1
                    if progress:
                        print(f"\rsweep {got}/{n_sweeps}", end="", flush=True)
                started = True
            if started:
                lines.append(line)
        # the final "LOOP" line closes the last complete sweep
    if progress:
        print()
    return parse_serial_lines(lines)[:n_sweeps]
