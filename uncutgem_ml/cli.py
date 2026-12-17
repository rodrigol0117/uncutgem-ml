"""Command-line tool.

  uncutgem capture   --port /dev/ttyUSB0 --sweeps 200 --out on.csv
  uncutgem calibrate --on cal_on.csv --off cal_off.csv --out my_unit.json
  uncutgem read      --on on.csv --off off.csv [--cal my_unit.json]

Files can be CSVs of raw sweeps (one sweep of 128 values per line) or raw
serial logs from the device.
"""
import argparse
import json


def main(argv=None):
    ap = argparse.ArgumentParser(prog="uncutgem", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture", help="record sweeps from a connected device")
    c.add_argument("--port", required=True); c.add_argument("--sweeps", type=int, default=200)
    c.add_argument("--out", required=True)
    k = sub.add_parser("calibrate", help="build a unit calibration from a no-magnet setup run")
    k.add_argument("--on", required=True); k.add_argument("--off", required=True)
    k.add_argument("--out", required=True)
    r = sub.add_parser("read", help="read the magnetic field")
    r.add_argument("--on", required=True); r.add_argument("--off", required=True)
    r.add_argument("--cal"); r.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    from .io import capture, load_sweeps, save_sweeps
    if a.cmd == "capture":
        input("Set the LED as needed, press RESET on the device, then press Enter...")
        save_sweeps(a.out, capture(a.port, a.sweeps))
        print("saved", a.out)
    elif a.cmd == "calibrate":
        from .calibration import Calibration
        cal = Calibration.from_sweeps(load_sweeps(a.on), load_sweeps(a.off))
        cal.save(a.out)
        print("saved", a.out, "| no-magnet signal:", cal.zero_field)
    elif a.cmd == "read":
        from .calibration import Calibration
        from .reader import GemReader
        cal = Calibration.load(a.cal) if a.cal else None
        res = GemReader().read(load_sweeps(a.on), load_sweeps(a.off), calibration=cal)
        if a.json:
            print(json.dumps(dict(field_mT=res.field_mT, sigma_mT=res.sigma_mT, trust=res.trust.level,
                                  reasons=res.trust.reasons, interference_MHz=res.interference_MHz,
                                  calibrated=res.calibrated)))
        else:
            print(res)
            if res.interference_MHz:
                print("interference detected near:", ", ".join(f"{f:.0f}" for f in res.interference_MHz), "MHz")


if __name__ == "__main__":
    main()
