"""Gate: the ACE adapter restarted mid-window continues bit for bit (state, fme stepper state, CUDA RNG).

Usage: python test_ace_restart.py CHECKPOINT H0_FILE START CO2_FILE [AEROSOL_FILES]
"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
from e3sm_fme.ace_atmosphere import X2A_FIELDS, AceAtmosphere, NoLeapTime  # noqa: E402
from e3sm_fme.prescribed import AEROSOL_DEPOSITION  # noqa: E402
from e3sm_fme.surface import A2X_FIELDS  # noqa: E402

ckpt, h0, start, co2 = sys.argv[1:5]
opts = {"checkpoint": ckpt, "initial_condition": h0, "start": start, "co2_file": co2, "seed": "3"}
if len(sys.argv) > 5:
    opts["aerosol_files"] = sys.argv[5]
NCALLS, STOP = 30, 13  # windows are 12 calls; 13 is mid-window
names = list(A2X_FIELDS) + (list(AEROSOL_DEPOSITION.values()) if len(sys.argv) > 5 else []) + ["TS", "FSDS"]


def drive(model, calls):
    """x2a: the model's own TS back as Sx_t, fractions from the IC; returns outputs per call."""
    out = []
    for c in calls:
        ts = model.ic["TS"] if model.state_hi is None else model.state_hi["TS"]
        x2a = {"Sx_t": ts.ravel().copy(), "So_t": ts.ravel().copy(), "Sf_lfrac": model.ic["LANDFRAC"].ravel(),
               "Sf_ofrac": model.ic["OCNFRAC"].ravel(), "Sf_ifrac": model.ic["ICEFRAC"].ravel()}
        o = {n: np.zeros(ts.size) for n in names}
        model.set_time(*NoLeapTime.ymd_tod(model.start_seconds + c * model.coupling_dt))
        model.infer(x2a, o)
        out.append(o)
    return out


straight = drive(AceAtmosphere(opts), range(NCALLS))
first = AceAtmosphere(opts)
part1 = drive(first, range(STOP))
path = os.path.join(tempfile.mkdtemp(), "ace.r.pt")
first.write_restart(path)
del first
second = AceAtmosphere(opts)
second.read_restart(path)
part2 = drive(second, range(STOP, NCALLS))
worst = max(float(np.abs(a[n] - b[n]).max()) for a, b in zip(straight, part1 + part2) for n in names)
print(f"restart at call {STOP} of {NCALLS} ({NCALLS // 12} ACE steps): max |restarted - straight| = {worst:.3e}")
print("PASS" if worst == 0 else "FAIL")
sys.exit(0 if worst == 0 else 1)
