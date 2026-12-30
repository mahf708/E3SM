"""Gate: ACE through the C++ Harness (embedded Python, CPL7 bindings, clock) equals the pure-Python bridge.

  python harness_gate.py prep    DIR CONFIG NCALLS   # inputs from the IC, and the bridge's own outputs
  python harness_gate.py compare DIR CONFIG          # after emulator_offline_driver CONFIG PLAN DIR NCALLS ...
"""

import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

mode, d, config = sys.argv[1], Path(sys.argv[2]), yaml.safe_load(open(sys.argv[3]))
names_in = config["input_order"]
names_out = config["output_order"]

if mode == "prep":
    from e3sm_fme.ace_atmosphere import AceAtmosphere, NoLeapTime

    ncalls = int(sys.argv[4])
    bridge = AceAtmosphere(config["emulator"]["model"]["options"])
    ic = bridge.ic
    x2a = {"Sx_t": ic["TS"].ravel(), "So_t": ic["TS"].ravel(),
           "Sf_lfrac": ic["LANDFRAC"].ravel(), "Sf_ofrac": ic["OCNFRAC"].ravel(),
           "Sf_ifrac": ic["ICEFRAC"].ravel()}
    d.mkdir(parents=True, exist_ok=True)
    for n in names_in:
        x2a[n].astype(np.float64).tofile(d / f"in_{n}.bin")
    outs = {n: np.zeros(x2a["Sx_t"].size) for n in names_out}
    for call in range(ncalls):
        bridge.set_time(*NoLeapTime.ymd_tod(bridge.start_seconds + call * bridge.coupling_dt))
        bridge.infer(x2a, outs)
    for n in names_out:
        outs[n].tofile(d / f"ref_{n}.bin")
    print(f"prep: {len(names_in)} inputs, bridge reference after {ncalls} calls ({bridge.n_steps} ACE steps)")
else:
    worst = 0.0
    for n in names_out:
        a, b = np.fromfile(d / f"out_{n}.bin"), np.fromfile(d / f"ref_{n}.bin")
        diff = float(np.abs(a - b).max())
        worst = max(worst, diff)
        print(f"  {n:12s} mean {a.mean():12.5g}  max|harness - bridge| {diff:.3e}")
    print(f"Harness vs bridge: {'PASS' if worst == 0 else 'FAIL'} (worst {worst:.3e})")
    sys.exit(0 if worst == 0 else 1)
