"""The sea-ice surface port against EICE's Fortran (the prototype's reference cases) and its stated properties.

Run: python test_sea_ice.py   (numpy only)
"""

import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
from e3sm_fme import sea_ice as si  # noqa: E402

# (z, u, v, ptem, shum, dens, tbot), ts, then EICE's sen, lat, lwup, evap, taux, tauy, tref, qref
FORTRAN = [
    ((10.0, 5.0, 2.0, 265.3, 1.5e-3, 1.33, 265.0), 250.0,
     (2.0655199184313588E+001, 3.3012078182785944E+000, -2.2149900074218749E+002, 1.1645704371815692E-006,
      6.7154821767603937E-003, 2.6861928707041572E-003, 2.5624215157852421E+002, 1.1391708492200234E-003)),
    ((25.0, -8.0, 3.0, 240.5, 2.0e-4, 1.45, 240.0), 255.0,
     (-3.7267590814846278E+002, -4.8306265597750873E+001, -2.3975764181120761E+002, -1.7041050410184807E-005,
      -1.8362519421340578E-001, 6.8859447830027162E-002, 2.4220776042905484E+002, 7.6846067358788718E-004)),
    ((5.0, 0.3, -0.2, 250.1, 5.0e-4, 1.40, 250.0), 250.0,
     (2.2326784329951613E-001, -6.3769999007127010E-001, -2.2149900074218749E+002, -2.2496207361317604E-007,
      6.6638879182912404E-004, -4.4425919455274942E-004, 2.5000000000000000E+002, 5.9119674712239552E-004)),
    ((60.0, 15.0, -12.0, 256.0, 8.0e-4, 1.37, 255.0), 262.0,
     (-2.2324678607389279E+002, -8.0341463097742675E+001, -2.6718797094974735E+002, -2.8342139590694846E-005,
      5.2637324437048716E-001, -4.2109859549638973E-001, 2.5761038398133616E+002, 1.2804880158351259E-003)),
    ((10.0, 3.0, 4.0, 258.1, 1.0e-3, 1.36, 258.0), 258.1,
     (0.0, -5.5361736389383607E+000, -2.5163077477003148E+002, -1.9530016012058984E-006, 3.3389815862620506E-002,
      4.4519754483494010E-002, 2.5801604159752674E+002, 1.1470876891112316E-003)),
]
KEYS = ("sen", "lat", "lwup", "evap", "taux", "tauy", "tref", "qref")


def col(cells):
    a = np.array([c for c in cells], dtype=float)
    return {k: a[:, i] for i, k in enumerate(("z", "u", "v", "ptem", "shum", "dens", "tbot"))}


failures = 0


def check(ok, what):
    global failures
    if not ok:
        failures += 1
        print("FAIL:", what)


# 1. Bulk fluxes: EICE's numbers, all five cells at once (vectorised)
atm = col([c[0] for c in FORTRAN])
f = si.atm_ice_fluxes(atm, np.array([c[1] for c in FORTRAN]))
for i, (_, _, want) in enumerate(FORTRAN):
    for k, w in zip(KEYS, want):
        got = f[k][i]
        check(abs(got - w) <= 1e-12 * abs(w) + 1e-15, f"case {i} {k}: {got!r} vs {w!r}")

# 2. Energy-balance skin: balances, colder than the air, warmer than 240 K; monotone in lwdn; melts in summer
arctic = col([FORTRAN[0][0]])
ts = si.balanced_skin_temperature(arctic, np.array([0.0]), np.array([200.0]), np.array([80.0]))
fb = si.atm_ice_fluxes(arctic, ts)
cond = 1.0 / (2.0 / 2.03 + 0.2 / 0.31)
res = 200.0 + fb["lwup"] + fb["sen"] + fb["lat"] + cond * (si.TKFRZSW - ts)
check(abs(res[0]) < 1e-2, f"balance residual {res[0]}")
check(240.0 < ts[0] < arctic["tbot"][0] and abs(fb["sen"][0]) < 60.0, f"Arctic skin {ts[0]}, sen {fb['sen'][0]}")
cold = si.balanced_skin_temperature(arctic, np.array([0.0]), np.array([150.0]), np.array([80.0]))
warm = si.balanced_skin_temperature(arctic, np.array([0.0]), np.array([250.0]), np.array([80.0]))
south = si.balanced_skin_temperature(arctic, np.array([0.0]), np.array([150.0]), np.array([-70.0]))
check(warm[0] > cold[0] and south[0] > cold[0], "skin warms with lwdn and over thinner southern ice")
summer = col([(10.0, 4.0, 1.0, 276.0, 4.0e-3, 1.27, 275.5)])
check(si.balanced_skin_temperature(summer, np.array([150.0]), np.array([300.0]), np.array([80.0]))[0] == si.TMELT,
      "summer surface melts")

# 3. dice's seasonal skin
check(si.prescribed_skin_temperature(np.array([80.0]), 20000901, 0)[0] == 270.0, "north 1 Sep 270 K")
check(si.prescribed_skin_temperature(np.array([-80.0]), 20000901, 0)[0] == 250.0, "south 1 Sep 250 K")
check(abs(si.prescribed_skin_temperature(np.array([80.0]), 20000115, 0)[0] - 253.036) < 1e-3, "north 15 Jan")


# 4. The component: fraction from the ocean, energy-balance skin where there is ice, zeros without an atmosphere
class FakeOcean:
    def ice_fraction(self):
        return np.array([0.0, 0.8, 0.9, np.nan])

    def ocean_mask(self):
        return np.array([True, True, True, False])

    def latitudes(self):
        return np.array([75.0, 75.0, 75.0, 75.0])


si.shared.register("ocn", FakeOcean())
model = si.create_emulator({})
model.set_time(19950115, 0)
inp = {k: np.zeros(4) for k in si.X2I_FIELDS}
for k, v in zip(("Sa_z", "Sa_u", "Sa_v", "Sa_ptem", "Sa_shum", "Sa_dens", "Sa_tbot"), FORTRAN[0][0]):
    inp[k][:2] = v  # cells 0, 1 have an atmosphere; cell 2 is in the ocean but has none yet (init); 3 is land
inp["Faxa_lwdn"][:] = 200.0
out = {k: np.full(4, -999.0) for k in si.I2X_FIELDS}
model.infer(inp, out)
check(np.array_equal(out["Si_ifrac"], [0.0, 0.8, 0.9, 0.0]), f"Si_ifrac {out['Si_ifrac']}")
check(abs(out["Si_t"][1] - ts[0]) < 1e-3 and out["Si_t"][0] != out["Si_t"][1], "energy balance only where ice")
check(out["Faii_sen"][2] == 0 and out["Si_tref"][2] == out["Si_t"][2], "no atmosphere: zero fluxes, tref = skin")
check(out["Si_t"][3] == si.TKFRZSW and out["Si_avsdr"][3] == 0, "land cell: freezing skin, no albedo")
check(all(np.isfinite(v).all() for v in out.values()), "finite exports")
check(out["Fioi_melth"].max() == 0 and np.array_equal(out["Fioi_taux"], out["Faii_taux"]), "no melt; stress passed")
check(abs(out["Faii_lwup"][1] + si.STEBOL * out["Si_t"][1] ** 4) < 1e-9, "lwup from the skin")

print("test_sea_ice:", "PASS" if failures == 0 else f"{failures} failures")
sys.exit(1 if failures else 0)
_ = math
