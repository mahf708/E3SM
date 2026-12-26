"""Unit tests of the e3sm_fme physics that need neither torch nor data files (run by ctest).

Run: python test_python_units.py
"""

import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
from e3sm_fme.insolation import Insolation, Orbit, calday  # noqa: E402
from e3sm_fme.prescribed import BilinearLatLon  # noqa: E402
from e3sm_fme.samudra_ocean import forcing_sample  # noqa: E402
from e3sm_fme.surface import (FRAC_SWNDF, FRAC_SWNDR, FRAC_SWVDF, FRAC_SWVDR, SurfaceOptions,  # noqa: E402
                              compute_surface_exports, erbs_diffuse_fraction, saturation_vapor_pressure)

failures = 0


def check(ok, what):
    global failures
    if not ok:
        failures += 1
        print("FAIL:", what)


# ---------------------------------------------------------------- calendar and orbit
check(calday(19950101, 0) == 1.0 and calday(19951231, 43200) == 365.5, "noleap calendar day")
o = Orbit.for_year(1990)
check(abs(o.eccen - 0.016707719799) < 1e-9 and abs(o.obliqr - 0.409123824658) < 1e-9, f"1990 orbit {o}")

# ---------------------------------------------------------------- insolation
lat, lon = np.meshgrid(np.linspace(-89.5, 89.5, 60), np.linspace(0.5, 359.5, 120), indexing="ij")
ins = Insolation(o, lat, lon, s0=1360.0)
inst = ins.instantaneous(19950615, 43200)
check(inst.min() >= 0 and inst.max() <= 1360.0 * 1.04, "instantaneous insolation bounded")
w = np.cos(np.deg2rad(lat))
day = ins.window_mean(19950101, 0, 86400, substeps=96)
gm = (w * day).sum() / w.sum()
check(abs(gm - 1360.0 / 4 * 1.0335) < 3.0, f"daily global mean insolation {gm:.1f} (S0/4 at perihelion)")
fine = ins.window_mean(19950101, 0, 21600, substeps=960)
check(np.abs(ins.window_mean(19950101, 0, 21600, substeps=48) - fine).max() < 2.0, "48 sub-steps converge")
# Twelve 30-min interval means on the same midpoint grid average to the window mean exactly
parts = [ins.window_mean(19950101, 1800 * k, 1800, substeps=8) for k in range(12)]
check(np.abs(np.mean(parts, 0) - ins.window_mean(19950101, 0, 21600, substeps=96)).max() < 1e-9,
      "interval means average to the window mean")

# ---------------------------------------------------------------- surface exports
check(abs(saturation_vapor_pressure(np.array([273.15]), np.array([280.0]))[0] - 610.78) < 0.1, "esat at 0 C")
fd = erbs_diffuse_fraction(np.array([0.0, 0.22, 0.5, 0.8, 1.0]))
check(fd[0] == 1.0 and abs(fd[-1] - 0.165) < 1e-12 and np.all(np.diff(fd) <= 1e-12), f"Erbs fractions {fd}")
n = 4
st = {"PS": np.full(n, 9e4), "PHIS": np.zeros(n), "Tat2m": np.array([260., 280., 300., 270.]),
      "Qat2m": np.array([1e-3, 0.5, 1e-2, -1e-4]), "Uat10m": np.ones(n), "Vat10m": np.zeros(n)}
fl = {"FLDS": np.full(n, 300.), "FSDS": np.array([400., 200., 50., 0.]),
      "surface_precipitation_rate": np.array([1e-4, 1e-4, -1e-6, 0.]),
      "frozen_precipitation_rate": np.array([5e-5, 2e-4, 0., 0.])}
toa = np.array([500., 500., 500., 0.])
for part in ("datm", "erbs"):
    a, c = compute_surface_exports(st, fl, None, None, SurfaceOptions(diurnal_shortwave=False, sw_partition=part),
                                   toa_window=toa)
    tot = a["Faxa_swvdr"] + a["Faxa_swndr"] + a["Faxa_swvdf"] + a["Faxa_swndf"]
    check(np.allclose(tot, np.maximum(fl["FSDS"], 0)), f"{part}: band total equals FSDS")
    check(np.all(a["Faxa_snowl"] <= np.maximum(fl["surface_precipitation_rate"], 0) + 1e-18)
          and np.all(a["Faxa_rainl"] >= 0) and a["Faxa_rainl"][2] == 0, f"{part}: precipitation split")
    check(c["capped_humidity"] == 1 and c["negative_humidity"] == 1 and a["Sa_shum"][3] == 0, f"{part}: humidity")
a, _ = compute_surface_exports(st, fl, None, None, SurfaceOptions(diurnal_shortwave=False))
check(abs(a["Faxa_swvdr"][0] / 400 - FRAC_SWVDR) < 1e-12 and abs(a["Faxa_swndf"][0] / 400 - FRAC_SWNDF) < 1e-12
      and abs(FRAC_SWVDR + FRAC_SWNDR + FRAC_SWVDF + FRAC_SWNDF - 1) < 1e-12, "datm partition")
# Diurnal reshaping keeps a window's total: sum over 12 intervals of factor * mean == 12 * mean
pts = (np.array([10., -40.]), np.array([20., 200.]))
ins2 = Insolation(o, *pts, s0=1360.0)
win = ins2.window_mean(19950101, 0, 21600, substeps=96)
total = np.zeros(2)
for k in range(12):
    now = ins2.window_mean(19950101, 1800 * k, 1800, substeps=8)
    st2 = {kk: v[:2] for kk, v in st.items()}
    fl2 = {kk: v[:2] for kk, v in fl.items()}
    e, _ = compute_surface_exports(st2, fl2, now, win, SurfaceOptions())
    total += e["Faxa_swvdr"] + e["Faxa_swndr"] + e["Faxa_swvdf"] + e["Faxa_swndf"]
check(np.allclose(total / 12, np.where(win > 1e-3, fl["FSDS"][:2], fl["FSDS"][:2])), "diurnal SW keeps the window")

# ---------------------------------------------------------------- bilinear interpolation
slat, slon = np.linspace(-90, 90, 19), np.arange(0, 360, 10.0)
b = BilinearLatLon(slat, slon, lat, lon)
L, O = np.meshgrid(slat, slon, indexing="ij")
check(np.abs(b(3 * L + 1) - (3 * lat + 1)).max() < 1e-9, "bilinear exact on a linear field (lat)")
check(np.abs(b(np.cos(np.deg2rad(O))) - np.cos(np.deg2rad(lon))).max() < 0.02, "bilinear periodic in longitude")

# ---------------------------------------------------------------- Samudra's cell-mean forcing
for f in (0.0, 0.5, 1.0):
    L_, S_, R_, Z_ = 250., 300., 2e-5, 1e-5
    lo, so, uo, li, si, ui = -80., -20., -350., -5., 10., -230.
    a_ = 1 - f
    x2o = {k: np.array([v]) for k, v in dict(Si_ifrac=f, Foxx_taux=0.1, Foxx_tauy=0., Faxa_rain=a_ * R_,
                                              Faxa_snow=a_ * Z_, Faxa_lwdn=a_ * L_, Foxx_swnet=a_ * S_ * 0.94,
                                              Foxx_lat=a_ * lo, Foxx_sen=a_ * so, Foxx_lwup=a_ * uo, Fioi_melth=0.,
                                              PFioi_bergh=0., Foxx_rofi=0.).items()}
    ice = {"ifrac": np.array([f]), "lwdn": np.array([L_]), "swdn": np.array([S_]), "rain": np.array([R_]),
           "snow": np.array([Z_]), "lat": np.array([li]), "sen": np.array([si]), "lwup": np.array([ui]),
           "have_atm": np.array([True])}
    c = forcing_sample(x2o, ice_surface=ice)
    want = {"FLDS": L_, "FSDS": S_, "surface_precipitation_rate": R_ + Z_, "LHFLX": -(a_ * lo + f * li),
            "SHFLX": -(a_ * so + f * si), "FLUS": -(a_ * uo + f * ui)}
    check(all(abs(c[k][0] - v) <= 1e-9 * max(1, abs(v)) for k, v in want.items()), f"cell means at ifrac {f}")

# ---------------------------------------------------------------- ACE's windows, as an emulated ocean reads them
import types  # noqa: E402

from e3sm_fme.ace_atmosphere import ACE_DT, AceAtmosphere  # noqa: E402

fake = types.SimpleNamespace(window_start=None, fluxes=None, recent_fluxes={})
check(AceAtmosphere.window_fluxes(fake, 0.0) is None, "no window before ACE steps")
fake = types.SimpleNamespace(window_start=ACE_DT, fluxes={"w": 1}, recent_fluxes={0.0: {"w": 0}, ACE_DT: {"w": 1}})
check(AceAtmosphere.window_fluxes(fake, 0.0)["w"] == 0 and AceAtmosphere.window_fluxes(fake, ACE_DT - 1800)["w"] == 0
      and AceAtmosphere.window_fluxes(fake, ACE_DT)["w"] == 1, "interval start picks its 6 h window")
try:
    AceAtmosphere.window_fluxes(fake, 2 * ACE_DT)
    check(False, "a window ACE has not opened raises")
except ValueError:
    pass
fake = types.SimpleNamespace(window_start=ACE_DT, fluxes={"w": 5}, recent_fluxes={})
check(AceAtmosphere.window_fluxes(fake, ACE_DT + 1800)["w"] == 5, "after a restart the held window is used")

print("test_python_units:", "PASS" if failures == 0 else f"{failures} failures")
sys.exit(1 if failures else 0)
_ = math
