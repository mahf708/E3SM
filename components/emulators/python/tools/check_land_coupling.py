"""Monthly-mean land diagnostics of F20TR-EMUATM runs against the training member, from 6-hourly coupler history.

For each run: the land surface temperature the land model reports (x2a_Sx_t) and the atmosphere's near-surface
temperature (a2x_Sa_tbot), as January means against eam.h0 TS and Tat2m, by region; and the Antarctic surface
budget (downward longwave and shortwave from the atmosphere; upward longwave, sensible and latent heat from the
surface). Optionally an ACE-alone file (tools/run_ace_alone.py) as the land-free reference.

Usage: python check_land_coupling.py MONTH(YYYY-MM) H0_DIR_GLOB_PREFIX [--ace-alone FILE] LABEL=RUNDIR:CASE ...
  e.g. ... 1995-01 /pscratch/.../v3.LR.historical_0101.aigo.eam.h0 --ace-alone ace_alone.nc \
           c1=/pscratch/.../F20TR-EMUATM.c1/run:F20TR-EMUATM.c1
"""

import argparse
import glob

import netCDF4
import numpy as np
import xarray as xr

p = argparse.ArgumentParser()
p.add_argument("month")
p.add_argument("h0_prefix")
p.add_argument("--ace-alone")
p.add_argument("runs", nargs="+")
a = p.parse_args()

y, m = (int(x) for x in a.month.split("-"))
nxt = f"{y + (m == 12):04d}-{m % 12 + 1:02d}"
t = xr.concat([xr.open_dataset(f"{a.h0_prefix}.{s}.nc", use_cftime=True) for s in (a.month, nxt)], dim="time")
stamp = {(x.month, x.day, x.hour): i for i, x in enumerate(t.time.values) if (x.year, x.month) == (y, m)
         or (x.year, x.month, x.day, x.hour) == (y + (m == 12), m % 12 + 1, 1, 0)}
idx = sorted(stamp.values())[1:]  # records after the start
lat = t.lat.values
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, t.sizes["lon"]))
land = t.LANDFRAC.isel(time=0).values > 0.9
regions = {"land": land, "Antarctica": land & (lat[:, None] < -60), "30S-30N": land & (np.abs(lat[:, None]) < 30),
           "50N+": land & (lat[:, None] > 50)}
ant = regions["Antarctica"]


def wmean(x, r):
    ww = np.where(r, w, 0.0)
    return float((ww * x).sum() / ww.sum())


truth = {v: t[v].values[idx].mean(0) for v in ("TS", "Tat2m", "FLDS", "FSDS", "FLUS", "SHFLX", "LHFLX")}
rows = {}
if a.ace_alone:
    al = xr.open_dataset(a.ace_alone, decode_times=False)
    rows["ACE alone"] = {"TS": al.TS.values[: len(idx)].mean(0), "Tat2m": al.Tat2m.values[: len(idx)].mean(0)}
FIELDS = {"TS": ("x2a_Sx_t", 1), "Tat2m": ("a2x_Sa_tbot", 1), "FLDS": ("a2x_Faxa_lwdn", 1),
          "FSDS": (("a2x_Faxa_swvdr", "a2x_Faxa_swndr", "a2x_Faxa_swvdf", "a2x_Faxa_swndf"), 1),
          "FLUS": ("x2a_Faxx_lwup", -1), "SHFLX": ("x2a_Faxx_sen", -1), "LHFLX": ("x2a_Faxx_lat", -1)}
for spec in a.runs:
    label, rest = spec.split("=", 1)
    rundir, case = rest.split(":")
    acc = {k: [] for k in FIELDS}
    for f in sorted(glob.glob(f"{rundir}/{case}.cpl.hi.{a.month}-*.nc") + glob.glob(f"{rundir}/{case}.cpl.hi.{nxt}-01-00000.nc")):
        d = netCDF4.Dataset(f)
        d.set_auto_mask(False)
        tt = netCDF4.num2date(d["time"][0], d["time"].units, d["time"].calendar)
        k = (tt.month, tt.day, tt.hour)
        if k not in stamp or stamp[k] not in idx:
            continue
        for name, (src, sign) in FIELDS.items():
            acc[name].append(sign * (sum(d[s][0] for s in src) if isinstance(src, tuple) else d[src][0]))
    rows[f"{label} [{len(acc['TS'])}]"] = {k: np.mean(v, 0) for k, v in acc.items()}

for var in ("TS", "Tat2m"):
    print(f"\nmonthly-mean {var} bias (K)".ljust(36) + "".join(f"{r:>12s}" for r in regions) + "    RMSE")
    for name, r in rows.items():
        e = r[var] - truth[var]
        rmse = np.sqrt(wmean(e * e, land))
        print(f"{name:35s}" + "".join(f"{wmean(e, reg):+12.2f}" for reg in regions.values()) + f"    {rmse:.2f}")
print("\nAntarctic land budget (W/m2, positive as eam.h0: radiation down, turbulent fluxes up)")
print(f"{'':35s}" + "".join(f"{v:>8s}" for v in ("FSDS", "FLDS", "FLUS", "SHFLX", "LHFLX")))
print(f"{'truth':35s}" + "".join(f"{wmean(truth[v], ant):8.1f}" for v in ("FSDS", "FLDS", "FLUS", "SHFLX", "LHFLX")))
for name, r in rows.items():
    if "FLDS" in r:
        print(f"{name:35s}" + "".join(f"{wmean(r[v], ant):8.1f}" for v in ("FSDS", "FLDS", "FLUS", "SHFLX", "LHFLX")))
