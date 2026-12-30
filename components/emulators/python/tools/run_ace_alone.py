"""ACE without a land model: the reference for an F20TR-EMUATM run.

The ACE adapter driven at the coupler's rate with the surface a coupled run would get, except over land:
  ocean  the member's own SST (the same prescribed file the coupled run reads, at window centres),
  land and sea ice  ACE's own TS fed back (as in ACE's training: its TS is prognostic there),
  fractions the member's (eam.h0) at each 6 h stamp.
Writes 6-hourly TS, Tat2m and precipitation on the grid, to compare with the coupled run's x2a/a2x and with truth.

Usage: python run_ace_alone.py OUT.nc DAYS EMULATOR_CONFIG.yaml MEMBER_SST.nc H0_FILE [H0_FILE ...]
"""

import sys

import numpy as np
import xarray as xr
import yaml

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from e3sm_fme.ace_atmosphere import ACE_DT, NLAT, NLON, AceAtmosphere, NoLeapTime  # noqa: E402

out, days, config_path, sst_path, *h0 = sys.argv[1:]
cfg = yaml.safe_load(open(config_path))
model = AceAtmosphere(cfg["emulator"]["model"]["options"])
truth = xr.concat([xr.open_dataset(f, use_cftime=True) for f in sorted(h0)], dim="time")
stamp = {NoLeapTime.seconds(t.year * 10000 + t.month * 100 + t.day, t.hour * 3600): i
         for i, t in enumerate(truth.time.values)}
sst = xr.open_dataset(sst_path, decode_times=False)
units = sst.time.attrs["units"]  # days since YYYY-MM-DD ...
y, m, d = (int(x) for x in units.split("since")[1].split()[0].split("-"))
sst_t = NoLeapTime.seconds(y * 10000 + m * 100 + d, 0) + sst.time.values * 86400.0
sst_v = sst.SST_cpl.values + 273.15


def sst_at(s):
    n = int(np.clip(np.searchsorted(sst_t, s) - 1, 0, len(sst_t) - 2))
    w = (s - sst_t[n]) / (sst_t[n + 1] - sst_t[n])
    return (1 - w) * sst_v[n] + w * sst_v[n + 1]


ncalls = int(float(days) * 86400 / model.coupling_dt)
names = ("TS", "Tat2m", "surface_precipitation_rate")
rec = {n: [] for n in names}
times = []
x2a = {}
for c in range(ncalls):
    t = model.start_seconds + c * model.coupling_dt
    if (t - model.start_seconds) % ACE_DT == 0:
        r = truth.isel(time=stamp[t])
        lf, of, icf = (np.nan_to_num(r[k].values) for k in ("LANDFRAC", "OCNFRAC", "ICEFRAC"))
        own = model.ic["TS"] if model.state_hi is None else model.state_hi["TS"]
        ts = of * sst_at(t) + (1 - of) * own
        x2a = {"Sx_t": ts.ravel(), "So_t": sst_at(t).ravel(),
               "Sf_lfrac": lf.ravel(), "Sf_ofrac": of.ravel(), "Sf_ifrac": icf.ravel()}
    model.set_time(*NoLeapTime.ymd_tod(t))
    before = model.n_steps
    model.infer(x2a, {})
    if model.n_steps != before:
        for n in names:
            rec[n].append(model.diagnostics[n].astype(np.float32))
        times.append((t + ACE_DT - model.start_seconds) / 86400.0)
ymd, tod = NoLeapTime.ymd_tod(model.start_seconds)
xr.Dataset({n: (("time", "lat", "lon"), np.stack(v)) for n, v in rec.items()},
           coords={"time": ("time", np.array(times),
                            {"units": f"days since {ymd // 10000:04d}-{ymd // 100 % 100:02d}-{ymd % 100:02d}",
                             "calendar": "noleap"}),
                   "lat": truth.lat.values, "lon": truth.lon.values}).to_netcdf(out)
print(out, len(times), "steps")
