"""Score an emulated ocean and its sea ice in a coupled run against the training member, at 5-day stamps.

SST from the coupler's o2x_So_t and ice fraction from i2x_Si_ifrac (cpl.hi files at 00Z of each stamp), against the
member's 5-day fmeDerivedFields5D sst and fmeSeaiceDerivedFields5D iceAreaTotal; persistence of the start as the
yardstick. Reads the coupler history raw (its fill attributes are not NaN masks).

Usage: python check_emulated_ocean.py HISTDIR CASE MEMBER_RUN_DIR [YYYY-MM]
"""

import glob
import os
import sys

import numpy as np
import xarray as xr

hist, case, member = sys.argv[1:4]
month = sys.argv[4] if len(sys.argv) > 4 else "1995-01"
pre = f"{member}/v3.LR.historical_0101.aigo."
o = xr.open_dataset(glob.glob(pre + f"mpaso.hist.am.fmeDerivedFields5D.{month}.remapped.nc")[0], use_cftime=True)
s = xr.open_dataset(glob.glob(pre + f"mpassi.hist.am.fmeSeaiceDerivedFields5D.{month}.remapped.nc")[0],
                    use_cftime=True)
w = np.cos(np.deg2rad(o.lat.values))[:, None] * np.ones((1, o.sizes["lon"]))
north = (o.lat.values[:, None] > 0) * np.ones((1, o.sizes["lon"]))
sst0 = o.sst.values[0] + 273.15
ice0 = np.nan_to_num(s.iceAreaTotal.values[0])
print(f"{'stamp':10s} {'SST rmse':>9s} {'bias':>7s} {'persist':>8s} | {'ice MAE':>8s} {'persist':>8s} | "
      f"{'area/truth NH':>13s} {'SH':>6s}")
for k, t in enumerate(o.time.values):
    f = f"{hist}/{case}.cpl.hi.{t.year:04d}-{t.month:02d}-{t.day:02d}-00000.nc"
    if k == 0 or not os.path.exists(f):
        continue
    d = xr.open_dataset(f, mask_and_scale=False)
    sst = o.sst.values[k] + 273.15
    ice = np.nan_to_num(s.iceAreaTotal.values[k])
    m = (d.domo_mask.values[0] > 0) & np.isfinite(sst) & np.isfinite(sst0)
    ww = np.where(m, w, 0.0)

    def rmse(x):
        x = np.where(m, x, 0.0)
        return np.sqrt((ww * x * x).sum() / ww.sum())

    so, si = d.o2x_So_t.values[0], d.i2x_Si_ifrac.values[0]
    bias = (ww * np.where(m, so - sst, 0.0)).sum() / ww.sum()

    def area(f_, hem):
        return (ww * f_ * hem).sum()

    print(f"{t.month:02d}-{t.day:02d}      {rmse(so - sst):9.3f} {bias:+7.3f} {rmse(sst0 - sst):8.3f} | "
          f"{np.abs(si - ice)[m].mean():8.4f} {np.abs(ice0 - ice)[m].mean():8.4f} | "
          f"{area(si, north) / area(ice, north):13.3f} {area(si, 1 - north) / area(ice, 1 - north):6.3f}")
