"""Write co2vmr(time) from an E3SM run's eam.h0 files (one value per file, at its first record).

Usage: python make_co2_series.py OUT.nc FILE [FILE ...]
"""
import sys

import netCDF4  # noqa: F401  (engine)
import numpy as np
import xarray as xr

out, files = sys.argv[1], sorted(sys.argv[2:])
times, vals = [], []
for f in files:
    with xr.open_dataset(f, use_cftime=True, decode_times=True) as d:
        times.append(d.time.values[0])
        vals.append(float(d.co2vmr.values[0]))
xr.Dataset({"co2vmr": ("time", np.array(vals), {"units": "mol/mol", "source": files[0]})},
           coords={"time": ("time", np.array(times))}).to_netcdf(out)
print(out, len(vals), vals[0], vals[-1])
