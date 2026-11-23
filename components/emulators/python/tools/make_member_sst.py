"""Write a DOCN/MPAS-SI prescribed SST and sea-ice file from an E3SM run's own 5-day ocean and sea-ice means.

An emulated atmosphere is evaluated most cleanly over the ocean of the run that trained it; F20TR's default is
an observed climatology. The output has DOCN's prescribed format (SST_cpl in degC, ice_cov as a fraction, 1-D
lat/lon, noleap time at each window's centre) on the files' own grid. Land and missing cells are filled by
diffusing neighbouring ocean values, so maps to the ocean model's coast never meet a fill value.

Usage: python make_member_sst.py OUT.nc YEAR0 YEAR1 OCEAN_FILE_GLOB SEAICE_FILE_GLOB
  e.g. ... 1994 1996 '/.../run/*.mpaso.hist.am.fmeDerivedFields5D.{year}-*.remapped.nc' \
               '/.../run/*.mpassi.hist.am.fmeSeaiceDerivedFields5D.{year}-*.remapped.nc'
"""

import glob
import sys

import numpy as np
import xarray as xr


def fill(field: np.ndarray, iters: int = 400) -> np.ndarray:
    """Fill NaNs by repeated averaging of finite neighbours (lon periodic)."""
    f = field.copy()
    for _ in range(iters):
        bad = ~np.isfinite(f)
        if not bad.any():
            break
        g = np.where(bad, 0.0, f)
        w = (~bad).astype(float)
        s = (np.roll(g, 1, 1) + np.roll(g, -1, 1) + np.pad(g, ((1, 0), (0, 0)))[:-1] + np.pad(g, ((0, 1), (0, 0)))[1:])
        n = (np.roll(w, 1, 1) + np.roll(w, -1, 1) + np.pad(w, ((1, 0), (0, 0)))[:-1] + np.pad(w, ((0, 1), (0, 0)))[1:])
        f = np.where(bad & (n > 0), s / np.maximum(n, 1), f)
    return np.where(np.isfinite(f), f, 0.0)


def load(pattern: str, y0: int, y1: int, var: str):
    files = sorted(f for y in range(y0, y1 + 1) for f in glob.glob(pattern.replace("{year}", str(y))))
    if not files:
        raise SystemExit(f"no files for {pattern}")
    ds = xr.concat([xr.open_dataset(f, decode_times=False)[[var, "time_bnds"]] for f in files], dim="time")
    return ds, files


def main():
    out, y0, y1, ocean_glob, ice_glob = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    ocn, ofiles = load(ocean_glob, y0, y1, "sst")
    ice, ifiles = load(ice_glob, y0, y1, "iceAreaTotal")
    units = xr.open_dataset(ofiles[0], decode_times=False).time.attrs["units"]
    if not np.array_equal(ocn.time_bnds.values, ice.time_bnds.values):
        raise SystemExit("ocean and sea-ice records disagree")
    centre = ocn.time_bnds.values.mean(axis=1)
    sst = np.stack([fill(a) for a in ocn.sst.values])
    cov = np.stack([fill(np.clip(a, 0.0, 1.0)) for a in ice.iceAreaTotal.values])
    lat, lon = ocn.lat.values, ocn.lon.values
    xr.Dataset(
        {
            "SST_cpl": (("time", "lat", "lon"), sst.astype(np.float32), {"units": "degC"}),
            "ice_cov": (("time", "lat", "lon"), np.clip(cov, 0, 1).astype(np.float32), {"units": "fraction"}),
            "time_bnds": (("time", "nbnd"), ocn.time_bnds.values),
        },
        coords={
            "time": ("time", centre, {"units": units, "calendar": "noleap", "bounds": "time_bnds"}),
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
        attrs={"source": f"{ofiles[0]} .. {ofiles[-1]} and the matching sea-ice files",
               "note": "5-day means at window centres; land filled from neighbouring ocean"},
    ).to_netcdf(out)
    print(out, sst.shape, f"SST {np.nanmean(sst):.2f} degC, ice cover mean {cov.mean():.3f}")


if __name__ == "__main__":
    main()
