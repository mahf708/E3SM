"""Compare a coupled emulated-atmosphere run with E3SM truth, from the coupler's 6-hourly history.

At each stamp: surface fields the coupler merged from the real surface components (x2a) and fields the emulated
atmosphere exported (a2x), against the training stream (eam.h0), over land and over ocean, with persistence of truth
from the start as a yardstick. x2a fluxes are instantaneous (last surface step); truth fluxes are 6 h means.

Usage: python check_coupled_run.py RUNDIR CASE TRUTH_H0 [TRUTH_H0 ...]
"""

import glob
import sys

import numpy as np
import xarray as xr

rundir, case, *truth_files = sys.argv[1:]
truth = xr.concat([xr.open_dataset(f, use_cftime=True) for f in sorted(truth_files)], dim="time")
stamps = {(t.year, t.month, t.day, t.hour): i for i, t in enumerate(truth.time.values)}
w = np.cos(np.deg2rad(truth.lat.values))[:, None] * np.ones((1, truth.sizes["lon"]))

# (cpl field, truth field, sign applied to cpl to match truth's convention)
PAIRS = [
    ("x2a_Sx_t", "TS", 1), ("x2a_Sx_tref", "TREFHT", 1), ("a2x_Sa_tbot", "Tat2m", 1),
    ("x2a_Faxx_sen", "SHFLX", -1), ("x2a_Faxx_lat", "LHFLX", -1), ("x2a_Faxx_lwup", "FLUS", -1),
    ("a2x_Faxa_lwdn", "FLDS", 1),
]

files = sorted(glob.glob(f"{rundir}/{case}.cpl.hi.*.nc"))
first = None
print(f"{'time':16s} {'field':14s} {'region':6s} {'mean':>9s} {'truth':>9s} {'bias':>8s} {'rmse':>8s} {'persist':>8s}")
bad = 0
for f in files:
    d = xr.open_dataset(f, use_cftime=True)
    t = d.time.values[0]
    key = (t.year, t.month, t.day, t.hour)
    if key not in stamps:
        continue
    rec = truth.isel(time=stamps[key])
    if first is None:
        first = truth.isel(time=stamps[key] - 0) if key != list(stamps)[0] else rec
        t0 = key
    lfrac = d["x2a_Sf_lfrac"].values[0]
    regions = {"land": lfrac > 0.9, "ocean": d["x2a_Sf_ofrac"].values[0] > 0.9}
    for cf, tf, sign in PAIRS:
        if cf not in d or tf not in rec:
            continue
        a = sign * d[cf].values[0]
        if not np.all(np.isfinite(a)):
            bad += 1
            print(f"  NON-FINITE {cf} at {key}")
        b = rec[tf].values
        p = first[tf].values
        for rname, m in regions.items():
            ww = w * m
            s = ww.sum()
            def wm(x):
                return float((ww * x).sum() / s)
            rmse = np.sqrt(wm((a - b) ** 2))
            prs = np.sqrt(wm((p - b) ** 2))
            print(f"{t.strftime('%m-%d %HZ'):16s} {cf[4:]:14s} {rname:6s} {wm(a):9.3f} {wm(b):9.3f} "
                  f"{wm(a - b):+8.3f} {rmse:8.3f} {prs:8.3f}")
print(f"start {t0}; non-finite fields: {bad}")
