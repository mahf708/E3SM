"""Prescribed fields for an emulated component: what a data model's stream would supply.

Monthly means on a regular lat-lon grid, possibly over several files (e.g. a historical file and a scenario file),
interpolated bilinearly to the component's grid (weights computed once) and linearly in time between the records'
mid-points, as datm's streams do. Used for aerosol deposition, which the land requires from an atmosphere and ACE
does not predict.
"""

from __future__ import annotations

import datetime

import numpy as np

#: datm's presaero stream: file variable -> coupler field (namelist_definition_datm.xml)
AEROSOL_DEPOSITION = {
    "BCDEPWET": "Faxa_bcphiwet", "BCPHODRY": "Faxa_bcphodry", "BCPHIDRY": "Faxa_bcphidry",
    "OCDEPWET": "Faxa_ocphiwet", "OCPHIDRY": "Faxa_ocphidry", "OCPHODRY": "Faxa_ocphodry",
    "DSTX01WD": "Faxa_dstwet1", "DSTX01DD": "Faxa_dstdry1", "DSTX02WD": "Faxa_dstwet2", "DSTX02DD": "Faxa_dstdry2",
    "DSTX03WD": "Faxa_dstwet3", "DSTX03DD": "Faxa_dstdry3", "DSTX04WD": "Faxa_dstwet4", "DSTX04DD": "Faxa_dstdry4",
}


def _seconds(t) -> float:
    """Seconds since 0001-01-01 in the noleap calendar for a cftime/datetime object."""
    cum = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
    days = t.year * 365 + cum[t.month - 1] + t.day - 1
    return days * 86400.0 + t.hour * 3600 + t.minute * 60 + t.second


class BilinearLatLon:
    """Bilinear weights from a regular lat-lon grid (lon periodic) to arbitrary points."""

    def __init__(self, src_lat, src_lon, dst_lat, dst_lon):
        src_lat = np.asarray(src_lat, dtype=np.float64)
        src_lon = np.asarray(src_lon, dtype=np.float64) % 360.0
        if np.any(np.diff(src_lat) <= 0) or np.any(np.diff(src_lon) <= 0):
            raise ValueError("source grid must have increasing latitudes and longitudes")
        lat = np.clip(np.asarray(dst_lat, dtype=np.float64).ravel(), src_lat[0], src_lat[-1])
        lon = np.asarray(dst_lon, dtype=np.float64).ravel() % 360.0
        j = np.clip(np.searchsorted(src_lat, lat) - 1, 0, src_lat.size - 2)
        self.wj = (lat - src_lat[j]) / (src_lat[j + 1] - src_lat[j])
        ext = np.concatenate([src_lon, [src_lon[0] + 360.0]])
        lon = np.where(lon < src_lon[0], lon + 360.0, lon)
        i = np.clip(np.searchsorted(ext, lon) - 1, 0, src_lon.size - 1)
        self.wi = (lon - ext[i]) / (ext[i + 1] - ext[i])
        self.j, self.i, self.i1 = j, i, (i + 1) % src_lon.size
        self.shape = np.shape(dst_lat)

    def __call__(self, field: np.ndarray) -> np.ndarray:
        f = np.asarray(field, dtype=np.float64)
        j, i, i1, wj, wi = self.j, self.i, self.i1, self.wj, self.wi
        out = ((1 - wj) * ((1 - wi) * f[j, i] + wi * f[j, i1])
               + wj * ((1 - wi) * f[j + 1, i] + wi * f[j + 1, i1]))
        return out.reshape(self.shape)


class PrescribedMonthly:
    """Monthly-mean fields from one or more files, on the component's grid, at any model time."""

    def __init__(self, files: list[str], names: dict[str, str], dst_lat, dst_lon):
        import xarray as xr

        self.names = dict(names)
        self.sources = []  # (seconds of record mid-point, dataset, index)
        seen = set()
        regrid = None
        for path in files:
            ds = xr.open_dataset(path, use_cftime=True)
            missing = [v for v in self.names if v not in ds]
            if missing:
                raise ValueError(f"{path} lacks {missing}")
            if regrid is None:
                regrid = BilinearLatLon(ds.lat.values, ds.lon.values, dst_lat, dst_lon)
            for k, t in enumerate(ds.time.values):
                s = _seconds(t)
                if s in seen:  # overlapping files: the first one wins
                    continue
                seen.add(s)
                self.sources.append((s, ds, k))
        self.sources.sort(key=lambda x: x[0])
        self.times = np.array([s for s, _, _ in self.sources])
        self.regrid = regrid
        self._cache: dict[int, dict[str, np.ndarray]] = {}

    def _record(self, n: int) -> dict[str, np.ndarray]:
        if n not in self._cache:
            if len(self._cache) > 4:
                self._cache.pop(min(self._cache))
            _, ds, k = self.sources[n]
            self._cache[n] = {cpl: self.regrid(ds[v].isel(time=k).values) for v, cpl in self.names.items()}
        return self._cache[n]

    def at(self, seconds: float) -> dict[str, np.ndarray]:
        """Fields at a model time (noleap seconds since 0001-01-01), linear between records."""
        if seconds < self.times[0] or seconds > self.times[-1]:
            first, last = (datetime.timedelta(seconds=float(x)) for x in (self.times[0], self.times[-1]))
            raise ValueError(f"time outside the prescribed data ({first} .. {last} after 0001-01-01)")
        n = int(np.clip(np.searchsorted(self.times, seconds) - 1, 0, len(self.times) - 2))
        w = (seconds - self.times[n]) / (self.times[n + 1] - self.times[n])
        lo, hi = self._record(n), self._record(n + 1)
        return {k: np.maximum((1 - w) * lo[k] + w * hi[k], 0.0) for k in lo}
