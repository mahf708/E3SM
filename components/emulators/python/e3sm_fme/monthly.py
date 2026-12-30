"""Monthly means of everything an emulator predicts, on its own grid.

The coupler's history holds only what the emulators exchange with E3SM. These files hold every network output (ACE's
column and radiation, Samudra's levels), like the monthly files of fme's own inference, so that runs inside and outside
E3SM can be scored the same way: ``<prefix>.YYYY-MM.nc``, float32, one record per file.
"""

from __future__ import annotations

import numpy as np

from .ace_atmosphere import NLON, NoLeapTime


class MonthlyMeans:
    def __init__(self, prefix: str, lat, dt: float):
        self.prefix, self.lat, self.dt = prefix, np.asarray(lat, dtype=np.float64), dt
        self.month: int | None = None
        self.sums: dict[str, np.ndarray] = {}
        self.n = 0

    @staticmethod
    def _month(t: float) -> int:
        return NoLeapTime.ymd_tod(t)[0] // 100

    def add(self, t: float, fields: dict[str, np.ndarray]) -> None:
        """One sample for time ``t`` (seconds); the file is written with the month's last sample."""
        self.month = self._month(t)
        for name, a in fields.items():
            a = np.asarray(a, dtype=np.float64)
            self.sums[name] = self.sums[name] + a if name in self.sums else a.copy()
        self.n += 1
        if self._month(t + self.dt) != self.month:
            self._write()

    def _write(self) -> None:
        import xarray as xr

        year, month = divmod(self.month, 100)
        data = {name: (("lat", "lon"), (a / self.n).astype(np.float32)) for name, a in sorted(self.sums.items())}
        ds = xr.Dataset(data, coords={"lat": self.lat, "lon": (np.arange(NLON) + 0.5) * 360.0 / NLON},
                        attrs={"month": f"{year:04d}-{month:02d}", "samples": self.n, "sample_interval_s": self.dt})
        ds.to_netcdf(f"{self.prefix}.{year:04d}-{month:02d}.nc")
        self.sums, self.n = {}, 0

    def state(self) -> dict:
        return {"month": self.month, "sums": {k: v.copy() for k, v in self.sums.items()}, "n": self.n}

    def restore(self, state: dict | None) -> None:
        if state is not None:
            self.month, self.sums, self.n = state["month"], state["sums"], state["n"]
