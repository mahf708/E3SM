"""Top-of-atmosphere insolation, instantaneous and as a window mean.

Ports of ``shr_orb_params``, ``shr_orb_decl`` and ``shr_orb_cosz`` (share/util), so the emulator's SOLIN uses the
driver's orbit exactly. ACE's SOLIN channel is a *window mean*: in the E3SMv3 6-hourly stream it carries
``cell_methods: time: mean`` over the six hours ending at its stamp, and fme feeds it from the step being predicted.
The instantaneous field has the same global mean but differs by ~330 W/m2 RMS.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

DAYS_PER_YEAR = 365.0  # noleap calendar
_VERNAL_EQUINOX_CALDAY = 80.5
_CUMDAYS = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])


@dataclasses.dataclass(frozen=True)
class Orbit:
    """The driver's orbital parameters (``seq_infodata`` ``orb_*``), in its units."""

    eccen: float
    mvelpp: float  # moving vernal equinox longitude of perihelion + pi, rad
    lambm0: float  # mean longitude of perihelion at the vernal equinox, rad
    obliqr: float  # obliquity, rad

    @classmethod
    def from_elements(cls, eccen: float, obliq_deg: float, mvelp_deg: float) -> "Orbit":
        """As ``shr_orb_params`` derives them from the elements."""
        degrad = math.pi / 180.0
        mvelpp = (mvelp_deg + 180.0) * degrad
        e2, e3 = eccen * eccen, eccen**3
        beta = math.sqrt(1.0 - e2)
        lambm0 = 2.0 * (
            (0.5 * eccen + 0.125 * e3) * (1.0 + beta) * math.sin(mvelpp)
            - 0.25 * e2 * (0.5 + beta) * math.sin(2.0 * mvelpp)
            + 0.125 * e3 * (1.0 / 3.0 + beta) * math.sin(3.0 * mvelpp)
        )
        return cls(eccen=eccen, mvelpp=mvelpp, lambm0=lambm0, obliqr=obliq_deg * degrad)

    @classmethod
    def for_year(cls, iyear_ad: int) -> "Orbit":
        """Berger (1978) elements for a year, as ``shr_orb_params`` computes them for ``orb_iyear``."""
        eccen, obliq, mvelp = _berger(iyear_ad)
        return cls.from_elements(eccen, obliq, mvelp)


def calday(ymd: int, tod: float) -> float:
    """Calendar day (1.0 = Jan 1 00Z) in the noleap calendar, as ``seq_timemgr`` reports it."""
    month = (ymd // 100) % 100
    day = ymd % 100
    return float(_CUMDAYS[month - 1] + day) + tod / 86400.0


def solar_declination(cday: float, orbit: Orbit) -> tuple[float, float]:
    """``shr_orb_decl``: declination (rad) and earth-sun distance factor."""
    lambm = orbit.lambm0 + (cday - _VERNAL_EQUINOX_CALDAY) * 2.0 * math.pi / DAYS_PER_YEAR
    lmm = lambm - orbit.mvelpp
    sinl = math.sin(lmm)
    e = orbit.eccen
    lamb = lambm + e * (
        2.0 * sinl + e * (1.25 * math.sin(2.0 * lmm) + e * ((13.0 / 12.0) * math.sin(3.0 * lmm) - 0.25 * sinl))
    )
    invrho = (1.0 + e * math.cos(lamb - orbit.mvelpp)) / (1.0 - e * e)
    return math.asin(math.sin(orbit.obliqr) * math.sin(lamb)), invrho * invrho


class Insolation:
    """Insolation on a set of cells (any array shape; ``lat``/``lon`` in degrees, broadcastable)."""

    def __init__(self, orbit: Orbit, lat_deg: np.ndarray, lon_deg: np.ndarray, s0: float = 1360.53):
        self.orbit = orbit
        self.s0 = float(s0)
        lat, lon = np.broadcast_arrays(np.deg2rad(lat_deg), np.deg2rad(lon_deg))
        self._sinlat = np.sin(lat)
        self._coslat = np.cos(lat)
        self._lon = np.array(lon)

    def _at(self, cday: float) -> np.ndarray:
        delta, eccf = solar_declination(cday, self.orbit)
        cosz = self._sinlat * math.sin(delta) - self._coslat * math.cos(delta) * np.cos(
            (cday - math.floor(cday)) * 2.0 * math.pi + self._lon
        )
        return self.s0 * eccf * np.maximum(cosz, 0.0)

    def instantaneous(self, ymd: int, tod: float) -> np.ndarray:
        return self._at(calday(ymd, tod))

    def window_mean(self, ymd: int, tod: float, dt_seconds: float, substeps: int = 48,
                    offset_seconds: float = 0.0) -> np.ndarray:
        """Mean over ``(T + offset, T + offset + dt]`` by the midpoint rule on ``substeps``.

        48 sub-steps for 6 h leave ~0.03 W/m2 RMS against a fine reference. Windows that cross a year boundary use
        the calendar day modulo the year, as the driver does.
        """
        start = calday(ymd, tod) + offset_seconds / 86400.0
        dt_days = dt_seconds / 86400.0
        out = np.zeros_like(self._lon)
        for m in range(1, substeps + 1):
            c = start + dt_days * (m - 0.5) / substeps
            if c >= DAYS_PER_YEAR + 1.0:
                c -= DAYS_PER_YEAR
            out += self._at(c)
        return out / substeps


def _berger(iyear_ad: int) -> tuple[float, float, float]:
    """Eccentricity, obliquity (deg) and mvelp (deg) for a year, as ``shr_orb_params`` (Berger 1978)."""
    from ._berger_tables import ecc_amp, ecc_rate, ecc_phase, obq_amp, obq_rate, obq_phase, mvl_amp, mvl_rate, mvl_phase

    psecdeg = 1.0 / 3600.0
    degrad = math.pi / 180.0
    years = -(1950.0 - iyear_ad)
    obsum = sum(a * psecdeg * math.cos((r * psecdeg * years + p) * degrad)
                for a, r, p in zip(obq_amp, obq_rate, obq_phase))
    obliq = 23.320556 + obsum
    cossum = sum(a * math.cos((r * psecdeg * years + p) * degrad) for a, r, p in zip(ecc_amp, ecc_rate, ecc_phase))
    sinsum = sum(a * math.sin((r * psecdeg * years + p) * degrad) for a, r, p in zip(ecc_amp, ecc_rate, ecc_phase))
    eccen = math.sqrt(cossum * cossum + sinsum * sinsum)
    if abs(cossum) <= 1.0e-8:
        fvelp = 0.0 if sinsum == 0.0 else (1.5 * math.pi if sinsum < 0.0 else 0.5 * math.pi)
    elif cossum < 0.0:
        fvelp = math.atan(sinsum / cossum) + math.pi
    elif sinsum < 0.0:
        fvelp = math.atan(sinsum / cossum) + 2.0 * math.pi
    else:
        fvelp = math.atan(sinsum / cossum)
    mvsum = sum(a * psecdeg * math.sin((r * psecdeg * years + p) * degrad)
                for a, r, p in zip(mvl_amp, mvl_rate, mvl_phase))
    mvelp = fvelp / degrad + 50.439273 * psecdeg * years + 3.392506 + mvsum
    while mvelp < 0.0:
        mvelp += 360.0
    while mvelp >= 360.0:
        mvelp -= 360.0
    return eccen, obliq, mvelp
