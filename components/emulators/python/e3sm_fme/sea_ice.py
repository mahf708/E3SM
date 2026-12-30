"""Sea ice for an emulated ocean that predicts its own ice: what the coupler needs from the ice, given its fraction.

Samudra carries sea-ice fraction (and volume) as prognostic channels; it has no ice thermodynamics the coupler could
see. This component reports that fraction as ``Si_ifrac`` and computes the atmosphere-ice surface the coupler needs:
dice's bulk fluxes (by way of EICE's ``eice_flux_atmice``), dice's albedos for a snow-covered pack, and a skin
temperature from the surface energy balance with conduction from the ocean at freezing through snow and ice. Ported
from the Sept prototype (``emulatorice/src/sea_ice_surface.cpp`` on ``mahf708/emulators/coupled-emulators-master``),
whose formulae were checked against EICE's Fortran; its measured lessons hold here:

- ``Si_t`` is the skin over the ice-covered part and is *not* blended towards freezing with the fraction (the coupler
  weights it by ``ifrac``; blending here too squares the anomaly).
- The ocean emulator's step already contains the ice's melt: ``Fioi_melth/meltw/salt/swpen`` are zero, and
  ``Fioi_taux/y`` is the atmosphere-ice stress passed through.
- At initialisation ``x2i`` is zero; the bulk scheme would divide by density and take ``log(z)``, and a NaN survives
  the merge into every component. Cells without an atmosphere yet get the skin and zero fluxes.
- Exports are checked to be finite every call.

Options (strings): ``skin`` = ``energy_balance`` (default; the emulated atmosphere reads the merged surface
temperature) or ``prescribed`` (dice's 260 +- 10 K seasonal skin); ``ice_role`` = registry name of the ocean model
(default ``ocn``).
"""

from __future__ import annotations

import math

import numpy as np

from . import shared
from .ace_atmosphere import NLAT, NLON, NoLeapTime

# shr_const values
G = 9.80616
STEBOL = 5.670374419e-8
RGAS = 6.02214e26 * 1.38065e-23
RDAIR = RGAS / 28.966
RWV = RGAS / 18.016
ZVIR = RWV / RDAIR - 1.0
KARMAN = 0.4
CPDAIR = 1.00464e3
CPVIR = 1.810e3 / CPDAIR - 1.0
LATVAP = 2.501e6
LATICE = 3.337e5
TKFRZSW = 273.15 - 1.8
TMELT = 273.15
# dice's snow-covered pack, 28.6% snow
SNOW_FRACTION = 0.286
ALB_VSDR = 0.500 * (1 - SNOW_FRACTION) + 0.800 * SNOW_FRACTION
ALB_NIDR = 0.700 * (1 - SNOW_FRACTION) + 0.960 * SNOW_FRACTION
ALB_VSDF = 0.500 * (1 - SNOW_FRACTION) + 0.700 * SNOW_FRACTION
ALB_NIDF = 0.700 * (1 - SNOW_FRACTION) + 0.950 * SNOW_FRACTION
NOMINAL_SNOW_DEPTH = 0.20  # m
K_ICE, K_SNOW = 2.03, 0.31  # W/m/K (CICE)
THICKNESS_NORTH, THICKNESS_SOUTH = 2.0, 1.0  # m (CAM's prescribed ice)

UMIN, ZREF, ZTREF, ZZSICE = 1.0, 10.0, 2.0, 0.0005

X2I_FIELDS = ("Sa_z", "Sa_u", "Sa_v", "Sa_ptem", "Sa_shum", "Sa_dens", "Sa_tbot",
              "Faxa_swvdr", "Faxa_swndr", "Faxa_swvdf", "Faxa_swndf", "Faxa_lwdn", "Faxa_rain", "Faxa_snow")
I2X_FIELDS = ("Si_ifrac", "Si_t", "Si_tref", "Si_qref", "Si_snowh", "Si_avsdr", "Si_anidr", "Si_avsdf", "Si_anidf",
              "Faii_swnet", "Faii_sen", "Faii_lat", "Faii_lwup", "Faii_evap", "Faii_taux", "Faii_tauy",
              "Fioi_melth", "Fioi_meltw", "Fioi_salt", "Fioi_swpen", "Fioi_taux", "Fioi_tauy")


def _qsat(tk):
    return 627572.4 / np.exp(5107.4 / tk)


def _psimhu(x):
    return np.log((1.0 + x * (2.0 + x)) * (1.0 + x * x) / 8.0) - 2.0 * np.arctan(x) + 1.571


def _psixhu(x):
    return 2.0 * np.log((1.0 + x * x) / 2.0)


def atm_ice_fluxes(a: dict, ts: np.ndarray) -> dict:
    """dice's atmosphere-ice bulk fluxes over a surface at ``ts``, positive downward (two stability iterations)."""
    vmag = np.maximum(UMIN, np.hypot(a["u"], a["v"]))
    thvbot = a["ptem"] * (1.0 + ZVIR * a["shum"])
    ssq = _qsat(ts) / a["dens"]
    delt = a["ptem"] - ts
    delq = a["shum"] - ssq
    alz = np.log(a["z"] / ZREF)
    cp = CPDAIR * (1.0 + CPVIR * ssq)
    ltheat = LATVAP + LATICE
    rdn = KARMAN / math.log(ZREF / ZZSICE)
    rhn = ren = rdn
    ustar, tstar, qstar = rdn * vmag, rhn * delt, ren * delq
    rh = np.full_like(ts, rhn)
    stable = np.zeros_like(ts)
    for _ in range(2):
        hol = KARMAN * G * a["z"] * (tstar / thvbot + qstar / (1.0 / ZVIR + a["shum"])) / (ustar * ustar)
        hol = np.copysign(np.minimum(np.abs(hol), 10.0), hol)
        stable = np.where(np.signbit(hol), 0.0, 1.0)
        xsq = np.maximum(np.sqrt(np.abs(1.0 - 16.0 * hol)), 1.0)
        xqq = np.sqrt(xsq)
        psimh = -5.0 * hol * stable + (1.0 - stable) * _psimhu(xqq)
        psixh = -5.0 * hol * stable + (1.0 - stable) * _psixhu(xqq)
        rd = rdn / (1.0 + rdn / KARMAN * (alz - psimh))
        rh = rhn / (1.0 + rhn / KARMAN * (alz - psixh))
        re = ren / (1.0 + ren / KARMAN * (alz - psixh))
        ustar, tstar, qstar = rd * vmag, rh * delt, re * delq
    tau = a["dens"] * ustar * ustar
    lat = ltheat * tau * qstar / ustar
    bn, bh = KARMAN / rdn, KARMAN / rh
    ln0 = np.log(1.0 + (ZTREF / a["z"]) * (math.exp(bn) - 1.0))
    ln3 = np.log(1.0 + (ZTREF / a["z"]) * (np.exp(bn - bh) - 1.0))
    fac = np.clip((ln0 - ZTREF / a["z"] * (bn - bh)) / bh * stable + (ln0 - ln3) / bh * (1.0 - stable), 0.0, 1.0)
    return {"taux": tau * a["u"] / vmag, "tauy": tau * a["v"] / vmag, "sen": cp * tau * tstar / ustar, "lat": lat,
            "lwup": -STEBOL * ts**4, "evap": lat / ltheat, "tref": ts + (a["tbot"] - ts) * fac,
            "qref": a["shum"] - delq * fac}


def prescribed_skin_temperature(lat_deg: np.ndarray, ymd: int, tod: int) -> np.ndarray:
    """dice's skin: 260 K +- 10 K on a seasonal cosine peaking on 1 September in the north."""
    from .insolation import calday
    c = math.cos(2.0 * math.pi * (calday(ymd, tod) - calday(901, 0)) / 365.0)
    return np.where(lat_deg > 0.0, 260.0 + 10.0 * c, 260.0 - 10.0 * c)


def balanced_skin_temperature(a: dict, sw_absorbed, lwdn, lat_deg) -> np.ndarray:
    """Skin at which sw + lwdn + lwup(T) + sen(T) + lat(T) + C (T_freeze - T) = 0, capped at melting.

    The residual falls as the skin warms. Newton steps safeguarded by bisection on [150 K, melting], to 1e-4 K; a cell
    leaves the iteration once it has converged (most do within a few steps, a handful need twenty).
    """
    conductance = 1.0 / (np.where(lat_deg > 0, THICKNESS_NORTH, THICKNESS_SOUTH) / K_ICE + NOMINAL_SNOW_DEPTH / K_SNOW)

    down = sw_absorbed + lwdn

    def residual(ts, k=slice(None)):
        f = atm_ice_fluxes({n: v[k] for n, v in a.items()}, ts)
        return down[k] + f["lwup"] + f["sen"] + f["lat"] + conductance[k] * (TKFRZSW - ts)

    lo = np.full_like(sw_absorbed, 150.0)
    hi = np.full_like(sw_absorbed, TMELT)
    r_hi, r_lo = residual(hi), residual(lo)
    result = np.clip(a["tbot"], lo + 1.0, hi - 1.0)
    k = np.flatnonzero((r_hi < 0) & (r_lo > 0))  # the rest are at a bound
    ts, lo, hi = result[k], lo[k], hi[k]
    for _ in range(60):
        if not k.size:
            break
        r = residual(ts, k)
        lo = np.where(r > 0, ts, lo)
        hi = np.where(r > 0, hi, ts)
        slope = (residual(ts + 1e-3, k) - r) / 1e-3
        nxt = np.where(slope < 0, ts - r / np.where(slope < 0, slope, -1.0), 0.5 * (lo + hi))
        nxt = np.where((nxt > lo) & (nxt < hi), nxt, 0.5 * (lo + hi))
        going = (np.abs(nxt - ts) >= 1e-4) & (hi - lo >= 1e-4)
        result[k] = nxt
        k, ts, lo, hi = k[going], nxt[going], lo[going], hi[going]
    ts = result
    ts = np.where(r_hi >= 0, TMELT, ts)  # melting: the excess goes into melt, which the ocean has
    return np.where(r_lo <= 0, 150.0, ts)


class SeaIce:
    def __init__(self, config: dict):
        self.surface_for_ocean = None
        shared.register("ice", self)
        self.skin = str(config.get("skin", "energy_balance"))
        if self.skin not in ("energy_balance", "prescribed"):
            raise ValueError(f"skin must be energy_balance or prescribed, not {self.skin!r}")
        self.ice_role = str(config.get("ice_role", "ocn"))
        self.time = None
        self.last_counts: dict = {}

    def set_time(self, ymd: int, tod: int):
        self.time = (ymd, tod)

    def _ocean(self):
        return shared.get(self.ice_role)

    def infer(self, inputs: dict, outputs: dict):
        ocean = self._ocean()
        if self.time is not None and hasattr(ocean, "close_window"):
            ocean.close_window(*self.time)
        frac = np.clip(np.nan_to_num(ocean.ice_fraction().ravel()), 0.0, 1.0)
        domain = ocean.ocean_mask().ravel()
        lat = ocean.latitudes().ravel()
        frac = np.where(domain, frac, 0.0)
        a = {k: np.asarray(inputs[f"Sa_{k}"], dtype=np.float64) for k in ("z", "u", "v", "ptem", "shum", "dens", "tbot")}
        have_atm = domain & (a["dens"] > 0) & (a["z"] > 0) & np.isfinite(a["dens"]) & np.isfinite(a["z"])
        sw = ((1 - ALB_VSDR) * inputs["Faxa_swvdr"] + (1 - ALB_NIDR) * inputs["Faxa_swndr"]
              + (1 - ALB_VSDF) * inputs["Faxa_swvdf"] + (1 - ALB_NIDF) * inputs["Faxa_swndf"])
        ymd, tod = self.time if self.time is not None else (101, 0)
        ts = np.where(domain, prescribed_skin_temperature(lat, ymd, tod), TKFRZSW)
        # Evaluate the bulk scheme only where an atmosphere exists; elsewhere a safe dummy column.
        safe = {k: np.where(have_atm, v, {"z": 10.0, "dens": 1.2, "ptem": 260.0, "tbot": 260.0}.get(k, 0.0))
                for k, v in a.items()}
        if self.skin == "energy_balance":
            sel = have_atm & (frac > 0)
            if sel.any():
                ts_eb = balanced_skin_temperature({k: v[sel] for k, v in safe.items()}, sw[sel],
                                                  np.asarray(inputs["Faxa_lwdn"])[sel], lat[sel])
                ts = ts.copy()
                ts[sel] = ts_eb
        f = atm_ice_fluxes(safe, ts)
        zero = np.zeros_like(ts)
        f = {k: np.where(have_atm, v, ts if k == "tref" else zero) for k, v in f.items()}
        alb = lambda v: np.where(domain, v, 0.0)  # noqa: E731
        exports = {
            "Si_ifrac": frac, "Si_t": ts, "Si_tref": f["tref"], "Si_qref": f["qref"],
            "Si_snowh": NOMINAL_SNOW_DEPTH * frac,
            "Si_avsdr": alb(ALB_VSDR), "Si_anidr": alb(ALB_NIDR), "Si_avsdf": alb(ALB_VSDF), "Si_anidf": alb(ALB_NIDF),
            "Faii_swnet": np.where(domain, sw, 0.0), "Faii_sen": f["sen"], "Faii_lat": f["lat"],
            "Faii_lwup": f["lwup"], "Faii_evap": f["evap"], "Faii_taux": f["taux"], "Faii_tauy": f["tauy"],
            "Fioi_melth": zero, "Fioi_meltw": zero, "Fioi_salt": zero, "Fioi_swpen": zero,
            "Fioi_taux": f["taux"], "Fioi_tauy": f["tauy"],
        }
        for name, view in outputs.items():
            if name not in exports:
                view[...] = 0.0
                continue
            v = exports[name]
            bad = int((~np.isfinite(v)).sum())
            if bad:
                raise RuntimeError(f"sea ice export {name} has {bad} non-finite values at {self.time}; a NaN "
                                   f"survives the coupler's ifrac weighting into every component")
            view[...] = v.reshape(view.shape)
        # What the ocean emulator needs to force Samudra with cell means (it was trained on EAM's): the
        # atmosphere over the whole cell, which x2o only carries weighted by open water (nothing under full
        # ice), and the ice's own surface fluxes (positive downward, per ice area).
        swdn = (np.asarray(inputs["Faxa_swvdr"]) + inputs["Faxa_swndr"] + inputs["Faxa_swvdf"] + inputs["Faxa_swndf"])
        self.surface_for_ocean = {
            "ifrac": frac, "lwdn": np.asarray(inputs["Faxa_lwdn"], dtype=np.float64).copy(), "swdn": swdn,
            "rain": np.asarray(inputs["Faxa_rain"], dtype=np.float64).copy(),
            "snow": np.asarray(inputs["Faxa_snow"], dtype=np.float64).copy(),
            "lat": exports["Faii_lat"], "sen": exports["Faii_sen"], "lwup": exports["Faii_lwup"],
            "have_atm": have_atm,
        }
        self.last_counts = {"domain": int(domain.sum()), "with_ice": int((frac > 0).sum()),
                            "no_atmosphere": int((domain & ~have_atm).sum())}

    # The ice has no state of its own (its fraction is the ocean's), so a restart restores nothing.
    def write_restart(self, path: str):
        with open(path, "w") as f:
            f.write("sea ice: stateless; its fraction is the ocean emulator's\n")

    def read_restart(self, path: str):
        pass

    def finalize(self):
        pass


def create_emulator(config: dict) -> SeaIce:
    return SeaIce(dict(config))


_ = (NLAT, NLON, NoLeapTime)  # grid conventions shared with the other adapters
