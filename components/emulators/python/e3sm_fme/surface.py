"""The state and fluxes an emulated atmosphere hands the coupler (a2x), and what it reads back (x2a).

Ported line for line from the Sept prototype (``emulatoratm/src/ace_surface.cpp`` on
``mahf708/emulators/coupled-emulators-master``), whose formulas are EATM's post-review ones, each measured against an
E3SM control before it was kept.
"""

from __future__ import annotations

import dataclasses

import numpy as np

# E3SM's shr_const values, so the coupler and this agree to the bit.
G = 9.80616
RGAS = 6.02214e26 * 1.38065e-23
RDAIR = RGAS / 28.966
CPDAIR = 1.00464e3
TKFRZ = 273.15
RHOFW = 1.000e3
# Interface between the lowest two layers of the 8-layer EAMv3 coarsening: p = AK_BOT + BK_BOT * PS
AK_BOT = 2328.474853515625
BK_BOT = 0.8722758889198303
# datm's fixed partition of downwelling shortwave into the coupler's bands.
FRAC_SWVDR, FRAC_SWNDR, FRAC_SWVDF, FRAC_SWNDF = 0.28, 0.31, 0.24, 0.17

#: a2x fields this module fills. Everything else in a2x is left zero.
A2X_FIELDS = (
    "Sa_z", "Sa_u", "Sa_v", "Sa_tbot", "Sa_ptem", "Sa_shum", "Sa_pbot", "Sa_pslv", "Sa_dens", "Sa_topo",
    "Faxa_lwdn", "Faxa_rainc", "Faxa_rainl", "Faxa_snowc", "Faxa_snowl",
    "Faxa_swndr", "Faxa_swvdr", "Faxa_swndf", "Faxa_swvdf", "Faxa_swnet",
)


def saturation_vapor_pressure(tk: np.ndarray, tk_bot: np.ndarray) -> np.ndarray:
    """datm's polynomial [Pa], over ice where ``tk_bot`` is below freezing; ``tk`` clamped to +-50 C."""
    t = np.clip(tk - TKFRZ, -50.0, 50.0)
    ice = 100.0 * (6.109177956 + t * (5.034698970e-01 + t * (1.886013408e-02 + t * (4.176223716e-04 + t * (
        5.824720280e-06 + t * (4.838803174e-08 + t * 1.838826904e-10))))))
    water = 100.0 * (6.107799961 + t * (4.436518521e-01 + t * (1.428945805e-02 + t * (2.650648471e-04 + t * (
        3.031240396e-06 + t * (2.034080948e-08 + t * 6.136820929e-11))))))
    return np.where(tk_bot < TKFRZ, ice, water)


def erbs_diffuse_fraction(kt: np.ndarray) -> np.ndarray:
    """Diffuse fraction of global horizontal shortwave from the clearness index (Erbs, Klein and Duffie 1982)."""
    kt = np.clip(kt, 0.0, 1.0)
    mid = 0.9511 - 0.1604 * kt + 4.388 * kt**2 - 16.638 * kt**3 + 12.336 * kt**4
    return np.where(kt <= 0.22, 1.0 - 0.09 * kt, np.where(kt <= 0.80, mid, 0.165))


@dataclasses.dataclass
class SurfaceOptions:
    #: ``near_surface``: the 2 m / 10 m diagnostics (Tat2m, Qat2m, Uat10m, Vat10m) at ``reference_height`` with
    #: pbot = PS (datm's JRA convention); ``lowest_level``: the lowest layer (T_7, STW_7, U_7, V_7) at its
    #: hypsometric mid-height.
    layer: str = "near_surface"
    reference_height: float = 10.0  # m, near_surface only
    #: ``datm``: datm's fixed partition of downwelling shortwave (41% diffuse, always); ``erbs``: the direct/diffuse
    #: split from the clearness index (surface over top-of-atmosphere window-mean shortwave, Erbs et al. 1982),
    #: with datm's visible shares within direct (0.28/0.59) and diffuse (0.24/0.41). The total is unchanged.
    sw_partition: str = "datm"
    cap_humidity: bool = True
    diurnal_shortwave: bool = True


def compute_surface_exports(state: dict[str, np.ndarray], fluxes: dict[str, np.ndarray],
                            solin_now: np.ndarray | None, solin_window: np.ndarray | None,
                            opt: SurfaceOptions = SurfaceOptions(),
                            toa_window: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], dict]:
    """a2x fields from the emulator's near-surface state and window-mean fluxes.

    ``state``: PS, PHIS, Tat2m, Qat2m, Uat10m, Vat10m (snapshots, already blended in time).
    ``fluxes``: FLDS, FSDS, surface_precipitation_rate, frozen_precipitation_rate (kg/m2/s), and FSUS or FSNS
    (window means). Returns the exports and counts of how often each guard fired.
    """
    counts = {}
    ps = state["PS"]
    if opt.layer == "near_surface":
        z = np.full_like(ps, opt.reference_height)
        u, v, tbot, q = state["Uat10m"], state["Vat10m"], state["Tat2m"], state["Qat2m"]
        pbot = ps
    elif opt.layer == "lowest_level":
        u, v, tbot, q = state["U_7"], state["V_7"], state["T_7"], state["STW_7"]
        pbot = 0.5 * (ps + (AK_BOT + BK_BOT * ps))
        tv = tbot * (1.0 + 0.608 * np.maximum(q, 0.0))
        z = (RDAIR * tv / G) * np.log(ps / pbot)
    else:
        raise ValueError(f"surface layer must be near_surface or lowest_level, not {opt.layer!r}")
    counts["negative_humidity"] = int((q < 0).sum())
    shum = np.maximum(q, 0.0)
    if opt.cap_humidity:
        e = saturation_vapor_pressure(tbot, tbot)
        qsat = 0.622 * e / np.maximum(pbot - 0.378 * e, 1.0)
        over = shum > qsat
        counts["capped_humidity"] = int(over.sum())
        shum = np.where(over, qsat, shum)

    out = {
        "Sa_z": z, "Sa_u": u, "Sa_v": v, "Sa_tbot": tbot, "Sa_shum": shum, "Sa_pbot": pbot, "Sa_pslv": ps,
        "Sa_topo": state["PHIS"] / G,
        "Sa_ptem": tbot * (ps / pbot) ** (RDAIR / CPDAIR),
        "Sa_dens": pbot / (RDAIR * tbot * (1.0 + 0.608 * shum)),
        "Faxa_lwdn": fluxes["FLDS"],
    }

    # Precipitation: no convective/large-scale split in the emulator.
    counts["negative_precip"] = int((fluxes["surface_precipitation_rate"] < 0).sum())
    precip = np.maximum(fluxes["surface_precipitation_rate"], 0.0)
    counts["negative_frozen"] = int((fluxes["frozen_precipitation_rate"] < 0).sum())
    snow = np.minimum(np.maximum(fluxes["frozen_precipitation_rate"], 0.0), precip)
    out["Faxa_rainc"] = np.zeros_like(ps)
    out["Faxa_snowc"] = np.zeros_like(ps)
    out["Faxa_snowl"] = snow
    out["Faxa_rainl"] = precip - snow

    # Shortwave: the window mean, back on the diurnal cycle (without it 13% landed on night cells).
    if opt.diurnal_shortwave:
        if solin_now is None or solin_window is None:
            raise ValueError("diurnal shortwave needs instantaneous and window-mean insolation")
        # Where the window has no sun, keep whatever shortwave the emulator predicted, spread evenly (it is ~0);
        # dropping it would break the window total.
        sunlit = solin_window > 1.0e-3
        factor = np.where(sunlit, solin_now / np.where(sunlit, solin_window, 1.0), 1.0)
    else:
        factor = np.ones_like(ps)
    fsds = fluxes["FSDS"]
    counts["negative_fsds"] = int((fsds < 0).sum())
    down = np.maximum(fsds, 0.0) * factor
    if opt.sw_partition == "datm":
        fdir_vis, fdir_nir, fdif_vis, fdif_nir = FRAC_SWVDR, FRAC_SWNDR, FRAC_SWVDF, FRAC_SWNDF
    elif opt.sw_partition == "erbs":
        if toa_window is None:
            raise ValueError("the erbs shortwave partition needs the window-mean top-of-atmosphere insolation")
        sun = toa_window > 1.0
        kt = np.where(sun, np.maximum(fsds, 0.0) / np.where(sun, toa_window, 1.0), 0.0)
        fd = erbs_diffuse_fraction(kt)
        vis_dir = FRAC_SWVDR / (FRAC_SWVDR + FRAC_SWNDR)
        vis_dif = FRAC_SWVDF / (FRAC_SWVDF + FRAC_SWNDF)
        fdir_vis, fdir_nir = (1 - fd) * vis_dir, (1 - fd) * (1 - vis_dir)
        fdif_vis, fdif_nir = fd * vis_dif, fd * (1 - vis_dif)
        counts["mean_diffuse_fraction_sunlit"] = float(fd[sun].mean()) if sun.any() else 0.0
    else:
        raise ValueError(f"sw_partition must be datm or erbs, not {opt.sw_partition!r}")
    out["Faxa_swvdr"] = down * fdir_vis
    out["Faxa_swndr"] = down * fdir_nir
    out["Faxa_swvdf"] = down * fdif_vis
    out["Faxa_swndf"] = down * fdif_nir
    if "FSUS" in fluxes:
        fsus = fluxes["FSUS"]
    elif "FSNS" in fluxes:
        fsus = fsds - fluxes["FSNS"]
    else:
        fsus = None
    if fsus is not None:
        net = down - np.maximum(fsus * factor, 0.0)
        counts["negative_swnet"] = int((net < 0).sum())
        out["Faxa_swnet"] = np.maximum(net, 0.0)
    else:
        out["Faxa_swnet"] = down
    return out, counts


def surface_inputs_from_coupler(x2a: dict[str, np.ndarray], fallback_ts: np.ndarray) -> dict[str, np.ndarray]:
    """ACE's coupled inputs from x2a: fractions, and TS from the merged surface temperature.

    ``Sx_t`` is zero where no surface component has reported yet (the driver's first call, before any merge);
    there the emulator's own TS is kept, so the network never sees 0 K.

    The land is what the ocean and ice leave of the cell, as the coupler's own surface temperature merge has it. With
    the land on its own grid ``Sf_lfrac`` is the land grid's fraction mapped here instead, and the three then sum to
    0.81 to 1.17 along coasts.
    """
    lfrac, ofrac, ifrac = (np.clip(x2a[k], 0.0, 1.0) for k in ("Sf_lfrac", "Sf_ofrac", "Sf_ifrac"))
    lfrac = np.where(lfrac + ofrac + ifrac > 0.0, np.clip(1.0 - ofrac - ifrac, 0.0, 1.0), lfrac)
    ts = np.where(x2a["Sx_t"] > 100.0, x2a["Sx_t"], fallback_ts)
    return {"LANDFRAC": lfrac, "OCNFRAC": ofrac, "ICEFRAC": ifrac, "TS": ts}
