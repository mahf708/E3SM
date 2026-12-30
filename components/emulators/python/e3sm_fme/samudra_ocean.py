"""An fme Samudra ocean as a model for the emulator framework's Python backend.

The backend calls ``create_emulator(config)`` once and ``infer(inputs, outputs)`` once per coupling interval, with
numpy views keyed by coupler field name (x2o in, o2x out), each of shape ``(ncol,)`` over the global
``gauss180x360`` grid in latitude-major order (south to north, 0.5E eastwards), the order of Samudra's data.

Timing. Samudra steps 5 days. Its training data (``mpaso.hist.am.*5D``) are means over 5-day windows stamped at the
window's END, on multiples of 5 noleap days (since 0001-01-01, equivalently since 1940-01-01: 1995-01-01, -01-06,
...). One step from the state stamped ``T`` reads the mean atmosphere forcing over ``(T, T+5d]`` (fme's
``next_step_forcing_names``, built by ``TimeAugmentDataset`` ``window_mean`` and by the coupled stepper's
``_get_ocean_forcings``) and returns the state stamped ``T+5d``. As in SamudrACE (``stepping: window_close`` in the
prior art, ``emulators-master-wt/components/emulators/DESIGN.md``) the ocean steps when a window closes, on that
window's mean, and holds the new state until the next close.

The coupler calls every ``coupling_dt`` seconds (any divisor of 5 days). ``set_time`` gives the driver's clock. The
CPL7 cap calls once at initialisation (first exports) and then after each clock advance; the x2o fluxes handed over
at clock time ``t`` are the coupler's accumulation over the interval that just ended, ``(t - dt, t]`` (option
``input_interval: ending``, the default). With ``input_interval: starting`` a call at ``t`` covers ``[t, t + dt)``
instead (the atmosphere adapter's convention). Each call's interval is added to the open window's mean; on the call
whose interval ends a window the model takes one step and exports the new state. Calls whose interval lies before
the IC (the init call, in the default convention) only export. A second call at the same clock time (the cap's
initial call after a restart) only exports: it neither accumulates nor steps.

Forcing from x2o. CPL7 weights the ocean's fluxes by the open-water fraction ``afrac = 1 - Si_ifrac`` (``Faxa_*``
are ``afrac * a2x``; ``Foxx_lat/sen/lwup`` are ``afrac * xao``; ``Foxx_swnet = afrac * net + ifrac * Fioi_swpen``;
``Foxx_taux/y = afrac * xao + ifrac * Fioi_taux/y``, the stress on the ocean) and puts fluxes positive downward into
the ocean. Samudra was trained on EAM's cell means (positive upward for turbulent fluxes, ``TAUX`` the stress on the
atmosphere). Per call, with ``a = max(1 - Si_ifrac, ice_fraction_floor)``:

  =========================== =========================================================== =========================
  Samudra channel             formula (per call, then the window mean)                    exact?
  =========================== =========================================================== =========================
  TAUX, TAUY                  ``-Foxx_taux``, ``-Foxx_tauy``                              stress on the ocean, open
                                                                                          water + ice-ocean (not
                                                                                          unweighted, as EOCN)
  surface_precipitation_rate  ``(Faxa_rain + Faxa_snow) / a``  (kg/m2/s)                   exact for ``a`` >= floor
  frozen_precipitation_rate   ``Faxa_snow / a``                                           exact for ``a`` >= floor
  FLDS                        ``Faxa_lwdn / a``                                           exact for ``a`` >= floor
  FSDS                        ``Foxx_swnet / a / (1 - ocean_albedo)``                     approximate (albedo 0.06,
                                                                                          swpen under ice included)
  LHFLX (SHFLX, FLUS, FSNS)   ``-Foxx_lat / a`` (``-Foxx_sen / a``, ``-Foxx_lwup / a``,    open-water flux extended
                              ``Foxx_swnet / a``)                                         over the ice
  hfds                        ``max(Foxx_swnet, 0) + Faxa_lwdn + Foxx_lwup + Foxx_lat     exact: MPAS-O's own
                              + Foxx_sen + Fioi_melth + PFioi_bergh                       coupler import, the terms
                              - L_f (Faxa_snow + Foxx_rofi)``                             the training ``hfds`` sums
  =========================== =========================================================== =========================

Precipitation is clipped at zero after the mean. The unweighting is the prior art's measured choice (FSDS/FLDS
within 3% of EAM, against -22%/-28% without). Under (near) full ice x2o carries no atmosphere information at all
(``Faxa_* = 0``): the prior art measured Arctic FLDS 42 W/m2 against EAM's 151 this way. The cell mean over open
water and ice (prior-art ``cell_mean_forcing_sample``) needs the ice's own surface fluxes (``Faii_*``), which CPL7 does
not route to the ocean. ``hfds`` is exactly what MPAS-O sums from these same x2o fields (``ocn_comp_mct.F``;
``snowFluxLf = 3.337e5 * snowFlux`` in the training files), so the ocean heat content corrector closes its budget on
the flux the training ``hfds`` defines.

Exports (o2x), every call, from the held state: ``So_t`` = ``sst`` (K, floored at ``sst_floor``), ``So_s`` =
``salinityCoarsened_0`` (clamped to [0, 60]), ``So_u``/``So_v`` = ``velocity{Zonal,Meridional}Coarsened_0``,
``So_ssh`` = ``ssh``, ``So_dhdx``/``So_dhdy`` its slope on the sphere (centred differences, periodic in longitude, as
EOCN), ``Fioo_q`` = 0 (Samudra predicts its own sea ice and has no frazil/melt potential; the prior art's lesson: its
step already contains the ice's melt). Off Samudra's ocean mask (``mask_2d``): ``So_t`` = ``sst_floor``, ``So_s`` =
34.7, everything else 0, never NaN. Any Samudra output (``sst``, ``ocean_sea_ice_fraction``, ...) or window-mean
forcing channel (``FLDS``, ``hfds``, ...) can be requested by name as an extra output (NaN off the mask becomes 0).

Options (all strings, from ``emulator_config.yaml`` ``model.options``):
  checkpoint          fme training checkpoint (``.tar``) of a Samudra ocean
  initial_condition   comma-separated netCDF files (globs allowed) holding the IC on the grid: the member's
                      ``fmeDepthCoarsening5D``, ``fmeDerivedFields5D`` and ``fmeSeaiceDerivedFields5D`` files, or one
                      merged file. ``iceAreaTotal`` is read as ``ocean_sea_ice_fraction``; an ``sst`` in degC gets
                      +273.15 (the training config's ``add_scalar``). The record at ``start`` is used.
  static_file         netCDF with ``LANDFRAC`` and ``sea_surface_fraction`` (first record), e.g.
                      ``e3sm-hist-inputs/landfrac5d/landfrac5d.1995.nc``; not needed if the IC files carry them
  start               ISO time of the IC, e.g. ``1995-01-01T00:00:00``; must be a 5-day window stamp
  coupling_dt         coupler interval, s (default 1800); must divide 432000
  input_interval      ``ending`` (default) or ``starting``: which interval a call's x2o fluxes describe (above)
  freezing_excess_ramp ``start,end`` (K): cap the sea-ice fraction at 1 up to ``start`` above the freezing point of the
                      surface salinity, 0 from ``end``, linear between: an inference setting of the SamudrACE release
                      (2,8) that the checkpoint's own corrector does not carry. Empty (default): the checkpoint's.
  monthly_means       file name prefix: write monthly means of all Samudra outputs to <prefix>.YYYY-MM.nc
  use_ema             ``true`` (default) to use the EMA weights
  device              ``cuda`` (default if available) or ``cpu``
  seed                seed of fme's per-rollout random state, which drives the stochastic network (default 0)
  ice_fraction_floor  floor on ``1 - Si_ifrac`` when unweighting (default 0.01, as EOCN)
  ocean_albedo        albedo used to recover FSDS from net shortwave (default 0.06, as EOCN)
  sst_floor           K (default 271.35, shr_const_tkfrzsw); also So_t off the mask
"""

from __future__ import annotations

import datetime
import glob
import logging
import time

import numpy as np

from . import shared, trace

from .ace_atmosphere import NoLeapTime, _as_bool, ymd_tod

LOG = logging.getLogger("e3sm_fme")

NLAT, NLON = 180, 360
OCEAN_DT = 432000  # 5 days
LATENT_HEAT_FUSION = 3.337e5  # J/kg, shr_const_latice; MPAS-O's snowFluxLf / snowFlux in the training files
REARTH = 6.37122e6  # m, shr_const_rearth
LAND_SALINITY = 34.7
RESTART_VERSION = 1

#: Fields the ocean reads from x2o.
X2O_FIELDS = ("Foxx_taux", "Foxx_tauy", "Faxa_rain", "Faxa_snow", "Faxa_lwdn", "Foxx_swnet", "Foxx_lat",
              "Foxx_sen", "Foxx_lwup", "Fioi_melth", "PFioi_bergh", "Foxx_rofi", "Si_ifrac")
#: Fields the ocean writes to o2x.
O2X_FIELDS = ("So_t", "So_s", "So_u", "So_v", "So_ssh", "So_dhdx", "So_dhdy", "Fioo_q")
#: Forcing channels this adapter can build from x2o; a checkpoint may read any subset.
DERIVABLE_FORCING = ("TAUX", "TAUY", "surface_precipitation_rate", "frozen_precipitation_rate", "FLDS", "FSDS",
                     "FSNS", "LHFLX", "SHFLX", "FLUS", "hfds")
#: Time-constant inputs, read once from the IC or the static file.
STATIC_NAMES = ("LANDFRAC", "sea_surface_fraction")
CLIP_AT_ZERO = ("surface_precipitation_rate", "frozen_precipitation_rate", "FSDS")
IC_RENAME = {"iceAreaTotal": "ocean_sea_ice_fraction"}


def forcing_sample(x2o: dict[str, np.ndarray], ice_fraction_floor: float = 0.01,
                   ocean_albedo: float = 0.06, ice_surface: dict | None = None) -> dict[str, np.ndarray]:
    """One coupler call's Samudra forcing channels from x2o (formulas in the module docstring).

    With ``ice_surface`` (an emulated sea ice in this process, ``e3sm_fme.sea_ice``) the channels are cell means
    over open water and ice, as in Samudra's training data: downward radiation and precipitation over the whole
    cell from the ice's own imports (x2o has them only weighted by open water, so nothing under full ice), and the
    turbulent and upward longwave fluxes as ``x2o (open water, weighted) + ifrac * the ice's own flux``. Stress is
    already a cell mean in x2o; ``hfds`` stays MPAS-O's x2o sum.
    """
    ifrac = np.clip(x2o["Si_ifrac"], 0.0, 1.0)
    a = np.maximum(1.0 - ifrac, ice_fraction_floor)
    swnet = x2o["Foxx_swnet"]
    if ice_surface is not None:
        s = ice_surface
        fi = np.clip(s["ifrac"].reshape(ifrac.shape), 0.0, 1.0)
        # where the ice saw no atmosphere (the driver's first calls), fall back to unweighting x2o
        ok = s["have_atm"].reshape(ifrac.shape)
        rain, snow = s["rain"].reshape(ifrac.shape), s["snow"].reshape(ifrac.shape)
        cell = {
            "surface_precipitation_rate": rain + snow,
            "frozen_precipitation_rate": snow,
            "FLDS": s["lwdn"].reshape(ifrac.shape),
            "FSDS": s["swdn"].reshape(ifrac.shape),
            "LHFLX": -(x2o["Foxx_lat"] + fi * s["lat"].reshape(ifrac.shape)),
            "SHFLX": -(x2o["Foxx_sen"] + fi * s["sen"].reshape(ifrac.shape)),
            "FLUS": -(x2o["Foxx_lwup"] + fi * s["lwup"].reshape(ifrac.shape)),
        }
    else:
        ok, cell = None, {}
    out = {
        "TAUX": -x2o["Foxx_taux"],
        "TAUY": -x2o["Foxx_tauy"],
        "surface_precipitation_rate": (x2o["Faxa_rain"] + x2o["Faxa_snow"]) / a,
        "frozen_precipitation_rate": x2o["Faxa_snow"] / a,
        "FLDS": x2o["Faxa_lwdn"] / a,
        "FSDS": swnet / a / (1.0 - ocean_albedo),
        "FSNS": swnet / a,
        "LHFLX": -x2o["Foxx_lat"] / a,
        "SHFLX": -x2o["Foxx_sen"] / a,
        "FLUS": -x2o["Foxx_lwup"] / a,
        "hfds": (np.maximum(swnet, 0.0) + x2o["Faxa_lwdn"] + x2o["Foxx_lwup"] + x2o["Foxx_lat"] + x2o["Foxx_sen"]
                 + x2o["Fioi_melth"] + x2o["PFioi_bergh"]
                 - LATENT_HEAT_FUSION * (x2o["Faxa_snow"] + x2o["Foxx_rofi"])),
    }
    for n, v in cell.items():
        out[n] = np.where(ok, v, out[n])
    return out


def ssh_gradients(ssh: np.ndarray, lat_deg: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slope of ``ssh`` (nlat, nlon), m/m: centred differences on the sphere, periodic in longitude, one-sided at the
    first and last rows, ``cos(lat)`` floored at 1e-3, zero off the mask (EOCN's formula; ``ssh`` is 0 on land)."""
    nlat, nlon = ssh.shape
    lat = np.deg2rad(lat_deg)
    jp = np.minimum(np.arange(nlat) + 1, nlat - 1)
    jm = np.maximum(np.arange(nlat) - 1, 0)
    dy = (lat[jp] - lat[jm]) * REARTH
    dx = (2.0 * np.pi / nlon) * 2.0 * REARTH * np.maximum(np.cos(lat), 1.0e-3)
    dhdx = (np.roll(ssh, -1, axis=1) - np.roll(ssh, 1, axis=1)) / dx[:, None]
    dhdy = (ssh[jp, :] - ssh[jm, :]) / dy[:, None]
    ocean = mask >= 0.5
    return np.where(ocean, dhdx, 0.0), np.where(ocean, dhdy, 0.0)


def _open(path: str):
    import xarray as xr

    try:
        coder = xr.coders.CFDatetimeCoder(use_cftime=True)
        return xr.open_dataset(path, decode_times=coder)
    except AttributeError:  # older xarray
        return xr.open_dataset(path, use_cftime=True)


class SamudraOcean:
    def __init__(self, config: dict):
        import torch

        opts = {k: v for k, v in config.items()}
        self._torch = torch
        self.coupling_dt = float(opts.get("coupling_dt", 1800))
        if self.coupling_dt <= 0 or OCEAN_DT % self.coupling_dt:
            raise ValueError(f"coupling_dt {self.coupling_dt} does not divide Samudra's {OCEAN_DT} s step")
        self.input_interval = str(opts.get("input_interval", "ending")).strip().lower()
        if self.input_interval not in ("ending", "starting"):
            raise ValueError(f"input_interval must be 'ending' or 'starting', not {self.input_interval!r}")
        self.interval_offset = -self.coupling_dt if self.input_interval == "ending" else 0.0
        self.calls_per_step = int(OCEAN_DT // self.coupling_dt)
        self.device = opts.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = int(opts.get("seed", 0))
        self.ice_fraction_floor = float(opts.get("ice_fraction_floor", 0.01))
        self.ocean_albedo = float(opts.get("ocean_albedo", 0.06))
        self.sst_floor = float(opts.get("sst_floor", 271.35))
        # cell-mean forcing from an emulated sea ice in this process, when there is one
        self.cell_mean_forcing = _as_bool(opts.get("cell_mean_forcing", "true"))
        # "coupler": forcing from x2o (above); "atmosphere": ACE's own window-mean predictions, read from the ACE
        # model in this process, with hfds = FSNS + FLDS - FLUS - LHFLX - SHFLX - L_f * snow, as fme's coupled
        # stepper forces Samudra (ocean_forcings_from_atmosphere in the production SamudrACE configs)
        self.forcing_source = str(opts.get("forcing_source", "coupler"))
        if self.forcing_source not in ("coupler", "atmosphere"):
            raise ValueError(f"forcing_source must be coupler or atmosphere, not {self.forcing_source!r}")
        self.n_atmosphere_samples = 0
        self.checkpoint = opts["checkpoint"]
        self._load_stepper(self.checkpoint, _as_bool(opts.get("use_ema", "true")),
                           str(opts.get("freezing_excess_ramp", "") or ""))
        start = datetime.datetime.fromisoformat(opts["start"])
        self.start_seconds = NoLeapTime.seconds(*ymd_tod(start))
        if self.start_seconds % OCEAN_DT:
            raise ValueError(f"start {start} is not a 5-day window stamp (a multiple of 5 noleap days)")
        self._load_initial_condition(opts["initial_condition"], opts.get("static_file"), start)

        from fme.core.random_state import RandomState
        from fme.core.stepper_state import StepperState

        # fme's seeded rollout state (BatchData.with_seeded_random_state): a CPU generator, so draws do not depend
        # on the device or on anything else consuming the global RNG.
        self.stepper_state = StepperState(random_state=RandomState.from_seed(self.seed))
        self.state = {n: self._tensor(self.ic[n]) for n in self.prognostic_names}  # held, on the device
        self.time_seconds: float | None = None
        self.last_call: float | None = None  # clock time of the last call that was not a repeat
        self.window_start = self.start_seconds  # stamp of the held state; the open window is (start, start + 5d]
        self.sums = {n: np.zeros((NLAT, NLON)) for n in self.forcing_names}
        self.n_samples = 0
        self.last_forcing: dict[str, np.ndarray] = {}
        self.n_steps = 0
        self.step_seconds: list[float] = []
        self.monthly = None
        if opts.get("monthly_means"):
            from .monthly import MonthlyMeans

            self.monthly = MonthlyMeans(str(opts["monthly_means"]), self.latitudes()[:, 0], OCEAN_DT)
        self._set_exports()
        shared.register("ocn", self)  # the sea ice emulator reports this model's ice

    # ---------------------------------------------------------------- for the sea ice
    def ice_fraction(self) -> np.ndarray:
        """The held state's sea-ice fraction on the grid (NaN off the ocean)."""
        return self.state_numpy("ocean_sea_ice_fraction")

    def ocean_mask(self) -> np.ndarray:
        return self.ocean

    def latitudes(self) -> np.ndarray:
        return np.broadcast_to(np.asarray(self.lat).reshape(-1, 1) if np.ndim(self.lat) == 1 else self.lat,
                               (NLAT, NLON))

    # ---------------------------------------------------------------- setup
    def _corrector_with_ramp(self, path: str, ramp: str):
        """The checkpoint's corrector with the freezing ramp set (an fme override replaces the whole corrector)."""
        import copy

        from fme.ace.stepper.single_module import StepperOverrideConfig
        from fme.core.registry.corrector import CorrectorSelector

        state = self._torch.load(path, map_location="cpu", weights_only=False)["stepper"]
        corrector = copy.deepcopy(state["config"]["step"]["config"]["corrector"])
        ice = corrector["config"].get("sea_ice_fraction_correction")
        if ice is None:
            raise ValueError("freezing_excess_ramp: the checkpoint's corrector has no sea_ice_fraction_correction")
        ice["freezing_excess_ramp"] = [float(x) for x in ramp.split(",")]
        return StepperOverrideConfig(corrector=CorrectorSelector(type=corrector["type"], config=corrector["config"]))

    def _load_stepper(self, path: str, use_ema: bool, ramp: str = ""):
        from fme.ace.stepper.single_module import load_stepper

        trace.install_from_environment()
        override = self._corrector_with_ramp(path, ramp) if ramp else None
        self.stepper = load_stepper(path, override, use_ema_if_available=use_ema)
        for m in self.stepper.modules:
            m.to(self.device).eval()
            for p in m.parameters():
                p.requires_grad_(False)
        step_obj = self.stepper._step_obj
        self.input_names = sorted(step_obj.input_names)
        self.output_names = sorted(step_obj.output_names)
        self.prognostic_names = sorted(step_obj.prognostic_names)
        self.next_step_forcing_names = sorted(step_obj.next_step_forcing_names)
        self.next_step_input_names = sorted(step_obj.next_step_input_names)
        self.input_only_names = sorted(set(self.input_names) - set(self.output_names))
        unknown = set(self.input_only_names) - set(DERIVABLE_FORCING) - set(STATIC_NAMES)
        if unknown:
            raise ValueError(f"checkpoint needs input-only fields this bridge cannot supply: {sorted(unknown)}")
        not_next = (set(self.input_only_names) & set(DERIVABLE_FORCING)) - set(self.next_step_forcing_names)
        if not_next:
            raise ValueError(f"forcing {sorted(not_next)} is not a next-step forcing: the window-close timing "
                             "assumes every atmosphere forcing is the mean over the window being stepped")
        self.forcing_names = sorted(set(self.input_only_names) & set(DERIVABLE_FORCING))
        self.static_names = sorted(set(self.input_only_names) & set(STATIC_NAMES))
        masks = self.stepper.training_dataset_info.spatial_mask_provider
        mask_2d = masks.get_mask_tensor_for("sst")
        self.mask_2d = (np.ones((NLAT, NLON)) if mask_2d is None
                        else mask_2d.detach().cpu().numpy().astype(np.float64).reshape(NLAT, NLON))
        self.ocean = self.mask_2d >= 0.5
        # Each output's own mask (deep levels have smaller ones); outputs are NaN off it.
        self.output_masks = {}
        for n in self.prognostic_names:
            m = masks.get_mask_tensor_for(n)
            self.output_masks[n] = (np.ones((NLAT, NLON), bool) if m is None
                                    else m.detach().cpu().numpy().reshape(NLAT, NLON) >= 0.5)

    def _load_initial_condition(self, paths: str, static_file: str | None, start: datetime.datetime):
        files = []
        for pattern in (p.strip() for p in str(paths).split(",") if p.strip()):
            found = sorted(glob.glob(pattern))
            if not found:
                raise ValueError(f"initial_condition: no file matches {pattern}")
            files.extend(found)
        want = ymd_tod(start)
        need = set(self.prognostic_names) | set(self.static_names)
        ic: dict[str, np.ndarray] = {}
        lat = None
        for path in files:
            ds = _open(path)
            ds = ds.rename({k: v for k, v in IC_RENAME.items() if k in ds})
            names = [n for n in need - set(ic) if n in ds]
            if not names:
                continue
            if "time" in ds.dims:
                stamps = [ymd_tod(datetime.datetime(t.year, t.month, t.day, t.hour, t.minute)) for t in ds.time.values]
                if want not in stamps:
                    raise ValueError(f"start {start} is not a record of {path}")
                ds = ds.isel(time=stamps.index(want))
            if ds.sizes.get("lat") != NLAT or ds.sizes.get("lon") != NLON:
                raise ValueError(f"{path}: expected a {NLAT}x{NLON} grid")
            lat = ds.lat.values.astype(np.float64)
            for n in names:
                a = ds[n].values.astype(np.float32)  # fme reads float32 and converts units in float32
                if n == "sst" and "C" in str(ds[n].attrs.get("units", "")).replace("Celsius", "C"):
                    a = a + np.float32(273.15)
                ic[n] = a
        missing_static = [n for n in self.static_names if n not in ic]
        if missing_static:
            if not static_file:
                raise ValueError(f"no IC file carries {missing_static}; give static_file")
            ds = _open(static_file)
            if "time" in ds.dims:
                ds = ds.isel(time=0)
            for n in missing_static:
                ic[n] = ds[n].values.astype(np.float32)
        missing = sorted(need - set(ic))
        if missing:
            raise ValueError(f"the initial condition lacks {missing}")
        self.lat = lat
        # Off the ocean the files hold NaN; the network's input masking replaces it, so any finite value will do.
        self.ic = {n: np.nan_to_num(a) for n, a in ic.items()}
        self.static = {n: self._tensor(self.ic[n]) for n in self.static_names}

    def _tensor(self, a):
        return self._torch.as_tensor(np.ascontiguousarray(a), dtype=self._torch.float32, device=self.device)[None]

    # ---------------------------------------------------------------- framework hooks
    def set_time(self, ymd: int, tod: int):
        """The driver's clock at this call."""
        self.time_seconds = NoLeapTime.seconds(ymd, tod)

    def infer(self, inputs: dict, outputs: dict):
        if self.time_seconds is None:
            # No clock from the host: count calls from the IC.
            self.time_seconds = self.start_seconds if self.last_call is None else self.last_call + self.coupling_dt
        t = self.time_seconds
        if self.last_call is not None and abs(t - self.last_call) < 1e-6:
            pass  # a repeated call at the same time (the cap's initial call after a restart): export only
        else:
            if self.last_call is None:
                if abs(t - self.start_seconds) > 1e-6:
                    raise ValueError(f"first call at {NoLeapTime.ymd_tod(t)}, but the IC is at "
                                     f"{NoLeapTime.ymd_tod(self.start_seconds)}")
                lo, hi = t + self.interval_offset, t + self.interval_offset + self.coupling_dt
            else:
                gap = (t - self.last_call) / self.coupling_dt
                if gap < 1 - 1e-9 or abs(gap - round(gap)) > 1e-9 or (self.input_interval == "starting" and
                                                                       round(gap) != 1):
                    raise ValueError(f"call at {NoLeapTime.ymd_tod(t)} after one at "
                                     f"{NoLeapTime.ymd_tod(self.last_call)}: not a whole number of "
                                     f"{self.coupling_dt:g} s coupling intervals")
                # The driver skips the ocean's first run alarm on a startup and keeps accumulating, so a call
                # can stand for several intervals: (last call, t] when x2o describes the interval just ended.
                lo, hi = ((self.last_call, t) if self.input_interval == "ending"
                          else (t, t + self.coupling_dt))
            self._accumulate(lo, hi, inputs)
            self.last_call = t
        self._export(outputs)
        self.time_seconds = t + self.coupling_dt  # set again by set_time when the host has a clock

    def finalize(self):
        if self.step_seconds:
            LOG.info("samudra: %d steps, %.3f s per step (mean)", len(self.step_seconds), np.mean(self.step_seconds))

    # ---------------------------------------------------------------- stepping
    def _atmosphere_sample(self, lo: float) -> dict | None:
        """The emulated atmosphere's own window-mean fluxes at ``lo``, if they are what forces this ocean."""
        f = shared.get("atm").window_fluxes(lo) if self.forcing_source == "atmosphere" else None
        if f is None:
            return None
        hfds = (f["FSNS"] + f["FLDS"] - f["FLUS"] - f["LHFLX"] - f["SHFLX"]
                - 334000.0 * f["frozen_precipitation_rate"])  # fme config value
        return {n: hfds if n == "hfds" else f[n] for n in self.forcing_names}

    def close_window(self, ymd: int, tod: int) -> None:
        """For the sea ice, which the driver runs just before the ocean: if this time ends the ocean's 5-day window and
        the emulated atmosphere's fluxes complete it, take the step now, so that the new ice fraction reaches the
        atmosphere together with the new SST. Otherwise the ice would be one coupling interval behind, which for ACE is
        a whole 6 h step. The ocean's own call at this time then only exports."""
        t = NoLeapTime.seconds(ymd, tod)
        if (self.last_call is None or self.input_interval != "ending" or t <= self.last_call + 1e-6
                or abs(t - (self.window_start + OCEAN_DT)) > 1e-6 or t - self.last_call > self.coupling_dt + 1e-6
                or self._atmosphere_sample(self.last_call) is None):
            return
        self._accumulate(self.last_call, t, {})
        self.last_call = t

    def _accumulate(self, lo: float, hi: float, inputs: dict):
        """Add the interval ``(lo, hi]`` (whole coupling intervals) to the window means; step on each close."""
        if hi <= self.window_start + 1e-6:
            return  # before the IC (the init call): nothing to integrate
        lo = max(lo, self.window_start)
        sample = self._atmosphere_sample(lo)
        if sample is not None:
            self.n_atmosphere_samples += 1
        else:
            missing = [n for n in X2O_FIELDS if n not in inputs]
            if missing:
                raise ValueError(f"x2o lacks {missing}")
            x2o = {n: np.asarray(inputs[n], dtype=np.float64).reshape(NLAT, NLON) for n in X2O_FIELDS}
            ice = shared.peek("ice") if self.cell_mean_forcing else None
            surface = getattr(ice, "surface_for_ocean", None) if ice is not None else None
            sample = forcing_sample(x2o, self.ice_fraction_floor, self.ocean_albedo, surface)
        while lo < hi - 1e-6:
            close = self.window_start + OCEAN_DT
            seg = min(hi, close)
            weight = round((seg - lo) / self.coupling_dt)
            for n in self.forcing_names:
                self.sums[n] += weight * sample[n] if weight != 1 else sample[n]
            self.n_samples += weight
            lo = seg
            if seg >= close - 1e-6:
                if self.n_samples != self.calls_per_step:
                    raise ValueError(f"window ending {NoLeapTime.ymd_tod(close)} has "
                                     f"{self.n_samples} of {self.calls_per_step} coupler intervals")
                forcing = {n: self.sums[n] / self.n_samples for n in self.forcing_names}
                for n in CLIP_AT_ZERO:
                    if n in forcing:
                        forcing[n] = np.maximum(forcing[n], 0.0)
                self.step(forcing)
                self.last_forcing = forcing
                self.window_start += OCEAN_DT
                for n in self.forcing_names:
                    self.sums[n][...] = 0.0
                self.n_samples = 0

    def step(self, forcing: dict[str, np.ndarray]) -> dict:
        """One fme step from the held state with this window's mean forcing (numpy (nlat, nlon)), exactly as
        ``Stepper.predict_generator`` does it. Replaces the held state and returns it (tensors (1, nlat, nlon))."""
        torch = self._torch
        from fme.core.step.args import StepArgs

        window = {n: self._tensor(forcing[n]) for n in self.forcing_names}
        window.update(self.static)
        input_data = dict(self.state)
        for n in self.input_only_names:
            input_data[n] = window[n]
        next_step = {n: window[n] for n in self.next_step_input_names}
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            result = self.stepper.step(StepArgs(input=input_data, next_step_input_data=next_step,
                                                stepper_state=self.stepper_state))
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        self.step_seconds.append(time.perf_counter() - t0)
        self.stepper_state = result.stepper_state
        self.state = {n: result.output[n] for n in self.prognostic_names}
        self.n_steps += 1
        self._set_exports()
        if self.monthly is not None:  # this state is held until the next step
            fields = {n: self.state_numpy(n) for n in self.prognostic_names} | {n: forcing[n] for n in ("hfds",) if n in forcing}
            self.monthly.add(self.window_start + OCEAN_DT, fields)
        return self.state

    # ---------------------------------------------------------------- exports
    def state_numpy(self, name: str) -> np.ndarray:
        return self.state[name][0].double().cpu().numpy()

    def _set_exports(self):
        """o2x from the held state; done once per step since the state is held between steps."""
        state = {n: self.state_numpy(n) for n in self.prognostic_names}
        bad = [n for n, a in state.items() if not np.all(np.isfinite(a[self.output_masks[n]]))]
        if bad:
            j, i = np.argwhere(~np.isfinite(state[bad[0]]) & self.output_masks[bad[0]])[0]
            raise FloatingPointError(f"Samudra produced non-finite {bad} on the ocean, e.g. {bad[0]} at "
                                     f"lat index {j}, lon index {i} (step {self.n_steps})")
        on = self.ocean

        def field(name, fill):
            return np.where(on, state[name], fill)

        o2x = {
            "So_t": np.maximum(field("sst", self.sst_floor), self.sst_floor),
            "So_s": np.clip(field("salinityCoarsened_0", LAND_SALINITY), 0.0, 60.0),
            "So_u": field("velocityZonalCoarsened_0", 0.0),
            "So_v": field("velocityMeridionalCoarsened_0", 0.0),
            "So_ssh": field("ssh", 0.0),
            "Fioo_q": np.zeros((NLAT, NLON)),
        }
        o2x["So_dhdx"], o2x["So_dhdy"] = ssh_gradients(o2x["So_ssh"], self.lat, self.mask_2d)
        self.o2x = o2x
        self.diagnostics = {n: np.nan_to_num(a) for n, a in state.items()}

    def _export(self, outputs: dict):
        for name, view in outputs.items():
            if name in self.o2x:
                view[...] = self.o2x[name].reshape(view.shape)
            elif name in self.diagnostics:  # a Samudra output requested by name
                view[...] = self.diagnostics[name].reshape(view.shape)
            elif name in self.last_forcing:  # the last window's mean forcing, by channel name
                view[...] = self.last_forcing[name].reshape(view.shape)
            else:
                view[...] = 0.0

    # ---------------------------------------------------------------- restarts
    def write_restart(self, path: str):
        """Everything an exact continuation needs: the clock, the open window's sums, the held state, fme's stepper
        state (its random generator) and the global torch RNGs."""
        torch = self._torch
        payload = {
            "version": RESTART_VERSION,
            "checkpoint": self.checkpoint,
            "coupling_dt": self.coupling_dt,
            "input_interval": self.input_interval,
            "start_seconds": self.start_seconds,
            "last_call": self.last_call,
            "window_start": self.window_start,
            "n_samples": self.n_samples,
            "n_steps": self.n_steps,
            "sums": {n: a.copy() for n, a in self.sums.items()},
            "last_forcing": {n: a.copy() for n, a in self.last_forcing.items()},
            "state": {n: v.detach().cpu().clone() for n, v in self.state.items()},
            "stepper_state": None if self.stepper_state is None else self.stepper_state.to_state_dict(),
            "monthly": None if self.monthly is None else self.monthly.state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(payload, path)

    def read_restart(self, path: str):
        torch = self._torch
        from fme.core.stepper_state import StepperState

        p = torch.load(path, map_location="cpu", weights_only=False)
        if p.get("version") != RESTART_VERSION:
            raise ValueError(f"{path}: restart version {p.get('version')}, expected {RESTART_VERSION}")
        for key in ("coupling_dt", "input_interval"):
            if p[key] != getattr(self, key):
                raise ValueError(f"{path} was written with {key} = {p[key]}, this run has {getattr(self, key)}")
        if p["checkpoint"] != self.checkpoint:
            LOG.warning("restart %s was written with checkpoint %s, continuing with %s", path, p["checkpoint"],
                        self.checkpoint)
        self.start_seconds = p["start_seconds"]
        self.last_call = p["last_call"]
        self.window_start = p["window_start"]
        self.n_samples = p["n_samples"]
        self.n_steps = p["n_steps"]
        self.sums = {n: np.array(p["sums"][n], dtype=np.float64) for n in self.forcing_names}
        self.last_forcing = {n: np.asarray(a) for n, a in p["last_forcing"].items()}
        self.state = {n: v.to(self.device) for n, v in p["state"].items()}
        self.stepper_state = None if p["stepper_state"] is None else StepperState.from_state_dict(p["stepper_state"])
        if self.monthly is not None:
            self.monthly.restore(p.get("monthly"))
        torch.set_rng_state(p["torch_rng"])
        if p["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(p["cuda_rng"])
        self.time_seconds = None
        self._set_exports()


def create_emulator(config: dict) -> SamudraOcean:
    """Factory for the framework's Python backend."""
    return SamudraOcean(dict(config))
