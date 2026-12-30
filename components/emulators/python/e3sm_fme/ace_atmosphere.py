"""An fme (ACE) atmosphere as a model for the emulator framework's Python backend.

The backend calls ``create_emulator(config)`` once and ``infer(inputs, outputs)`` once per coupling interval, with
numpy views keyed by coupler field name (x2a in, a2x out), each of shape ``(ncol,)`` over the global
``gauss180x360`` grid in latitude-major order (south to north, 0.5E eastwards), the order of ACE's data.

Timing (see ``docs/atm-lnd-plan.md``): ACE steps 6 h; the coupler calls every ``coupling_dt`` seconds. ``set_time``
gives the start of the interval about to be integrated. On the call that opens a 6 h window the model takes one ACE
step from the state at the window start, with TS and the surface fractions from the coupler, and holds the result. On
every call it exports the state interpolated to the interval's midpoint and the window-mean fluxes, with shortwave put
back on the diurnal cycle.

Options (all strings, from ``emulator_config.yaml`` ``model.options``):
  checkpoint          fme training checkpoint (``.tar``)
  initial_condition   netCDF with the IC on the grid (an ``eam.h0`` file); its record at ``start`` is used
  start               ISO time of the IC, e.g. ``1995-01-01T00:00:00`` (must be a 6 h stamp in the file)
  co2_file            netCDF with ``co2vmr(time)`` (mol/mol); linearly interpolated
  coupling_dt         coupler interval, s (default 1800)
  use_ema             ``true`` (default) to use the EMA weights
  device              ``cuda`` (default if available) or ``cpu``
  seed                torch seed for the network's noise (default 0)
  solar_constant      W/m2 (default 1360.57, fitted to E3SMv3's SOLIN)
  orbit_year          year for Berger's elements if the driver gives no orbit (default 1990, E3SM's fixed year)
  land_ts             ``coupler`` (default): TS over land is the land model's (x2a Sx_t); ``self``: over land ACE
                      keeps its own TS (blended by land fraction in coastal cells, where Sx_t is already a merge),
                      while the land is still forced by ACE. An experiment that breaks the land-atmosphere feedback
                      to separate the land's response to ACE's forcing from the feedback through ACE. ``fme``: over
                      land and sea ice ACE keeps its own TS and only open water is prescribed, from the coupler's
                      So_t: ``TS = OCNFRAC * So_t + (1 - OCNFRAC) * TS_ace``, the blend ACE was trained with and the
                      one fme's own coupler applies.
  fractions           ``training`` (default): the land/ocean split of coastal cells is the one ACE was trained with
                      (LANDFRAC of the initial condition), and the coupler gives the ice's share of the ocean part;
                      ``coupler``: the coupler's own fractions
  monthly_means       file name prefix: write monthly means of all ACE outputs to <prefix>.YYYY-MM.nc (see monthly.py)
  forcing_file        an eam.h0 pattern with {year} and {month}: read SOLIN and CO2 from it, as fme's data loader does,
                      instead of computing the insolation and interpolating co2_file. For checks against fme.
  sw_partition        ``datm`` (default): datm's fixed shortwave bands; ``erbs``: direct/diffuse from the clearness
                      index (see surface.SurfaceOptions)
  aerosol_files       colon-separated monthly aerosol deposition files (datm's presaero variables, e.g. the CMIP6
                      historical and SSP2-4.5 files); exported as Faxa_bc*, Faxa_oc*, Faxa_dst*. ACE predicts no
                      deposition, and without these the land sees none (no aerosol darkening of snow).
"""

from __future__ import annotations

import datetime
import logging
import math

import numpy as np

from . import shared, trace
from .insolation import Insolation, Orbit
from .prescribed import AEROSOL_DEPOSITION, PrescribedMonthly
from .surface import A2X_FIELDS, SurfaceOptions, compute_surface_exports, surface_inputs_from_coupler

LOG = logging.getLogger("e3sm_fme")

NLAT, NLON = 180, 360
ACE_DT = 21600
SOLIN_OFFSET = 1800  # EAM's 6-hourly SOLIN is a mean of hourly radiation, half an hour late
#: Fields the atmosphere reads from x2a.
X2A_FIELDS = ("Sx_t", "So_t", "Sf_lfrac", "Sf_ofrac", "Sf_ifrac")
#: Fields the atmosphere writes to a2x beyond the surface physics.
A2X_EXTRA = ("Sa_co2diag", "Sa_co2prog")
#: Window-mean flux channels (held over the window, never interpolated: interpolating them cost -42 W/m2).
FLUX_NAMES = ("FLDS", "FSDS", "FSNS", "FSUS", "surface_precipitation_rate", "frozen_precipitation_rate",
              "LHFLX", "SHFLX", "FLUS", "FLUT", "FSUTOA", "TAUX", "TAUY", "DTENDTTW")
SURFACE_STATE = ("PS", "PHIS", "Tat2m", "Qat2m", "Uat10m", "Vat10m", "T_7", "STW_7", "U_7", "V_7")
COUPLED_INPUTS = ("TS", "LANDFRAC", "OCNFRAC", "ICEFRAC")


def _as_bool(s: str) -> bool:
    return str(s).strip().lower() in ("1", "true", "yes", "on")


def ymd_tod(t: datetime.datetime) -> tuple[int, int]:
    return t.year * 10000 + t.month * 100 + t.day, t.hour * 3600 + t.minute * 60 + t.second


class NoLeapTime:
    """Seconds since 0001-01-01 in the noleap calendar, and back."""

    _CUM = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])

    @classmethod
    def seconds(cls, ymd: int, tod: float) -> float:
        y, m, d = ymd // 10000, (ymd // 100) % 100, ymd % 100
        return ((y * 365 + cls._CUM[m - 1] + d - 1) * 86400.0) + tod

    @classmethod
    def ymd_tod(cls, seconds: float) -> tuple[int, int]:
        days, tod = divmod(int(round(seconds)), 86400)
        y, doy = divmod(days, 365)
        m = int(np.searchsorted(cls._CUM, doy, side="right"))
        return y * 10000 + m * 100 + (doy - cls._CUM[m - 1] + 1), tod


class AceAtmosphere:
    def __init__(self, config: dict):
        import torch  # noqa: F401  (imported here so the module can be inspected without torch)

        opts = {k: v for k, v in config.items()}
        self.coupling_dt = float(opts.get("coupling_dt", 1800))
        if ACE_DT % self.coupling_dt:
            raise ValueError(f"coupling_dt {self.coupling_dt} does not divide ACE's {ACE_DT} s step")
        self.calls_per_step = int(ACE_DT // self.coupling_dt)
        self.device = opts.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = int(opts.get("seed", 0))
        self.checkpoint_path = opts["checkpoint"]
        self._load_stepper(opts["checkpoint"], _as_bool(opts.get("use_ema", "true")))
        start = datetime.datetime.fromisoformat(opts["start"])
        self.start_seconds = NoLeapTime.seconds(*ymd_tod(start))
        self._load_initial_condition(opts["initial_condition"], start)
        self._load_co2(opts.get("co2_file"))
        self.insolation = Insolation(Orbit.for_year(int(opts.get("orbit_year", 1990))),
                                     self.lat2d, self.lon2d, s0=float(opts.get("solar_constant", 1360.57)))
        # replay: instead of stepping ACE, take each window's states and mean fluxes from E3SM's own 6-hourly output
        # (a file pattern with {year} and {month}, the training data's eam.h0 files). Everything downstream (surface
        # exports, diurnal shortwave, band split, aerosols, CO2) is unchanged, so a replay run isolates ACE's forcing.
        self.replay = str(opts.get("replay", "") or "")
        self._replay_cache: dict = {}
        self.land_ts = str(opts.get("land_ts", "coupler"))
        if self.land_ts not in ("coupler", "self", "fme"):
            raise ValueError(f"land_ts must be coupler, self or fme, not {self.land_ts!r}")
        self.fractions = str(opts.get("fractions", "training"))
        if self.fractions not in ("training", "coupler"):
            raise ValueError(f"fractions must be training or coupler, not {self.fractions!r}")
        self.monthly_prefix = str(opts.get("monthly_means", "") or "")
        self.monthly = None
        self.forcing_file = str(opts.get("forcing_file", "") or "")
        self.surface_options = SurfaceOptions(layer=str(opts.get("surface_layer", "near_surface")),
                                              reference_height=float(opts.get("reference_height", 10.0)),
                                              sw_partition=str(opts.get("sw_partition", "datm")))
        aerosol_files = [f for f in str(opts.get("aerosol_files", "")).split(":") if f]
        self.aerosols = (PrescribedMonthly(aerosol_files, AEROSOL_DEPOSITION, self.lat2d, self.lon2d)
                         if aerosol_files else None)
        self.time_seconds: float | None = None
        self.window_start: float | None = None
        self.state_lo = None  # state at the window start (dict of numpy (nlat, nlon))
        self.state_hi = None  # ACE's prediction at the window end
        self.fluxes = None    # window means over the window
        self.recent_fluxes: dict[float, dict] = {}  # the last two windows' fluxes, by window start (for the ocean)
        # fme's seeded rollout state, as its own inference seeds the atmosphere: a CPU generator, so the noise does not
        # depend on the device or on what else draws from torch's global generator (the ocean emulator, for one).
        from fme.core.random_state import RandomState
        from fme.core.stepper_state import StepperState

        self.stepper_state = StepperState(random_state=RandomState.from_seed(self.seed))
        self._shape_window: tuple | None = None  # (window start, its mean insolation), for the shortwave shape
        self.n_steps = 0
        self.last_counts: dict = {}
        torch.manual_seed(self.seed)
        shared.register("atm", self)  # an emulated ocean in this process may take ACE's own fluxes

    # ---------------------------------------------------------------- setup
    def _load_stepper(self, path: str, use_ema: bool):
        import torch
        from fme.ace.stepper.single_module import StepperOverrideConfig, load_stepper

        trace.install_from_environment()

        # No ocean: TS is prognostic, and the coupler's merged surface temperature replaces it each step.
        self.stepper = load_stepper(path, StepperOverrideConfig(ocean=None), use_ema_if_available=use_ema)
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
        known = set(COUPLED_INPUTS) | {"PHIS", "SOLIN", "global_mean_co2"}
        unknown = set(self.input_only_names) - known
        if unknown:
            raise ValueError(f"checkpoint needs input-only fields this bridge cannot supply: {sorted(unknown)}")
        self._torch = torch

    def _load_initial_condition(self, path: str, start: datetime.datetime):
        import xarray as xr

        ds = xr.open_dataset(path, decode_times=True, use_cftime=True)
        stamps = [ymd_tod(datetime.datetime(t.year, t.month, t.day, t.hour, t.minute)) for t in ds.time.values]
        want = ymd_tod(start)
        if want not in stamps:
            raise ValueError(f"start {start} is not a record of {path}")
        rec = ds.isel(time=stamps.index(want))
        if rec.sizes.get("lat") != NLAT or rec.sizes.get("lon") != NLON:
            raise ValueError(f"{path}: expected a {NLAT}x{NLON} grid")
        self.lat2d, self.lon2d = np.meshgrid(ds.lat.values, ds.lon.values, indexing="ij")
        need = set(self.prognostic_names) | set(COUPLED_INPUTS) | {"PHIS"}
        missing = sorted(n for n in need if n not in rec)
        if missing:
            raise ValueError(f"{path} lacks IC fields {missing}")
        ic = {n: np.nan_to_num(rec[n].values.astype(np.float64)) for n in need}
        self.phis = ic["PHIS"]
        self.ic = ic

    def _load_co2(self, path: str | None):
        if not path:
            self.co2_series = None
            return
        import xarray as xr

        ds = xr.open_dataset(path, use_cftime=True)
        self.co2_series = (
            np.array([NoLeapTime.seconds(*ymd_tod(datetime.datetime(t.year, t.month, t.day, t.hour)))
                      for t in ds.time.values]),
            ds["co2vmr"].values.astype(np.float64),
        )

    def co2(self, seconds: float) -> float:
        if self.co2_series is None:
            raise ValueError("this checkpoint reads global_mean_co2 but no co2_file was given")
        t, v = self.co2_series
        return float(np.interp(seconds, t, v))

    # ---------------------------------------------------------------- framework hooks
    def set_time(self, ymd: int, tod: int):
        """Start of the interval the next ``infer`` integrates."""
        self.time_seconds = NoLeapTime.seconds(ymd, tod)

    def infer(self, inputs: dict, outputs: dict):
        if self.time_seconds is None:
            # No clock from the host: count calls from the IC.
            self.time_seconds = self.start_seconds
        t = self.time_seconds
        if self.window_start is None or t >= self.window_start + ACE_DT - 1e-6:
            self._open_window(t, inputs)
        self._export(t, outputs)
        self.time_seconds = t + self.coupling_dt  # advanced again by set_time when the host has a clock

    def finalize(self):
        pass

    # ---------------------------------------------------------------- restarts
    def write_restart(self, path: str):
        """Everything later outputs depend on: the clock, the open window, fme's stepper state, the RNGs."""
        torch = self._torch
        state = {
            "format": 1,
            "checkpoint": self.checkpoint_path,
            "start_seconds": self.start_seconds,
            "time_seconds": self.time_seconds,
            "window_start": self.window_start,
            "state_lo": self.state_lo,
            "state_hi": self.state_hi,
            "fluxes": self.fluxes,
            "solin_toa": getattr(self, "solin_toa", None),
            "diagnostics": getattr(self, "diagnostics", None),
            "stepper_state": None if self.stepper_state is None else self.stepper_state.to_state_dict(),
            "n_steps": self.n_steps,
            "monthly": None if self.monthly is None else self.monthly.state(),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(state, path)

    def read_restart(self, path: str):
        torch = self._torch
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state.get("format") != 1:
            raise ValueError(f"{path}: unknown restart format {state.get('format')}")
        if state["checkpoint"] != self.checkpoint_path:
            raise ValueError(f"{path} was written by a run of {state['checkpoint']}, not {self.checkpoint_path}")
        # A branch run's configured start is the branch date, not the reference run's start: the restored
        # window and clock carry the time, so only the checkpoint has to match.
        self.solin_toa = state.get("solin_toa")
        for key in ("time_seconds", "window_start", "state_lo", "state_hi", "fluxes", "diagnostics",
                    "stepper_state", "n_steps"):
            setattr(self, key, state[key])
        if isinstance(self.stepper_state, dict):  # older restarts hold the object, or None (noise from the global RNG)
            from fme.core.stepper_state import StepperState

            # the generator's state must be on the CPU, wherever the file was mapped
            self.stepper_state = StepperState.from_state_dict({k: v.cpu() for k, v in self.stepper_state.items()})
            if self.stepper_state.corrector_state is not None:
                self.stepper_state = self.stepper_state.to_device()
        if self.monthly_prefix:
            self.monthly = self._new_monthly()
            self.monthly.restore(state.get("monthly"))
        torch.set_rng_state(state["rng_cpu"].cpu())
        if state["rng_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in state["rng_cuda"]])

    # ---------------------------------------------------------------- replay of E3SM's own atmosphere
    REPLAY_RENAME = {"PRECT": "surface_precipitation_rate", "PRECST": "frozen_precipitation_rate"}
    REPLAY_SCALE = {"surface_precipitation_rate": 1000.0, "frozen_precipitation_rate": 1000.0}  # m/s -> kg/m2/s

    def _replay_record(self, t: float) -> dict:
        """E3SM's record stamped at ``t`` (seconds): instantaneous state, and fluxes averaged over the 6 h ending
        there, renamed and scaled as fme's training config does."""
        rec = self._file_record(self.replay, t)
        names = set(self.prognostic_names) | set(FLUX_NAMES) | {"PRECT", "PRECST"}
        out = {}
        for n in names:
            if n in rec:
                m = self.REPLAY_RENAME.get(n, n)
                out[m] = np.nan_to_num(rec[n].values.astype(np.float64)) * self.REPLAY_SCALE.get(m, 1.0)
        return out

    def _file_record(self, pattern: str, t: float):
        """The record stamped ``t`` (seconds) of the monthly files ``pattern`` names with {year} and {month}."""
        import xarray as xr

        ymd, tod = NoLeapTime.ymd_tod(t)
        year, month = ymd // 10000, ymd // 100 % 100  # a month's file runs from 00Z on the 1st to 18Z on the last day
        key = (year, month)
        if key not in self._replay_cache:
            path = pattern.replace("{year}", f"{year:04d}").replace("{month}", f"{month:02d}")
            ds = xr.open_dataset(path, decode_times=True, use_cftime=True)
            stamps = {NoLeapTime.seconds(*ymd_tod(datetime.datetime(x.year, x.month, x.day, x.hour, x.minute))): i
                      for i, x in enumerate(ds.time.values)}
            self._replay_cache = {key: (ds, stamps)}  # one month at a time
        ds, stamps = self._replay_cache[key]
        if t not in stamps:
            raise ValueError(f"replay: no record at {ymd} {tod} in {year:04d}-{month:02d}")
        return ds.isel(time=stamps[t])

    # ---------------------------------------------------------------- for an emulated ocean in this process
    def window_fluxes(self, t: float) -> dict | None:
        """ACE's window-mean fluxes over the 6 h window containing the instant just after ``t`` (seconds), or None
        before ACE has stepped. An emulated ocean forced as fme's coupled stepper forces it reads these."""
        if self.window_start is not None and self.fluxes is not None and not self.recent_fluxes:
            self.recent_fluxes[self.window_start] = self.fluxes  # after a restart
        for ws, f in self.recent_fluxes.items():
            if ws - 1e-6 <= t < ws + ACE_DT - 1e-6:
                return f
        if not self.recent_fluxes:
            return None
        raise ValueError(f"ACE has no window containing {NoLeapTime.ymd_tod(t)} (windows from "
                         f"{[NoLeapTime.ymd_tod(k) for k in sorted(self.recent_fluxes)]})")

    # ---------------------------------------------------------------- stepping
    def _grid(self, a) -> np.ndarray:
        return np.asarray(a, dtype=np.float64).reshape(NLAT, NLON)

    def _training_fractions(self, coupled: dict, sst: np.ndarray) -> np.ndarray:
        """Put ACE's own land/ocean split into ``coupled``, keeping the coupler's ice as a share of its ocean.

        ACE learnt coasts from EAM's LANDFRAC, which reached this grid by way of ne30pg2; the coupler maps its ocean
        mesh here directly, and the two differ by more than 0.1 in about 6000 coastal cells. Under an emulated ocean
        everything off that ocean's mask is land, as fme's coupler has it. The few hundred coastal cells where the
        coupler has no ocean at all take the emulated ocean's own ice and SST. Returns the SST so completed."""
        ocean = shared.peek("ocn")
        land = np.clip(np.asarray(self.ic["LANDFRAC"], dtype=np.float64), 0.0, 1.0)
        water = coupled["OCNFRAC"] + coupled["ICEFRAC"]
        wet = water > 1.0e-6
        share = np.where(wet, coupled["ICEFRAC"] / np.where(wet, water, 1.0), 0.0)
        if ocean is not None and hasattr(ocean, "ice_fraction"):
            land = np.where(ocean.ocean_mask(), land, 1.0)
            share = np.where(wet, share, np.clip(np.nan_to_num(ocean.ice_fraction()), 0.0, 1.0))
            sst = np.where(wet, sst, ocean.o2x["So_t"])
        coupled["LANDFRAC"] = land
        coupled["ICEFRAC"] = share * (1.0 - land)
        coupled["OCNFRAC"] = np.clip(1.0 - land - coupled["ICEFRAC"], 0.0, 1.0)
        return sst

    def _open_window(self, t: float, inputs: dict):
        if self.window_start is None:
            if abs(t - self.start_seconds) > 1e-6:
                raise ValueError(f"first call at {NoLeapTime.ymd_tod(t)}, but the IC is at "
                                 f"{NoLeapTime.ymd_tod(self.start_seconds)}")
            state = {n: self.ic[n] for n in self.prognostic_names}
        else:
            if abs(t - (self.window_start + ACE_DT)) > 1e-6:
                raise ValueError("the coupler skipped part of a 6 h window")
            state = dict(self.state_hi)
        coupled = surface_inputs_from_coupler({k: self._grid(inputs[k]) for k in X2A_FIELDS},
                                              fallback_ts=state["TS"])
        if self.window_start is None and not np.any(self._grid(inputs["Sf_lfrac"]) + self._grid(inputs["Sf_ofrac"])):
            # The driver's init-time call: no fractions merged yet. Use the IC's.
            coupled = {k: self.ic[k] for k in COUPLED_INPUTS}
        sst = self._grid(inputs["So_t"])
        if self.fractions == "training":
            sst = self._training_fractions(coupled, sst)
        if self.land_ts == "self":
            # break the feedback: the land is forced by ACE but ACE does not see the land's surface temperature
            lf = coupled["LANDFRAC"]
            coupled["TS"] = lf * state["TS"] + (1.0 - lf) * coupled["TS"]
        elif self.land_ts == "fme":
            of = np.where(sst > 100.0, coupled["OCNFRAC"], 0.0)
            coupled["TS"] = of * sst + (1.0 - of) * state["TS"]
        state["TS"] = coupled["TS"]
        forcing_now = {"LANDFRAC": coupled["LANDFRAC"], "OCNFRAC": coupled["OCNFRAC"], "ICEFRAC": coupled["ICEFRAC"],
                       "PHIS": self.phis}
        if "global_mean_co2" in self.input_names:
            forcing_now["global_mean_co2"] = np.full_like(self.phis, self.co2(t))
        forcing_next = dict(forcing_now)
        forcing_next["SOLIN"] = self.insolation.window_mean(*NoLeapTime.ymd_tod(t), ACE_DT,
                                                            offset_seconds=SOLIN_OFFSET)
        if "global_mean_co2" in self.input_names:
            forcing_next["global_mean_co2"] = np.full_like(self.phis, self.co2(t + ACE_DT))
        if self.forcing_file:
            now, after = self._file_record(self.forcing_file, t), self._file_record(self.forcing_file, t + ACE_DT)
            forcing_next["SOLIN"] = after["SOLIN"].values.astype(np.float64)
            if "global_mean_co2" in self.input_names:
                forcing_now["global_mean_co2"] = np.full_like(self.phis, float(now["co2vmr"]))
                forcing_next["global_mean_co2"] = np.full_like(self.phis, float(after["co2vmr"]))
        if self.replay:
            lo, out = self._replay_record(t), self._replay_record(t + ACE_DT)
            state = {n: lo[n] for n in state if n in lo} | {n: v for n, v in state.items() if n not in lo}
        else:
            out = self.step(state, forcing_now, forcing_next)
        self.state_lo = state
        self.state_hi = {n: out[n] if n in out else state[n] for n in self.prognostic_names}
        self.fluxes = {n: out[n] for n in FLUX_NAMES if n in out}
        self.solin_toa = forcing_next["SOLIN"]  # the window-mean TOA insolation ACE's fluxes belong to
        self.diagnostics = out
        self.window_start = t
        self.recent_fluxes = {k: v for k, v in self.recent_fluxes.items() if k >= t - ACE_DT - 1e-6}
        self.recent_fluxes[t] = self.fluxes
        self.n_steps += 1
        if self.monthly_prefix:
            if self.monthly is None:
                self.monthly = self._new_monthly()
            # TS and the fractions as ACE was given them: its own TS is not what the coupled system has over land
            self.monthly.add(t, out | {k: coupled[k] for k in COUPLED_INPUTS} | {"SOLIN": self.solin_toa})

    def _new_monthly(self):
        from .monthly import MonthlyMeans

        return MonthlyMeans(self.monthly_prefix, self.lat2d[:, 0], ACE_DT)

    def step(self, state: dict, forcing_now: dict, forcing_next: dict) -> dict:
        """One fme step, exactly as ``Stepper.predict_generator`` does it. Arrays are (nlat, nlon) numpy."""
        torch = self._torch
        from fme.core.step.args import StepArgs

        def t(a):
            return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=self.device)[None]

        input_data = {n: t(state[n]) for n in self.prognostic_names}
        for n in self.input_only_names:
            input_data[n] = t(forcing_next[n] if n in self.next_step_forcing_names else forcing_now[n])
        next_step = {n: t(forcing_next[n]) for n in self.next_step_input_names}
        with torch.no_grad():
            result = self.stepper.step(StepArgs(input=input_data, next_step_input_data=next_step,
                                                stepper_state=self.stepper_state))
        self.stepper_state = result.stepper_state
        return {k: v[0].double().cpu().numpy() for k, v in result.output.items()}

    # ---------------------------------------------------------------- exports
    def _export(self, t: float, outputs: dict):
        mid = t + 0.5 * self.coupling_dt
        alpha = (mid - self.window_start) / ACE_DT
        state = {n: (1.0 - alpha) * self.state_lo[n] + alpha * self.state_hi[n]
                 for n in SURFACE_STATE if n in self.state_hi}
        state["PHIS"] = self.phis
        # Shortwave shape: mean insolation over this interval relative to the window, so the window total is kept.
        ymd, tod = NoLeapTime.ymd_tod(t)
        wymd, wtod = NoLeapTime.ymd_tod(self.window_start)
        # ACE's flux windows are EAM's, half an hour late (as SOLIN): shape with that geometry, on the same midpoint
        # grid for the interval and the window, so the 12 interval factors average to exactly 1 over the window.
        solin_now = self.insolation.window_mean(ymd, tod, self.coupling_dt, substeps=8, offset_seconds=SOLIN_OFFSET)
        if self._shape_window is None or self._shape_window[0] != self.window_start:
            self._shape_window = (self.window_start, self.insolation.window_mean(
                wymd, wtod, ACE_DT, substeps=8 * self.calls_per_step, offset_seconds=SOLIN_OFFSET))
        solin_window = self._shape_window[1]
        a2x, self.last_counts = compute_surface_exports(state, self.fluxes, solin_now, solin_window,
                                                        self.surface_options, toa_window=self.solin_toa)
        if "global_mean_co2" in self.input_names:
            co2_ppmv = 1.0e6 * self.co2(mid)
            a2x["Sa_co2diag"] = np.full_like(self.phis, co2_ppmv)
            a2x["Sa_co2prog"] = np.full_like(self.phis, co2_ppmv)
        if self.aerosols is not None:
            a2x.update(self.aerosols.at(mid))
        for name, view in outputs.items():
            if name in a2x:
                view[...] = a2x[name].reshape(view.shape)
            elif name in self.diagnostics:  # an ACE output requested by name (diagnostics through cpl7 or tests)
                view[...] = self.diagnostics[name].reshape(view.shape)
            else:
                view[...] = 0.0


def create_emulator(config: dict) -> AceAtmosphere:
    """Factory for the framework's Python backend."""
    options = dict(config)
    return AceAtmosphere(options)
