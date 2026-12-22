"""Gates for the Samudra ocean bridge (run on a GPU node with the fme environment).

1. plumbing: the bridge, driven at the coupler's rate with x2o built so that each window's mean forcing equals given
   tensors (E3SM truth window means), reproduces fme's ``Stepper.predict_generator`` bit for bit over 4 windows,
   given the same forcing and seed.
2. restart: 3 windows straight through equal, bit for bit at every call, 1 window + restart + 7 calls + restart (in
   the middle of a window) + the rest, each restart read by a fresh object.
3. skill: 10 windows from the IC, forced through x2o with the coupler fields MPAS-O received (the member's 5-day
   ``mpaso`` flux means), against E3SM truth; the same model forced with EAM's own window means (what it was trained
   on); and persistence. Also how far each x2o-derived channel is from EAM's.

Usage: python test_samudra_bridge.py CHECKPOINT RUN_DIR STATIC_FILE START [GATES]
  RUN_DIR      the member's run directory (eam.h0, mpaso/mpassi 5D files), e.g. v3.LR.historical_0101.aigo/run
  STATIC_FILE  netCDF with LANDFRAC and sea_surface_fraction (landfrac5d.YYYY.nc)
  START        a 5-day stamp, e.g. 1995-01-01T00:00:00 (held out)
  GATES        comma-separated subset of plumbing,restart,skill (default all)
"""

import contextlib
import datetime
import glob
import sys
import time

import numpy as np
import torch
import xarray as xr

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
from e3sm_fme.samudra_ocean import (  # noqa: E402
    NLAT, NLON, O2X_FIELDS, OCEAN_DT, NoLeapTime, SamudraOcean, ymd_tod)

ckpt, run_dir, static_file, start = sys.argv[1:5]
gates = sys.argv[5].split(",") if len(sys.argv) > 5 else ["plumbing", "restart", "skill"]
CASE = glob.glob(f"{run_dir}/*.eam.h0.*.nc")[0].rsplit("/", 1)[1].split(".eam.h0.")[0]
t0 = NoLeapTime.seconds(*ymd_tod(datetime.datetime.fromisoformat(start)))
EAM = {"TAUX": "TAUX", "TAUY": "TAUY", "surface_precipitation_rate": "PRECT", "frozen_precipitation_rate": "PRECST",
       "FLDS": "FLDS", "FSDS": "FSDS", "LHFLX": "LHFLX"}
HFDS_TERMS = {"shortWaveHeatFlux": 1, "longWaveHeatFluxDown": 1, "longWaveHeatFluxUp": 1, "latentHeatFlux": 1,
              "sensibleHeatFlux": 1, "seaIceHeatFlux": 1, "icebergHeatFlux": 1, "snowFluxLf": -1,
              "iceRunoffFluxLf": -1}
results = {}


# ---------------------------------------------------------------- truth readers
def months(t_lo, t_hi):
    out = []
    for s in (t_lo, t_hi):
        ymd, _ = NoLeapTime.ymd_tod(s)
        out.append(f"{ymd // 10000:04d}-{(ymd // 100) % 100:02d}")
    return sorted(set(out))


def open_records(kind, t_lo, t_hi, names):
    """Records of a stream stamped in (t_lo, t_hi], as {name: (ntime, nlat, nlon) float32} and their stamps."""
    dss = [xr.open_dataset(f"{run_dir}/{CASE}.{kind}.{m}{'' if kind == 'eam.h0' else '.remapped'}.nc",
                           decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))[names] for m in months(t_lo, t_hi)]
    ds = xr.concat(dss, dim="time") if len(dss) > 1 else dss[0]
    secs = np.array([NoLeapTime.seconds(*ymd_tod(datetime.datetime(t.year, t.month, t.day, t.hour)))
                     for t in ds.time.values])
    sel = np.nonzero((secs > t_lo + 1e-6) & (secs <= t_hi + 1e-6))[0]
    return {n: ds[n].values[sel].astype(np.float32) for n in names}, secs[sel]


def eam_window_mean(t_end):
    """fme's window_mean of EAM over (t_end - 5d, t_end]: float32 mean of the 20 six-hourly records."""
    recs, secs = open_records("eam.h0", t_end - OCEAN_DT, t_end, list(set(EAM.values())))
    assert len(secs) == OCEAN_DT // 21600, len(secs)
    out = {}
    for n, src in EAM.items():
        a = torch.as_tensor(recs[src])
        if src in ("PRECT", "PRECST"):
            a = a * 1000.0  # training config: multiply_scalar 1000 (m/s -> kg/m2/s)
        out[n] = a.mean(dim=0).numpy()
    return out


def mpas_window(t_end):
    """The member's 5-day ocean/ice means stamped t_end (the window (t_end - 5d, t_end])."""
    names = sorted(set(HFDS_TERMS) | {"sst", "windStressZonal", "windStressMeridional", "rainFlux", "snowFlux",
                                      "iceRunoffFlux"})
    o, s = open_records("mpaso.hist.am.fmeDerivedFields5D", t_end - 1, t_end, names)
    i, _ = open_records("mpassi.hist.am.fmeSeaiceDerivedFields5D", t_end - 1, t_end, ["iceAreaTotal"])
    assert len(s) == 1
    w = {n: v[0] for n, v in o.items()}
    w["sst"] = w["sst"] + np.float32(273.15)
    w["ice"] = i["iceAreaTotal"][0]
    hfds = sum(np.float32(c) * w[n] for n, c in HFDS_TERMS.items())  # the training config's combine
    w["hfds"] = hfds
    return w


def x2o_from_forcing(f, ifrac, albedo=0.06):
    """x2o whose bridge forcing reproduces f (per call; constant within the window)."""
    a = 1.0 - ifrac
    g = {k: v.astype(np.float64) for k, v in f.items()}
    x = {
        "Si_ifrac": ifrac,
        "Foxx_taux": -g["TAUX"], "Foxx_tauy": -g["TAUY"],
        "Faxa_snow": a * g["frozen_precipitation_rate"],
        "Faxa_rain": a * (g["surface_precipitation_rate"] - g["frozen_precipitation_rate"]),
        "Faxa_lwdn": a * g["FLDS"],
        "Foxx_swnet": a * g["FSDS"] * (1.0 - albedo),
        "Foxx_lat": -a * g["LHFLX"],
        "Foxx_sen": np.zeros_like(a), "Foxx_lwup": np.zeros_like(a),
    }
    # hfds without cancellation error: the ice runoff cancels the snow, the ice melt cancels the radiative and
    # turbulent sum in the bridge's own order of summation, and the iceberg term carries the target exactly.
    x["Foxx_rofi"] = -x["Faxa_snow"]
    x["Fioi_melth"] = -(np.maximum(x["Foxx_swnet"], 0.0) + x["Faxa_lwdn"] + x["Foxx_lwup"] + x["Foxx_lat"]
                        + x["Foxx_sen"])
    x["PFioi_bergh"] = g["hfds"]
    return {k: np.ascontiguousarray(v.ravel()) for k, v in x.items()}


def x2o_from_mpas(w):
    """The coupler fields MPAS-O received, as 5-day means (its import: ocn_comp_mct.F)."""
    z = lambda a: np.nan_to_num(a.astype(np.float64))  # noqa: E731
    x = {"Foxx_taux": z(w["windStressZonal"]), "Foxx_tauy": z(w["windStressMeridional"]),
         "Faxa_rain": z(w["rainFlux"]), "Faxa_snow": z(w["snowFlux"]), "Faxa_lwdn": z(w["longWaveHeatFluxDown"]),
         "Foxx_swnet": z(w["shortWaveHeatFlux"]), "Foxx_lat": z(w["latentHeatFlux"]),
         "Foxx_sen": z(w["sensibleHeatFlux"]), "Foxx_lwup": z(w["longWaveHeatFluxUp"]),
         "Fioi_melth": z(w["seaIceHeatFlux"]), "PFioi_bergh": z(w["icebergHeatFlux"]),
         "Foxx_rofi": z(w["iceRunoffFlux"]), "Si_ifrac": np.clip(z(w["ice"]), 0.0, 1.0)}
    return {k: np.ascontiguousarray(v.ravel()) for k, v in x.items()}


def options(seed="7", dt="1800"):
    ic = ",".join(f"{run_dir}/{CASE}.{k}.{m}.remapped.nc" for m in months(t0, t0)
                  for k in ("mpaso.hist.am.fmeDepthCoarsening5D", "mpaso.hist.am.fmeDerivedFields5D",
                            "mpassi.hist.am.fmeSeaiceDerivedFields5D"))
    return {"checkpoint": ckpt, "initial_condition": ic, "static_file": static_file, "start": start, "seed": seed,
            "coupling_dt": dt}


def drive(bridge, x2o_for_call, n_calls, out_names, first_call=0, record=None):
    """Call the bridge at the coupler's rate: call c at t0 + c dt (call 0 is the cap's init call)."""
    ncol = NLAT * NLON
    outs = {n: np.zeros(ncol) for n in out_names}
    for c in range(first_call, first_call + n_calls):
        bridge.set_time(*NoLeapTime.ymd_tod(t0 + c * bridge.coupling_dt))
        bridge.infer(x2o_for_call(c), outs)
        if record is not None:
            record[c] = {k: v.copy() for k, v in outs.items()}
    return outs


class NoOpt:
    def autocast(self):
        return contextlib.nullcontext()

    def checkpoint(self, module, step):
        return module

    def detach_if_using_gradient_accumulation(self, s):
        return s


def same(a, b):
    """Bitwise equality with NaN in the same places, and the max |a - b| where both are finite."""
    a, b = np.asarray(a), np.asarray(b)
    eq = np.array_equal(a, b, equal_nan=True)
    fin = np.isfinite(a) & np.isfinite(b)
    return eq, float(np.abs(a[fin] - b[fin]).max()) if fin.any() else 0.0


bridge = SamudraOcean(options())
print(f"bridge: {len(bridge.prognostic_names)} prognostic, forcing {bridge.forcing_names}, "
      f"static {bridge.static_names}, next-step inputs {bridge.next_step_input_names}, device {bridge.device}")
area = np.cos(np.deg2rad(bridge.lat))[:, None] * bridge.mask_2d
area = area / area.sum()

# ---------------------------------------------------------------- 1. plumbing
if "plumbing" in gates:
    n_win = 4
    forcing, ifracs = [], []
    for k in range(1, n_win + 1):
        f = eam_window_mean(t0 + k * OCEAN_DT)
        w = mpas_window(t0 + k * OCEAN_DT)
        f["hfds"] = np.nan_to_num(w["hfds"])
        for n in ("surface_precipitation_rate", "frozen_precipitation_rate", "FSDS"):
            f[n] = np.maximum(f[n], 0)  # the bridge clips these after the mean
        forcing.append({n: f[n].astype(np.float32) for n in bridge.forcing_names})
        ifracs.append(np.clip(np.nan_to_num(w["ice"]).astype(np.float64), 0.0, 0.9))  # 1 - ifrac above the floor
    x2o_win = [x2o_from_forcing(f, i) for f, i in zip(forcing, ifracs)]
    cpw = bridge.calls_per_step
    steps, held, closes = [], [], []

    def x2o_for_call(c):
        return x2o_win[min(max(c - 1, 0) // cpw, n_win - 1)]  # call c covers (t0 + (c-1) dt, t0 + c dt]

    ncol = NLAT * NLON
    outs = {n: np.zeros(ncol) for n in (*O2X_FIELDS, "sst")}
    forcing_ok = True
    for c in range(n_win * cpw + 1):
        bridge.set_time(*NoLeapTime.ymd_tod(t0 + c * bridge.coupling_dt))
        before = bridge.n_steps
        bridge.infer(x2o_for_call(c), outs)
        if bridge.n_steps != before:
            steps.append({n: bridge.state[n][0].cpu().numpy().copy() for n in bridge.prognostic_names})
            closes.append(c)
            k = len(steps) - 1
            for n in bridge.forcing_names:  # the window mean the bridge built equals the given tensor
                diff = bridge.last_forcing[n].astype(np.float32) != forcing[k][n]
                if diff.any():
                    d = np.abs(bridge.last_forcing[n] - forcing[k][n])
                    print(f"  window {k} {n}: bridge mean != given forcing at {int((diff & bridge.ocean).sum())} "
                          f"ocean cells (max |d| {d[bridge.ocean].max():.2e}), {int((diff & ~bridge.ocean).sum())} "
                          f"land cells (max |d| {d[~bridge.ocean].max():.2e})")
                    forcing_ok &= not (diff & bridge.ocean).any()
        held.append(outs["So_t"].copy())
    print(f"bridge: {len(steps)} steps over {n_win * cpw + 1} calls, at calls {closes} "
          f"({cpw} per window, coupling dt {bridge.coupling_dt:g} s)")
    def so_t(sst):  # the bridge's So_t from a float32 SST
        return np.maximum(np.where(bridge.ocean, sst.astype(np.float64), bridge.sst_floor), bridge.sst_floor).ravel()

    hold_ok = (all(np.array_equal(held[c], so_t(bridge.ic["sst"])) for c in range(closes[0]))
               and np.array_equal(held[closes[0]], so_t(steps[0]["sst"])))
    print(f"exports hold the IC until the first window closes, then step 1: {hold_ok}; "
          f"window means equal the given tensors: {forcing_ok}")

    from fme.core.random_state import RandomState
    from fme.core.stepper_state import StepperState

    ref = bridge  # same weights; predict_generator runs from its own IC and a fresh seeded random state
    dev = ref.device

    def T(a):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)

    fdict = {}
    for n in ref.input_only_names:
        if n in ref.static_names:
            frames = [ref.ic[n]] * (n_win + 1)
        else:  # next-step forcing: record k holds the mean over the window ending at k
            frames = [np.full((NLAT, NLON), np.nan, np.float32)] + [forcing[k][n] for k in range(n_win)]
        fdict[n] = T(np.stack(frames))[None]
    ic = {n: T(ref.ic[n])[None, None] for n in ref.prognostic_names}
    ref_steps = []
    t_ref = time.perf_counter()
    with torch.no_grad():
        for result in ref.stepper.predict_generator(
                ic, fdict, n_win, NoOpt(), labels=None,
                stepper_state=StepperState(random_state=RandomState.from_seed(int(ref.seed)))):
            ref_steps.append({n: result.output[n][0].cpu().numpy().copy() for n in ref.prognostic_names})
    worst, all_eq = 0.0, True
    for k, (a, b) in enumerate(zip(steps, ref_steps)):
        for n in b:
            eq, d = same(a[n], b[n])
            all_eq &= eq
            worst = max(worst, d)
            if not eq:
                print(f"  step {k} {n}: max |bridge - fme| = {d:.3e}")
    ok = all_eq and worst == 0 and len(steps) == n_win and hold_ok and forcing_ok
    results["plumbing"] = ok
    print(f"GATE 1 bit-for-bit vs fme predict_generator over {n_win} windows: {'PASS' if ok else 'FAIL'} "
          f"(max |diff| {worst:.3e}, {len(bridge.prognostic_names)} fields x {n_win} steps)")

# ---------------------------------------------------------------- 2. restart
if "restart" in gates:
    import tempfile

    dt = "10800"  # 40 calls per window
    rng = np.random.default_rng(0)
    base = [x2o_from_mpas(mpas_window(t0 + k * OCEAN_DT)) for k in (1, 2, 3)]
    wiggle = rng.uniform(0.8, 1.2, size=200)

    def x2o_for_call(c, cpw=OCEAN_DT // 10800):
        x = base[min(max(c - 1, 0) // cpw, 2)]
        s = wiggle[c % len(wiggle)]  # varies within the window, so the partial sums matter
        return {k: (v if k == "Si_ifrac" else v * s) for k, v in x.items()}

    names = (*O2X_FIELDS, "sst", "ocean_sea_ice_fraction", "iceVolumeTotal", "FLDS", "hfds", "TAUX")
    cpw = OCEAN_DT // 10800
    n_calls = 3 * cpw + 1
    a_rec, b_rec = {}, {}
    drive(SamudraOcean(options(dt=dt)), x2o_for_call, n_calls, names, record=a_rec)
    with tempfile.TemporaryDirectory() as tmp:
        r1, r2 = f"{tmp}/r1.pt", f"{tmp}/r2.pt"
        b = SamudraOcean(options(dt=dt))
        drive(b, x2o_for_call, cpw + 1, names, record=b_rec)  # through window 1's close (call cpw)
        b.write_restart(r1)
        c = SamudraOcean(options(dt=dt))
        c.read_restart(r1)
        drive(c, x2o_for_call, 1, names, first_call=cpw, record=b_rec)  # the cap's repeat call after a restart
        drive(c, x2o_for_call, 7, names, first_call=cpw + 1, record=b_rec)  # 7 calls into window 2
        c.write_restart(r2)
        d = SamudraOcean(options(dt=dt))
        d.read_restart(r2)
        drive(d, x2o_for_call, 1, names, first_call=cpw + 7, record=b_rec)
        drive(d, x2o_for_call, n_calls - (cpw + 8), names, first_call=cpw + 8, record=b_rec)
        steps = d.n_steps
    bad = [(c_, n) for c_ in range(n_calls) for n in names if not np.array_equal(a_rec[c_][n], b_rec[c_][n])]
    ok = not bad and steps == 3
    results["restart"] = ok
    print(f"GATE 2 restart (at window 1's close, then 7 calls into window 2; repeat call after each): "
          f"{'PASS' if ok else 'FAIL'} ({n_calls} calls x {len(names)} fields compared, {len(bad)} differ, "
          f"{steps} steps)")
    for c_, n in bad[:10]:
        print(f"  call {c_} {n}: max diff {np.abs(a_rec[c_][n] - b_rec[c_][n]).max():.3e}")

# ---------------------------------------------------------------- 3. skill
if "skill" in gates:
    n_win = 10
    dt = "21600"
    x2o = SamudraOcean(options(dt=dt))
    eam = SamudraOcean(options(dt=dt))
    wins = [mpas_window(t0 + k * OCEAN_DT) for k in range(1, n_win + 1)]
    cpw = x2o.calls_per_step
    x2o_win = [x2o_from_mpas(w) for w in wins]
    ic_sst, ic_ice = x2o.ic["sst"], x2o.ic["ocean_sea_ice_fraction"]
    ocean = x2o.ocean

    def rmse(a, b):
        r = np.where(ocean, a - b, 0.0)
        return float(np.sqrt((area * r * r).sum()))

    def mae(a, b):
        return float((area * np.abs(np.where(ocean, a - b, 0.0))).sum())

    chan_err = {n: [] for n in [*EAM, "hfds"]}
    print(f"{'window':>8s} {'end':>10s} | SST RMSE K: x2o   EAM   persist | ice-frac MAE: x2o    EAM    persist "
          f"| ice-area 1e12 m2: truth x2o EAM")
    outs = {n: np.zeros(NLAT * NLON) for n in O2X_FIELDS}
    x2o.set_time(*NoLeapTime.ymd_tod(t0))
    x2o.infer(x2o_win[0], outs)  # init call: export only
    earth = 4 * np.pi * 6.37122e6 ** 2 * area
    rows = []
    t_calls = []
    for k in range(n_win):
        for c in range(1, cpw + 1):
            x2o.set_time(*NoLeapTime.ymd_tod(t0 + (k * cpw + c) * x2o.coupling_dt))
            tc = time.perf_counter()
            x2o.infer(x2o_win[k], outs)
            t_calls.append(time.perf_counter() - tc)
        t_end = t0 + (k + 1) * OCEAN_DT
        f_eam = eam_window_mean(t_end)
        f_eam["hfds"] = np.nan_to_num(wins[k]["hfds"])
        eam.step({n: f_eam[n] for n in eam.forcing_names})
        for n in chan_err:  # how far the x2o-derived channel is from EAM's own window mean (and MPAS's hfds)
            d = x2o.last_forcing[n] - f_eam[n]
            ice = np.nan_to_num(wins[k]["ice"]) > 0.15
            chan_err[n].append(((area * d).sum(), np.sqrt((area * d * d).sum()),
                                np.sqrt((area * ice * d * d).sum() / max((area * ice).sum(), 1e-12)),
                                np.sqrt((area * ~ice * d * d).sum() / (area * ~ice).sum()),
                                np.sqrt((area * f_eam[n] ** 2).sum())))
        truth_sst, truth_ice = np.nan_to_num(wins[k]["sst"]), np.nan_to_num(wins[k]["ice"])
        a_sst, a_ice = x2o.state_numpy("sst"), x2o.state_numpy("ocean_sea_ice_fraction")
        e_sst, e_ice = eam.state_numpy("sst"), eam.state_numpy("ocean_sea_ice_fraction")
        row = (rmse(a_sst, truth_sst), rmse(e_sst, truth_sst), rmse(ic_sst, truth_sst),
               mae(a_ice, truth_ice), mae(e_ice, truth_ice), mae(ic_ice, truth_ice),
               (earth * np.where(ocean, truth_ice, 0)).sum() / 1e12, (earth * np.where(ocean, a_ice, 0)).sum() / 1e12,
               (earth * np.where(ocean, e_ice, 0)).sum() / 1e12)
        rows.append(row)
        ymd, _ = NoLeapTime.ymd_tod(t_end)
        print(f"{k + 1:8d} {ymd:10d} | {row[0]:15.3f} {row[1]:5.3f} {row[2]:7.3f} | {row[3]:16.4f} {row[4]:6.4f} "
              f"{row[5]:7.4f} | {row[6]:6.2f} {row[7]:6.2f} {row[8]:6.2f}")
    print("x2o-derived channel vs EAM window mean (hfds vs MPAS's), ocean-area weighted, mean over windows:")
    print(f"  {'channel':28s} {'bias':>10s} {'rmse':>10s} {'rmse ice>.15':>12s} {'rmse open':>10s} {'rms EAM':>10s}")
    for n, v in chan_err.items():
        m = np.mean(np.array(v), axis=0)
        print(f"  {n:28s} {m[0]:10.4g} {m[1]:10.4g} {m[2]:12.4g} {m[3]:10.4g} {m[4]:10.4g}")
    last = rows[-1]
    ok = last[0] < last[2] and all(np.isfinite(r).all() for r in np.array(rows))
    results["skill"] = ok
    print(f"GATE 3 skill: after {n_win} windows SST RMSE {last[0]:.3f} K (x2o) / {last[1]:.3f} K (EAM-forced) vs "
          f"persistence {last[2]:.3f} K; ice MAE {last[3]:.4f} / {last[4]:.4f} vs {last[5]:.4f}: "
          f"{'PASS' if ok else 'FAIL'}")
    st = np.array(x2o.step_seconds + eam.step_seconds)
    print(f"timing: Samudra step {st[1:].mean() * 1e3:.1f} ms mean, {st[1:].min() * 1e3:.1f} ms min over {len(st) - 1}"
          f" steps (first {st[0] * 1e3:.0f} ms) on {x2o.device}; coupler call without a step "
          f"{np.median(t_calls) * 1e3:.2f} ms median")

print("summary:", results)
sys.exit(0 if all(results.values()) else 1)
