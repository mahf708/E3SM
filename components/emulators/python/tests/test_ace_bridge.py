"""Gates for the ACE bridge (run on a GPU node with the fme environment).

1. Plumbing: the bridge, driven at the coupler's 30 min rate with its own TS fed back as Sx_t, reproduces fme's
   ``Stepper.predict_generator`` bit for bit, given the same forcing and seed.
2. Skill sanity: the bridge's 1-day forecast against E3SM truth (held-out 1995), with computed vs truth SOLIN.

Usage: python test_ace_bridge.py CHECKPOINT H0_FILE START CO2_FILE [N_STEPS]
"""

import sys

import numpy as np
import torch
import xarray as xr

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
from e3sm_fme.ace_atmosphere import ACE_DT, NLAT, NLON, X2A_FIELDS, AceAtmosphere, NoLeapTime, ymd_tod  # noqa

ckpt, h0, start, co2 = sys.argv[1:5]
n_steps = int(sys.argv[5]) if len(sys.argv) > 5 else 8
opts = {"checkpoint": ckpt, "initial_condition": h0, "start": start, "co2_file": co2, "seed": "7"}

# ---------------------------------------------------------------- bridge, at the coupler's rate
bridge = AceAtmosphere(opts)
ncol = NLAT * NLON
lfrac = bridge.ic["LANDFRAC"].ravel().copy()
ofrac = bridge.ic["OCNFRAC"].ravel().copy()
ifrac = bridge.ic["ICEFRAC"].ravel().copy()
names = ["Sa_tbot", "Faxa_swvdr", "Faxa_lwdn", "Faxa_rainl", "Faxa_snowl", "Sa_co2diag"]
outs = {n: np.zeros(ncol) for n in names}
bridge_steps, swvdr_sum = [], np.zeros(ncol)
t0 = bridge.start_seconds
for call in range(n_steps * bridge.calls_per_step):
    ts = bridge.ic["TS"] if bridge.state_hi is None else bridge.state_hi["TS"]
    x2a = {"Sx_t": ts.ravel().copy(), "So_t": ts.ravel().copy(),
           "Sf_lfrac": lfrac, "Sf_ofrac": ofrac, "Sf_ifrac": ifrac}
    bridge.set_time(*NoLeapTime.ymd_tod(t0 + call * bridge.coupling_dt))
    before = bridge.n_steps
    bridge.infer(x2a, outs)
    if bridge.n_steps != before:
        bridge_steps.append({k: v.copy() for k, v in bridge.diagnostics.items()})
    if call < bridge.calls_per_step:
        swvdr_sum += outs["Faxa_swvdr"]
print(f"bridge: {len(bridge_steps)} ACE steps over {n_steps * bridge.calls_per_step} coupler calls")

# Window total of the diurnal shortwave equals the window mean (the shape conserves energy).
fsds0 = np.maximum(bridge_steps[0]["FSDS"].ravel(), 0.0) * 0.28
err = np.abs(swvdr_sum / bridge.calls_per_step - fsds0).max()
print(f"diurnal shortwave conserves the 6 h mean: max err {err:.3e} W/m2")
assert err < 1e-6 * max(1.0, fsds0.max()), err

# ---------------------------------------------------------------- fme reference
ref = AceAtmosphere(opts)  # same weights, same seed reset in __init__
dev = ref.device


def T(a):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)


forcing = {}
for n in ref.input_only_names:
    frames = []
    for k in range(n_steps + 1):
        tk = t0 + k * ACE_DT
        if n == "SOLIN":  # SOLIN at record k is the mean over the window ending at k
            frames.append(ref.insolation.window_mean(*NoLeapTime.ymd_tod(tk - ACE_DT), ACE_DT, offset_seconds=1800))
        elif n == "global_mean_co2":
            frames.append(np.full((NLAT, NLON), ref.co2(tk)))
        elif n == "PHIS":
            frames.append(ref.phis)
        else:
            frames.append(ref.ic[n])
    forcing[n] = T(np.stack(frames))[None]
for n in ref.next_step_input_names:
    if n not in forcing:
        raise SystemExit(f"next-step input {n} not covered by this test")
ic = {n: T(ref.ic[n])[None, None] for n in ref.prognostic_names}


class NoOpt:
    def autocast(self):
        import contextlib
        return contextlib.nullcontext()

    def checkpoint(self, module, step):
        return module

    def detach_if_using_gradient_accumulation(self, s):
        return s


ref_steps = []
with torch.no_grad():
    for result in ref.stepper.predict_generator(ic, forcing, n_steps, NoOpt(), labels=None,
                                                stepper_state=ref.stepper_state):
        ref_steps.append({k: v[0].double().cpu().numpy() for k, v in result.output.items()})

worst = 0.0
for k, (a, b) in enumerate(zip(bridge_steps, ref_steps)):
    for n in b:
        d = float(np.abs(a[n] - b[n]).max())
        worst = max(worst, d)
        if d:
            print(f"  step {k} {n}: max |bridge - fme| = {d:.3e}")
print(f"bit-for-bit vs fme predict_generator over {n_steps} steps: {'PASS' if worst == 0 else 'FAIL'} ({worst:.3e})")

# ---------------------------------------------------------------- skill sanity vs truth
truth = xr.open_dataset(h0, use_cftime=True)
stamps = [ymd_tod(t) for t in truth.time.values]
w = np.cos(np.deg2rad(bridge.lat2d))
w /= w.sum()
k = min(4, n_steps)  # 1 day
rec = truth.isel(time=stamps.index(NoLeapTime.ymd_tod(t0 + k * ACE_DT)))
for n in ["TS", "Tat2m", "PS", "T_7", "FLDS", "FSDS", "surface_precipitation_rate"]:
    src = {"surface_precipitation_rate": "PRECT"}.get(n, n)
    if n in bridge_steps[k - 1] and src in rec:
        r = bridge_steps[k - 1][n] - rec[src].values
        print(f"  day-1 {n:28s} rmse {np.sqrt((w * r * r).sum()):.4g}  bias {(w * r).sum():+.4g}")
sys.exit(0 if worst == 0 else 1)
