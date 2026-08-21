# What on this branch fixed the ocean, and how we know

This branch is `jonbob/add-eatm` at `23dd0c1b97` plus **13 code commits**. It is
a replay of `mahf708/jonbob/add-eatm`, which had 52: the other 39 are
`REVIEW.md`, `README.md`, `COUPLING.md` and standalone Python under `tools/`,
none of which the model compiles or reads. Replaying only the code commits
reproduces that branch's source tree **byte for byte in every code path**, so
the reviewable object is 13 commits, not 52.

Everything below is measured. Method, control and caveats are in `REVIEW.md`
sections 73-76; this file is the verdict per commit and the recommendation.

---

## 1. The headline

**The single largest fix is the reinstatement of one line that a code-review
commit deleted, and it must not be shipped on its own.**

`23dd0c1b97` ("Apply suggestions from code review") replaced

```fortran
lndfrac(i, j) = max(0.0_R8, 1.0_R8 - ocnfrac(i, j) - icefrac(i, j))
```

with the coupler's `Sf_lfrac`, which is identically zero in `GMPAS-EATM`: the
land model is a stub, and the driver ships `lfrin` rather than `lfrac` whenever
the atmosphere and land grids differ (`prep_atm_mod.F90:588-594`). The deleted
line survives in that commit as a comment. Paired with the same commit's TS
re-weighting, every land point went from keeping the emulator's own surface
temperature to being handed **0 K** — over 30.7 % of the globe.

`GMPAS-EATM-gnugpu` (`7fce378e5f`), which still had the line, never grows a cold
pool: 0.0 % of area below 240 K at years 1 and 2. `GMPAS-EATM-test4naser`
(`23dd0c1b97`), which does not, sits at 30.1 % on day 11 and 30.5 % two years
later, with `Sa_tbot` reaching 178.45 K — below the coldest temperature ever
measured on Earth.

## 2. The decomposition

Nine 10-day `ACE2-EAMv3` runs, one executable, one checkpoint, one initial
condition, differing only in the namelist. Metric: net surface heat flux implied
by the ocean's volume-mean temperature drift (`REVIEW.md` #27).

| term | W/m2 |
|---|---|
| land-fraction reconstruction (`67d71a2a09` + `2387f1e511`) | **+144.01** |
| surface diagnostics `Sa_z` / `Sa_shum` / `Faxa_swnet` (`ab05b3f0ff`) | **-126.02** |
| diurnal shortwave + forcing/clock (`d5ea94e87f` + `5fdb75e813`) | **+12.11** |
| interaction | +5.86 |
| **total** | **+35.95** (measured: +35.96) |

**`23dd0c1b97` was error cancellation.** Its -57.8 W/m2 is a +144 W/m2 error and
a -126 W/m2 error partly cancelling. The +36 W/m2 net improvement badly
understates what changed: the run went from two large compensating biases to one
small residual.

**Neither dominant fix may be shipped alone.** Restoring only the land line takes
the ocean from -57.29 to **+86.72**; the surface diagnostics alone take it to
**-183.31**. Both are worse in magnitude than the baseline they correct.

## 3. Verdict per commit

| commit | verdict |
|---|---|
| `ab05b3f0ff` make the emulator swappable, fix surface diagnostics | **-126.02 W/m2**, and the channel table every later commit builds on. Required. |
| `2387f1e511` complete the merged surface temperature | prerequisite; a no-op until `67d71a2a09` supplies a nonzero land fraction |
| `67d71a2a09` reconstruct the land fraction | **+144.01 W/m2**. The dominant fix. |
| `5fdb75e813` SOLIN window mean, clock, interval-mean fluxes, output validation | correctness; about -1 W/m2 on this metric (`REVIEW.md` #49) and a prerequisite for `d5ea94e87f` |
| `d5ea94e87f` diurnal shortwave | **+12.78 W/m2** (`REVIEW.md` #60) |
| `88c14c5790` precipitation in kg/m2/s | inert for ACE2 (no frozen-precip channel); a 1000x error for SamudrACE |
| `7470599244` near-surface export | inert for ACE2 (no `Tat2m`); matters for SamudrACE |
| `54d3a751d2` refuse a non-finite initial condition | inert here; the ACE2 IC has no non-finite values |
| `72d5167b23` count clamped cells | arithmetically identical refactor |
| `c2d76a5095`, `4228330c67` logging | log volume only |
| `00160fbb31` surface budget report, RNG seed | diagnostic; the seed cannot change a deterministic network |
| `ea4a4f1fc1` latitude-band report | **proven** inert: `ctrl` at HEAD is bit-identical to an archived run made before it |

## 4. What to check in a longer run

Ranked by what the 10-day instrument cannot settle.

1. **The 10-day metric detects bias but does not predict equilibrium.** The
   archive proves it: `gnugpu` scores -94.05 at ten days and -2.84 in year 2,
   while `test4naser` scores -57.82 and -35.52. At ten days `gnugpu` looks twice
   as bad; at two years it is twelve times better. Treat everything above as a
   detector, and the long run as the confirmation.
2. **`ssh` and `windStressCurl`** (`REVIEW.md` #72). `ssh` bias nearly doubled
   between years 1 and 2 (-13.3 to -25.0, R/sd 0.27 to 0.46) while
   `barotropicStreamfunction` still matched the control at 0.08. The wind-stress
   error has begun to move mass but has not yet reorganised the gyres. This is
   the term most likely to turn a good year 2 into a bad year 5.
3. **The equatorial cold drift** (`REVIEW.md` #72). ACE2's global mean is stable
   only because the tropics cool at ~0.39 K/yr and the poles warm by almost
   exactly enough to cancel. Another cancellation, and this one is growing.
4. **`Sa_z` for ACE2.** `gnugpu` exported a flat 10 m — the height `datm` hands
   this same ocean under JRA — and reached -2.84 W/m2 in year 2. HEAD exports
   ~428 m for ACE2 because `eatm_surface_layer='near_surface'` silently falls
   back to `lowest_level` without `Tat2m`/`Qat2m` channels, so `eatm_ref_height`
   never applies. Allowing a fixed export height for emulators without
   near-surface channels is a one-namelist-flag experiment and is the most
   promising untested lever on the branch.

## 5. Two things to fix that this branch does not

- **`ace_bracket_blend` rounds the interpolation weight to `real(R4)`** where
  `23dd0c1b97` evaluated in double. It is ~1 ULP, it enters the autoregressive
  state, and no namelist flag reverts it — so no switch combination reproduces
  the baseline bitwise. Widening it back to R8 costs nothing.
- **The driver's `Sf_lfrac`** (`prep_atm_mod.F90:588-594`). EATM works around it
  correctly, with or without a land model. Whether the driver should fall back
  to `lfrac` when no land model is present is an E3SM question. Until it is
  answered, `x2a_Sf_lfrac` and `x2a_Sx_t` in any `GMPAS-*` `cpl.hi` are wrong
  and should not be read naively.

## 6. Reproducing any of this

The attribution switches (`31cb442371`) are diagnostic only; all default to the
fixed behaviour. `REVIEW.md` #73 lists them and #74 has the `pm-gpu` toolchain
shim without which nothing here builds after the 2026-08-17 NERSC CPE roll.
The shim is also built into `tools/run_gmpas_eatm_pm-gpu.sh`.
