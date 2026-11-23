# Emulated atmosphere over a prognostic land: plan

Issue E3SM-Project/E3SM#9200 (CIME demo of coupled emulators with a compset). This is the steel thread for the
atmosphere-land pair: Ai2's ACE (trained on E3SMv3 historical output) replaces EAM, and ELM is the real land.
Everything here builds on the C++ coupling API in this directory (`coupler_api/`, `interface/Harness`).

## The case

| comp | model | grid | why |
|---|---|---|---|
| atm | ACE (`emulatoratm`, Python backend running fme) | `gauss180x360` | ACE's training data are EAM output on this Gaussian grid |
| lnd | ELM `%CNPRDCTCBCTOP` | `r05` | what the training member `v3.LR.historical_0101` ran; ELM restarts from that member exist |
| ice | MPAS-SI `%PRES` | `IcoswISC30E3r5` | as F20TR |
| ocn | DOCN `%DOM` | `IcoswISC30E3r5` | as F20TR |
| rof | MOSART | `r05` | as F20TR |

Compset (draft): `20TR_EMULATORATM_ELM%CNPRDCTCBCTOP_MPASSI%PRES_DOCN%DOM_MOSART_SGLC_SWAV`.
New inputdata: SCRIP of `gauss180x360`; domain `gauss180x360` (frac/mask from `IcoswISC30E3r5`); maps
`gauss180x360 <-> r05` and `gauss180x360 <-> IcoswISC30E3r5`.

## Timing

`eam.h0` (the training stream) stores the state as instantaneous values at 6 h stamps and fluxes and SOLIN as means
over the 6 h ending at the stamp. One ACE step from `t` reads `TS(t)` and the fractions and returns the state at
`t+6h` and the mean fluxes over `(t, t+6h]`.

The coupler runs every 30 min (`ATM_NCPL=48`, as in F cases, so ELM keeps its usual time step). On the call that
starts a 6 h window the atmosphere takes one ACE step; on every call it exports the state interpolated in time and the
window-mean fluxes, with shortwave put back on the diurnal cycle by instantaneous / window-mean insolation.

## Coupling fields

- x2a -> ACE: `Sx_t` -> `TS` (E3SM's `TS` *is* the merged surface temperature, so this matches training);
  `Sf_lfrac`, `Sf_ofrac`, `Sf_ifrac` -> `LANDFRAC`, `OCNFRAC`, `ICEFRAC`.
- ACE -> a2x: near-surface state from `Tat2m`, `Qat2m`, `Uat10m`, `Vat10m`, `PS` at 10 m (datm's JRA convention);
  `FLDS`; `FSDS` split by datm's fixed band fractions; precipitation split by `frozen_precipitation_rate`;
  `Sa_co2diag/prog` from the CO2 the atmosphere was given. Fluxes the land computes (LHFLX, SHFLX, TAUX/Y) are
  ACE diagnostics only.
- Formulas are ported from the Sept prototype (`emulators-master-wt`, `ace_surface.cpp`), each measured there.

## Steps (each a gate)

1. Upstream tests pass on Perlmutter. **Done** (13/13, master 20150836d1).
2. Python bridge `python/e3sm_fme/`: ACE through fme's own `Stepper.step`, IC from truth, window-mean SOLIN,
   surface exports. Gate: the bridge reproduces `fme` inference bit for bit over N steps from a held-out date; SOLIN
   matches `eam.h0` SOLIN; export formulas match the prototype's hand-computed cases.
3. Framework: model time in `ProcessRunOpts` and an optional `set_time` hook for Python models.
4. Harness from Fortran: C API + generic `{atm,lnd,...}_comp_mct.F90` that copies MCT's point-major `rAttr`
   to field-major spans bound to `cpl7`. Gate: Fortran test drives the Harness through MCT-shaped buffers.
5. CIME: `emulatoratm` component dir, grids, domains, maps, compset. Gate: case builds, 5 days run, ELM finite.
6. Science checks against `v3.LR.historical_0101` over held-out years (1995-1999, 2040+).
7. Generalize: Samudra ocean (`emulatorocn`), shared gather/scatter for multi-rank components.

## Status (2026-11-23)

Steps 1-5 done. Case `F20TR-EMUATM.t1` (pm-cpu, MCT driver, ACE P1 on CPU on the root rank, 128 ranks) ran 2 days
from 1995-01-01 (held out) to successful termination, ~150 s per simulated day. Against `v3.LR.historical_0101`
(`python/tools/check_coupled_run.py`), day 2 over land: ELM surface temperature bias -0.44 K, RMSE 2.44 K
(persistence 8.26 K); 2 m temperature RMSE 1.89 K (6.39 K); ACE's own 2 m temperature 1.64 K (5.94 K); no
non-finite field. Shortwave reaches ELM on the diurnal cycle (Sahara column: 0 at night, 752 W/m2 at noon).

Case settings beyond the compset's defaults, all mirroring the training member: ELM `finidat` from its 1995-01-01
restart, `flanduse_timeseries` c240308 (master's default for this configuration has crop dimensions), and
`check_dynpft_consistency = .false.`; `--driver mct`.

Known gaps, in order:
- ACE on GPU (pm-gpu) for speed; then month-long runs and ACE-alone vs ACE+ELM against truth.
- Emulator restarts (the cap refuses `continue`/`branch`).
- Aerosol deposition is zero (ELM requires `atm_aero`): use datm's prescribed deposition stream.
- MOAB driver (E3SM's default): the cap must register its mesh with iMOAB.
- Prescribed SST is observed (HadOI); the member's own SST would make comparisons cleaner.
- Inputdata (domain, maps) and default paths (checkpoint, venv, IC) are on scratch.
- Ocean (Samudra) as `emulatorocn`, through the same cap.
