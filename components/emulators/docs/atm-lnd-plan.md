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

## Status (2026-11-23, evening)

All on local branch `mahf708/emulators/atm-lnd-coupling` (never pushed). Cases via
`scripts/cases/create_f20tr_emuatm.sh` (member settings, 128 ranks = 2 pm-gpu nodes, `--driver mct|moab`,
`--compset F20TR-EMUATM|WCYCL20TR-EMU`, `--member-ocean`).

| Item | State |
|---|---|
| GPU (pm-gpu, gnu) | works; ~45-70 s/simulated day on 2 nodes (ELM BGC needs ~4 GB/rank at 64 ranks/node) |
| Restarts | bit for bit: 1 day after a day-1 restart, 48 steps x 21888 coupler fields identical (F20TR-EMUATM.g2) |
| Aerosol deposition | CMIP6 historical + SSP2-4.5 deposition prescribed (datm presaero variables) |
| MOAB driver | works (F20TR-EMUATM.m2, 2 days, successful termination) |
| Month, ACE + ELM vs ACE alone | Jan 1995 mean land TS bias -1.15 K (RMSE 2.55) vs ACE alone -0.38 K (1.76): Antarctica (-3.2 vs +0.6 K) |
| Ocean + sea ice (WCYCL20TR-EMU) | 15 days, Samudra forced by ACE's own fluxes (`EMULATOROCN_FORCING_SOURCE=atmosphere`, as fme): SST RMSE 0.46 K (fme's own coupling 0.46, persistence 0.85); ice MAE 0.0056 (fme 0.0059); ice area within 2% of truth. With x2o forcing: SST 0.52 K. (Ice is scored from the coupler file after each 5-day stamp: the file at the stamp holds the previous window's ice. An earlier '+23% Antarctic ice' was that lag.) |

Open:
- Antarctic summer cold bias with ELM: a coupled feedback (colder ice sheet -> colder TS to ACE -> less FLDS, colder
  air). ACE's downward SW matches truth (372 W/m2); FLDS -9 W/m2; sensible heat into the surface (truth: out).
  Sensitivity months running: reference height 2 m (c2), lowest model layer (c3).
- Antarctic ice too large already after the first ocean window (1.17).
- Inputdata (domains, maps) and default paths (checkpoints, venv, ICs) are on scratch.
- Branch runs (continue works; branch refused).
