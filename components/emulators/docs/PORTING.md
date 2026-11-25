# Running the emulator compsets somewhere else

The emulator compsets (`F20TR-EMUATM`, `WCYCL20TR-EMU`) were developed on Perlmutter. Every site-specific
location is one of four case variables (`driver-{mct,moab}/cime_config/config_component_e3sm.xml`), plus the
Python environment. Their defaults point at the development data on Perlmutter scratch.

| Variable | What it holds | Layout expected |
|---|---|---|
| `EMULATOR_INPUTDATA` | Gaussian-grid domain files and maps | as `DIN_LOC_ROOT`: `share/domains/domain.{lnd,ocn}.gauss180x360_IcoswISC30E3r5.20261123.nc`, `cpl/gridmaps/gauss180x360/map_*.20261123.nc`, `cpl/gridmaps/r05/map_r05_to_gauss180x360_cstmnn.r150e300.20261123.nc` |
| `EMULATOR_DATA_DIR` | forcing derived from the training member | `co2vmr_v3.LR.historical_0101.nc`, `landfrac5d/landfrac5d.{year}.nc`, `member-ocean/` (made on demand by the case script) |
| `EMULATOR_MEMBER_DIR` | the training member's run directory | `v3.LR.historical_0101.aigo.eam.h0.{year}-{month}.nc` (ACE IC, replay), `…mpaso.hist.am.fmeDepthCoarsening5D…` and `…fmeDerivedFields5D…` (Samudra IC), `…mpassi…fmeSeaiceDerivedFields5D…`, `…elm.r.{date}-00000.nc` (ELM IC) |
| `EMULATOR_CHECKPOINT_DIR` | the emulators' training runs | `atm-S-blend-full-pc2/training_checkpoints/ema_ckpt_0027.tar`, `ocn-L-noflus-noshf-fsds-ohc-exp250-stoch-l50/training_checkpoints/ema_ckpt_0050.tar` |
| `EMULATOR_PYTHON_VENV`, `EMULATOR_PYTHON_PATH` | Python with fme (Ai2's `ace`) and torch | a virtual environment; `EMULATOR_PYTHON_PATH` puts an fme source tree ahead of it |

Set them with `./xmlchange` after `create_newcase` (the test mods and `scripts/cases/create_f20tr_emuatm.sh` read
them from the case), or change the defaults for a site. Once the grid files are staged in E3SM's inputdata,
`EMULATOR_INPUTDATA` becomes `$DIN_LOC_ROOT` and the defaults stop being site-specific.

## Making the inputs

- Grid files: `/pscratch/sd/m/mahf708/emu-atmlnd-data/inputdata/README.md` (SCRIP with the training data's cell
  centres, TempestRemap maps built as the ne30pg2 ones, the runoff map as E3SM's).
- `python/tools/make_co2_series.py`, `make_member_sst.py`: the CO2 series and the prescribed member ocean.

## Things to know

- **Longitude centres.** ACE's training data has cell centres at longitudes 0.5, 1.5, …, 359.5. The Gaussian SCRIP
  already in E3SM inputdata, and the `gauss180x360` maps dated 20251105 and 20260128 built from it (used by
  E3SM-Project/E3SM#7957), have centres at 0, 1, …, 359: every field mapped between ACE's grid and the ocean or land
  is shifted half a degree. The maps here are built from the corrected SCRIP.
- **Same names as #7957.** That PR defines the grid `gauss180x360` and the alias `gauss180x360_r05_IcoswISC30E3r5`
  too, with different files. Whichever lands second has to reconcile them.
- **Machines.** pm-gpu `gnu` needs GPUs requested for emulator compsets and `MPICH_GPU_SUPPORT_ENABLED=0`
  (`cime_config/machines`). ELM's BGC needs about 4 GB per rank: 128 ranks over 2 pm-gpu nodes.
- **Interactive testing on Perlmutter.** One interactive allocation per user; run cases and CIME tests inside it with
  `SLURM_JOB_ID=<id> ./case.submit --no-batch`.
