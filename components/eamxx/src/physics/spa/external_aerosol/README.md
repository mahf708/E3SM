# Aerosol providers for `external_aerosol`

`external_aerosol` is an optional EAMxx process that hands the aerosol to a
python module. It can take SPA's place in `mac_aero_mic`, between
`cld_fraction` and `p3`. The module fills the five fields SPA normally provides:
`nccn`, `aero_tau_sw`, `aero_ssa_sw`, `aero_g_sw` and `aero_tau_lw`.

| File | What it is |
| ---- | ---------- |
| `particula_aerosol.py` | Particle-resolved aerosol using [Particula](https://uncscode.github.io/particula/) |
| `particula_sectional.py` | Size bins carried as EAMxx tracers, with microphysics and optics from Particula |
| `replay_aerosol.py` | Records, replays or prescribes the five fields, to test the interface |
| `test_particula_aerosol.py`, `test_particula_sectional.py` | Tests of the two Particula providers that do not need EAMxx |
| `experiments/` | Scripts that run and analyze doubly periodic CASS cases |
| `data/` | Refractive index of water (Segelstein 1981, CC0) |

The constant provider `prescribed_aerosol.py`, the default of the process, is one
folder up. This page is about `particula_aerosol.py`. `particula_sectional.py` is
described at the top of the module, and CIME cases in the
[user guide](../../../../docs/user/external_aerosol.md).

## Which Particula provider

| | `particula_aerosol` | `particula_sectional` |
| --- | --- | --- |
| Aerosol is | weighted particles owned by the provider | number per size bin, advected tracers |
| Transport, mixing | resolved wind and random jumps between levels, in python | EAMxx dycore and SHOC |
| Restart | provider checkpoint files | EAMxx restart files |
| Coagulation, rainout | no | yes |
| Gas uptake, particle water exchange | yes | no (water only in the optics) |
| Ranks | every rank holds all particles | each rank holds its columns |
| Domain | small doubly periodic only | no limit in the design, only run doubly periodic so far |

## The provider interface

```python
def create_provider(context, options): ...   # called once, returns an object with
    .step(timestamp, dt, fields)             # called every physics step
    .restore(timestamp)                      # only if restore_state: true, on restart
```

`context` has the local `gids`, `lon`, `lat`, the `rank`, a Fortran `communicator`
handle, `latent_heat` and `cp`. In doubly periodic runs `lon` and `lat` are x and
y in meters. `options` is the `provider_options` sublist. `fields` maps names to
numpy views of host memory: write outputs in place, inputs are read-only.

```yaml
external_aerosol:
  py_module_name: particula_aerosol
  py_module_path: <this directory>
  winds: true                    # horiz_winds
  pressure_motion: true          # p_int, omega
  vertical_mixing: true          # eddy_diff_heat and shoc_mix_dz; needs shoc: export_mix_dz: true
  water_heat_exchange: true      # step() returns (condensed kg, heat J) per cell
  plane_cell_area_m2: 25.0e6
  mass_tracers: [precursor_a, vapor_b]          # extra tracers the provider may update
  number_diagnostics: [particula_number]
  mass_diagnostics: [particula_water]
  provider_options: {release: background, number_per_kg: 1.0e9}
```

Extra tracers need an initial value in `initial_conditions: constant_fields` and
room in the dycore (`EAMXX_DP_TRACER_CAPACITY` for the DP test, 10 by default).

## What `particula_aerosol` does

It tracks weighted particles with a position, a seed mass, a condensed organic
mass and a water mass. Options and defaults are in `DEFAULTS` at the top of
`particula_aerosol.py`. Each step it

1. moves the particles with the host wind and `omega` (midpoint rule, 5 s
   substeps), and between levels at random, with the probabilities of an implicit
   diffusion step with SHOC's eddy diffusivity;
2. if `gas_a` and `gas_b` are set, converts A to B at a fixed rate and condenses
   B, which is treated as non-volatile, on the particles. Each cell loses gas in
   proportion to the time particles spent in it;
3. puts particle water in equilibrium with the cell's humidity, capped at
   `rh_max`, and returns the vapor and latent heat to the host;
4. computes CCN at 0.1% supersaturation and band optics.

Particula supplies the growth, CCN, uptake, refractive index mixing and Mie
calculations. The transport, the gas budget and the mapping to host cells are
written here.

### Limits

- Every rank holds every particle and every column. This suits small doubly
  periodic domains and nothing else.
- CPU only. The provider does not use the `device_views` option.
- P3 owns cloud droplets. Activation does not remove particles and rain does not
  scavenge them. Particles do not coagulate, sediment or deposit, and there are
  no sources after the release.
- Particles follow the resolved wind and SHOC's eddy diffusivity. They do not see
  the large-scale subsidence that `iop_forcing` applies to the host's tracers.
- The dry refractive index is one number for all bands, 1.53+0i by default, so
  dry particles do not absorb in the longwave.
- The A to B chemistry is synthetic. Its rate and amounts are not from measurements.
- Too few particles give too many droplets. P3 takes `max(nc, nccn*cldfrac)`, so
  cell-to-cell sampling noise in `nccn` only ever raises `nc`. With 250 CCN per mg
  in the CASS case, droplet number is 266 per mg for uniform CCN, and 480, 361 and
  320 per mg with 8, 32 and 128 particles per cell. The first three are means of 5
  members, the last is one run. Liquid water path differs by less than 2%. Compare with the
  `ccn_uniform_*` cases before interpreting droplet numbers.
- The droplet numbers above were made with an earlier mixing scheme, a random walk with
  a drift term. It piled particles up where the eddy diffusivity drops sharply, such as
  cloud top. In the CASS case a uniform background drifted to 15 to 20% more CCN near
  800 hPa, and in DYCOMS-II RF02 to 35% more at cloud top. With the winds off and the
  RF02 diffusivity, the current scheme keeps the background uniform to within sampling
  noise. The full cases have not been rerun with it, so a contribution from the
  interpolated wind, which is not exactly mass conserving, is not excluded.

## Build and run

Particula needs python 3.12 or newer and EAMxx embeds the interpreter it is
configured with, so `Python_EXECUTABLE` must point to an environment with
Particula, `mpi4py` (built with the same MPI as EAMxx), `pybind11`, `scipy` and
`netCDF4`. CMake may pick up another python for pybind11 even when
`Python_EXECUTABLE` is set. `PYBIND11_FINDPYTHON=ON` prevents that:

`particula_sectional.py` uses `particula.host`, which is not in a Particula
release or in uncscode/particula yet, so the commit below is on a fork.

```bash
python3.12 -m venv py && . py/bin/activate
MPICC=$(which mpicc) pip install --no-binary mpi4py mpi4py scipy pybind11 netCDF4 \
  matplotlib pyyaml pytest "git+https://github.com/mahf708/particula@79bf1b662a4e38f1a306093b38f41b888cc56b99"

cmake -C <machine file> -DEAMXX_ENABLE_PYTHON=ON -DPython_EXECUTABLE=$PWD/py/bin/python \
  -DPYBIND11_FINDPYTHON=ON -DPython_ROOT_DIR=$PWD/py -DPython_FIND_VIRTUALENV=ONLY \
  -DEAMXX_DP_TRACER_CAPACITY=13 ... <E3SM>/components/eamxx
ninja homme_shoc_cld_spa_p3_rrtmgp_pg2_dp

pytest test_particula_aerosol.py
experiments/run_case.py --list
experiments/run_case.py --build <build dir> --out <runs> --nsteps 216 --every 2 --member 1 spa none bg_n1000
experiments/analyze.py <runs> <results>
```

This was developed in `ghcr.io/e3sm-project/e3sm-image:gnu13-openmpi4-dev`, whose
machine file is `~/.cime/e3sm-container-eamxx.cmake`.

To check the interface by itself, run `spa`, `spa_record` and `replay`. All three
must give identical output.
