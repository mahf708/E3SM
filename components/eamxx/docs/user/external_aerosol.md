# External aerosol providers

The `external_aerosol` atmosphere process lets a Python module supply the five
aerosol fields that SPA normally supplies: `nccn` (read by P3) and
`aero_tau_sw`, `aero_ssa_sw`, `aero_g_sw`, `aero_tau_lw` (read by RRTMGP).
The module can also own advected tracers, which EAMxx transports, mixes
and writes to restart files.

EAMxx must be built with `EAMXX_ENABLE_PYTHON=ON` (see
[calling python from EAMxx](eamxx2py.md)), and `SCREAM_NUM_TRACERS` must leave
room for the provider's tracers. At run time `PYTHONPATH` must point to the
site-packages folder with the provider's dependencies.

## Provider interface

```python
def create_provider(context, options):   # once per rank
    return Provider(...)

class Provider:
    def step(self, timestamp, dt, fields):   # every physics step
        fields["nccn"][...] = ...
```

`fields` maps names to arrays that alias EAMxx memory: write in place. Scalars
are `(column, level)` and optics are `(column, band, level)`, in the RRTMGP band
order. `nccn` is in 1/kg, and the optical depths are per layer.

## Providers in this repository

All but the first are in `components/eamxx/src/physics/spa/external_aerosol`. Its
`README.md` compares the two Particula providers and describes the
particle-resolved one.

| Module | Description |
| --- | --- |
| `prescribed_aerosol` | five constants; no tracers, only needs numpy |
| `particula_sectional` | size bins as number tracers, with microphysics and optics from [Particula](https://uncscode.github.io/particula/) |
| `particula_aerosol` | particle-resolved, with gas uptake and particle water; small doubly periodic domains only; also needs `mpi4py` |
| `replay_aerosol` | records, replays or prescribes the five fields, to test the interface |

## Using a provider in a CIME case

```shell
./xmlchange --append SCREAM_CMAKE_OPTIONS=" SCREAM_NUM_TRACERS 22 EAMXX_ENABLE_PYTHON ON Python_EXECUTABLE /path/to/python"
./atmchange mac_aero_mic::atm_procs_list=tms,shoc,cld_fraction,external_aerosol,p3
./atmchange external_aerosol::py_module_path=/path/to/E3SM/components/eamxx/src/physics/spa/external_aerosol
./atmchange external_aerosol::py_module_name=particula_sectional
./atmchange external_aerosol::thermodynamics=true external_aerosol::cloud_fraction=true external_aerosol::read_tracers=true
# the nccn of this provider is already the activated number
./atmchange p3::spa_ccn_to_nc_factor=1.0 p3::spa_ccn_to_nc_exponent=1.0
# prints the atmchange commands that declare and initialize the 12 bins
python components/eamxx/src/physics/spa/external_aerosol/particula_sectional.py --bins 12
# provider options
./atmchange --add external_aerosol::provider_options::supersaturation=0.003
```

The options and the processes that `particula_sectional` leaves out are listed
at the top of the module. Its offline tests are in `test_particula_sectional.py`.

Two provider options must agree with P3, or the aerosol is rained out at a
different rate than the cloud water: `rain_fraction_one` (same value as
`p3::set_cld_frac_r_to_one`) and the KK2000 constants. Set
`p3::extra_p3_diags=true` and compare `aer_dn_scav` with `qc2qr_autoconv` and
`qc2qr_accret` to check a new configuration.

Like P3, the provider removes activated particles in proportion to the cloud
water that turns into rain. Rain collects large drops faster than small ones,
so collection alone takes fewer particles than that, while mergers between
cloud drops, which P3's KK2000 option leaves out, take more.
`scavenging_efficiency` (default 1) multiplies the number removed, not the rain,
to test how much this matters.
