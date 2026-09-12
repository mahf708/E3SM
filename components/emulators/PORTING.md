<!-- markdownlint-disable -->
# Porting the emulator components to C++

**Status:** in progress. The reusable layer, the ocean component's science,
the netCDF initial-condition reader and the restart seam are done and unit
tested; the Fortran MCT shim and a compset are not, so the C++ ocean cannot
yet be run from a case. See
[What is done, and what is not](#what-is-done-and-what-is-not).

## Why there are two trees

| | `components/emulator_comps/` | `components/emulators/` |
|---|---|---|
| Language | Fortran | C++ |
| Components | `eatm`, `eocn`, `eice` | `emulatoratm`, `emulatorocn` |
| Status | works today, scientifically validated | the unified framework, under construction |
| Role | **the reference answer** | where the capability is going |

Both are on this branch on purpose. The Fortran implementation has been run
against the checkpoint's own reference implementation (`fme`) for a full model
year and its errors are characterised to a tenth of a kelvin; that makes it the
only thing that can tell us whether the C++ port is right. It is not going
away until the port reproduces it.

Nothing in `components/emulator_comps/` was modified by this work beyond being
copied across, so the two can be diffed and run side by side.

## The shape of the thing

```
                          ┌─────────────────────────────────┐
   MCT / MOAB coupler ───► │  Emulator  (common/src)         │
                          │  lifecycle, grid, MOAB mesh     │
                          └───────────────┬─────────────────┘
                                          │
             ┌────────────────────────────┴──────────────────────────┐
             │                                                       │
   ┌─────────▼──────────┐                                ┌──────────▼─────────┐
   │  emulatoratm       │                                │  emulatorocn       │
   │  (skeleton)        │                                │  EmulatorOcn       │
   └────────────────────┘                                └──────────┬─────────┘
                                                                     │
      ┌──────────────────────────────────────────────────────────────┴───────┐
      │                        common/src, emulator-agnostic                 │
      │                                                                      │
      │  ChannelTable ──── what channel is what, and which carry forward     │
      │  ChannelRegistry ─ a namelist string → a ChannelTable                │
      │  EmulatorClock ─── when the long step closes; idempotent in time     │
      │  FluxAccumulator ─ coupler fluxes → interval means, checked          │
      │  StateInterpolator the two brackets, and the blend between them      │
      │  MaskSet ───────── a mask is per channel, not per component          │
      │                                                                      │
      │  InferenceBackend ─ stub │ python │ libtorch                         │
      │  Tensor / TensorMap, InferenceConfig, InferenceContext               │
      └──────────────────────────────────────────────────────────────────────┘
```

The split that matters: **`common/` knows nothing about any checkpoint, and a
component knows nothing about any network.** A component resolves a channel
table by name, asks the factory for a backend, and drives them. Adding a new
checkpoint is a registration; adding a new backend is a registration.

## The reusable layer

Each of these replaces machinery the Fortran carried **twice** — once in the
atmosphere, once in the ocean.

### `ChannelTable` — `common/src/channels/`

A traced emulator is a black box consuming `[1, n_in, ny, nx]` and producing
`[1, n_out, ny, nx]`. The table is the only thing between that and a coupled
component: ordered input, output and next-step-forcing names, and the lookups
over them.

Two properties are worth knowing:

- **Absence is an answer.** `input_index()` returns -1 for a channel the
  checkpoint does not have, which is legal and common — ACE2-EAMv3 has no
  `TAUX`. `require_input()` is the same lookup where absence is a bug, and it
  throws with the channel name in the message. Use the second wherever a
  silent -1 would export a zero to the coupler.
- **`input_from_output()` is derived, not declared.** Every input whose *name*
  also names an output is carried forward from the previous prediction. That is
  what makes the emulator autoregressive, and it means no block offset is
  written down anywhere — the Fortran had `in_names(12 + k) = out_names(k)` and
  a matching `net_inputs(1, 12+k, ...)` a thousand lines away.

Replaces `eocn/src/eocn_channels_mod.F90` and `eatm/src/eatm_channels_mod.F90`.

### `ChannelRegistry` — `common/src/channels/`

Turns `emulator: SamudrACE-E3SMv3` into a table, keyed
`"<family>/<component>"` because the atmosphere and ocean halves of one coupled
checkpoint share a family name and have nothing else in common. A new
checkpoint is one `RegisterChannelTable` in its own translation unit.

> **Trap, already paid for once:** the registration happens in a static
> initializer, and a static library drops any object file no symbol refers to.
> The table then simply does not exist, and the failure reads
> `no channel table 'SamudrACE-E3SMv3/ocn'` — which looks exactly like a
> namelist typo, a long way from the cause. Hence
> `emulatorocn/src/samudra_channels.hpp`, whose only job is to give the linker
> a reason to keep the file. A unit test caught this.

### `EmulatorClock` — `common/src/coupling/`

Samudra steps five days; the coupler steps half an hour. Two things go wrong if
that cadence is derived from the calendar rather than counted:

- `mod()` on the time of day cannot express a step longer than a day, so the
  condition is silently never true;
- the driver may call a component's `run` more than once at the same model
  time, and an emulator that advances twice there is **permanently** a step
  ahead of the coupler for the rest of the run.

So the clock counts elapsed seconds and records the model time of the last
advance. `fraction()` is the blend weight, clamped to `[0,1]` — a coupler step
that does not divide the emulator step exactly would otherwise extrapolate past
the bracket the state was computed for.

### `FluxAccumulator` — `common/src/coupling/`

An emulator's flux channels are **interval means** (`cell_methods "time: mean"`
over its own long step in the training stream). The coupler recomputes its
fluxes every coupling step. Reading them once at the emulator boundary hands a
five-day mean channel a single half-hour sample.

The invariant it enforces is the one that matters: `end_sample()` fails, naming
the channel, if any channel was not accumulated that step. A channel silently
left out of the loop is the exact shape of defect this component family has
produced before — the sum is short by one step, the mean is wrong by a few per
cent, nothing is NaN and nothing complains.

`mean()` takes a `scale`, which is where a sign flip or a unit conversion goes,
so a caller never needs a second pass and cannot apply one twice.

### `StateInterpolator` — `common/src/coupling/`

The two states bracketing the current interval, and the linear blend between
them. Without it a five-day step in sea surface temperature arrives at the
atmosphere as a discontinuity, which the surface flux scheme turns into a
spike. `set_interpolate(false)` holds the newest prediction flat instead — kept
because it answers "how much of what we see is the smoothing?".

Both brackets belong in the restart file; that is what makes a restart
reproduce the interpolation rather than restart it from one state.

### `MaskSet` — `common/src/coupling/`

**A mask is per channel, not per component.** This type exists because of one
defect and its header records it in full:

> A traced ocean emulator carries an ocean mask (44,892 cells of a 180×360
> grid). Its sea-ice channels are masked far more tightly in training — 25,923
> cells — and outside that footprint the network was never shown ice, so what
> it emits there is a number and not a prediction. Exporting it on the *ocean*
> mask put sea-ice fractions above 0.5 into about 2,000 tropical and
> subtropical cells; the coupler treated those as ice-covered, stopped
> exchanging heat with them, and they cooled from 302 K to 272 K. That
> accounted for essentially all of the sea surface error against the reference,
> and the global mean hid it completely.

`count()` exists so the footprints appear in a log line, which is how the
discrepancy was eventually noticed.

### `SideChannel` — `common/src/coupling/`

Some things two emulated components must exchange have no coupler field at
all. A traced ocean predicts a sea-ice fraction its own atmosphere half
consumes and there is no `o2x` field for it; with a stub ice component the
coupler has no ice fraction of its own either. And the ocean wants the
atmosphere's *generated* flux channels rather than the coupler's
reconstruction of them. `share/util/shr_emul_{ice,flux}_mod.F90` are the
Fortran answer; this is the C++ one, as a named registry so that adding an
exchange is a name rather than a file.

It is worth being blunt about what it is: **a global, in-process channel that
works only because every component of an E3SM executable shares an address
space, and only when producer and consumer share a grid.** True for an
emulated pair and nothing else. It is what you use while the coupler does not
have the field, not a substitute for having one.

Two checks its predecessor lacked. The grid *shape* is part of the contract,
not just the point count — 4×3 and 3×4 agree on `npts`, and accepting that is
how two components exchange transposed fields that are finite, in range and
silently wrong. And publications are counted, so a consumer accumulates each
one exactly once however many times the driver calls `run()` at a given model
time.

### `RestartStore` — `common/src/coupling/`

An emulator component's restart is not its prognostic state alone. Three other
things are live between coupler steps:

- **both interpolation brackets** — keeping only the newest prediction
  restarts the interpolation from a single state, so the coupler sees a
  different surface for the rest of the interval;
- **the flux accumulators and their sample counts** — a mid-interval restart
  that forgets them drives the next emulator step with a partial interval
  mean: no NaN, a few per cent wrong;
- **the clock**, including the model time of the last advance, which keeps the
  advance idempotent across the restart as well as within a run.

`RestartTolerance` separates a field whose loss changes the answer from one a
newer version of the component added, where an older restart genuinely does
not have it. Absences come back as notes for the caller to log rather than as
silence. A restart written by an emulator with a different channel count is
refused rather than read as if the channels lined up.

The test that matters runs a component past an emulator boundary and 37 coupler
steps into the next interval, restarts a fresh component from the store, then
steps both to the end of the interval asserting the surface matches at each of
the remaining 203 steps. A single end-state comparison would miss a wrong
bracket.

## The ocean component

`emulatorocn/src/ocn.{hpp,cpp}` — `EmulatorOcn` is **orchestration only**. It
holds a `ChannelTable`, an `InferenceBackend`, two `ForcingSource`s, an
`EmulatorClock`, a `StateInterpolator`, a `MaskSet` and an
`OceanSurfaceExport`, and one coupler step does:

1. accumulate the atmospheric forcing — *both* paths, always;
2. tick the clock;
3. if the interval closed **and** we have not already advanced at this model
   time: assemble the input tensor, infer, roll the brackets, reset the
   accumulators;
4. blend the brackets to `clock.fraction()`;
5. export the surface.

### `ForcingSource` — the choice that matters most

The previous audit's largest single finding, expressed as a type rather than an
`if`:

| | `atm_raw` (`RawAtmForcingSource`) | `coupler` (`CouplerForcingSource`) |
|---|---|---|
| Where the ten channels come from | the atmosphere emulator's own generated output | the coupler's merged `x2o` fields |
| Conversions applied | **none** | six sign flips, precipitation clip and scale |
| Is it the reference path? | yes — this is what reference SamudrACE does | no, it is a reconstruction |
| Available with EAM / EAMxx? | no | yes |

Both halves of a coupled checkpoint come from one training run, so the channels
the atmosphere writes are, name for name and sign for sign, the channels the
ocean reads. Routed through E3SM's coupler instead, none of them survives: the
driver discards the emulator's turbulent fluxes and rebuilds them from bulk
formulae, then hands the ocean only the open-water share. Recovering a
whole-cell flux from that means dividing by the open-water fraction, which is
unbounded as the ice closes.

Measured against the reference over 125 days, switching from `coupler` to
`atm_raw` took the sea surface error from 6.96 K to 4.72 K *on its own*, and
corrected the emulator's sea-ice-fraction bias inside its own ice zone from
−0.072 to +0.010.

Both sources accumulate on every coupling step whichever one is selected,
because the gap between them is the whole cost of the coupler's reconstruction
and is not otherwise measurable from inside a run. `compare_paths()` reports it
per channel, once per interval.

On `precip_scale`: the default is 1.0 and it should stay there. Samudra's own
normalization mean for `surface_precipitation_rate` is 2.82e-5, which is
kg/m²/s, and the two halves of the checkpoint carry identical statistics
because the reference coupler passes the channel through unconverted. Dividing
by the density of fresh water hands the network a thousandth of the
precipitation — a uniform −0.66 σ dry anomaly on every step.

### `OceanSurfaceExport`

Eighty output channels to the coupler's surface fields. Three things here were
each wrong at some point:

- **Land needs a finite, physical value, not zero.** The coupler multiplies by
  the ocean fraction, so a land cell contributes nothing to the merge — but the
  surface flux scheme evaluates its bulk formulae over the whole vector
  *before* that weighting, and a 0 K sea surface makes the saturation humidity
  infinite long before anyone multiplies by zero.
- **The ice fraction is bounded by the sea-ice mask**, not the ocean mask. See
  `MaskSet` above.
- **The SSH slope is a centred difference that wraps in longitude**, or the
  coupler sees a seam at the date line. The poles get a one-sided difference
  and `cos(lat)` is floored, so a cell adjacent to the pole does not divide by
  ~0.

### `OceanStateSource`

An interface first, with a netCDF implementation behind it. The component's job is to assemble a state and
drive a model; where the numbers came from is not its business. The payoff is
that the entire coupling path — accumulate, step, blend, export — is unit
testable with **no I/O library, no data file and no MPI launcher**, driven by a
`MemoryStateSource` and a scripted backend. `emulatorocn/tests/` checks that
240 half-hour steps reach one five-day boundary, that exactly one inference
happens there, that a half-interval blend lands exactly half way, and that a
second `run()` at the same model time changes nothing.

## Inference backends

`common/src/inference/`. All three implement the same `InferenceBackend`:
construct, `initialize()`, `infer()` per step, `finalize()`.

| Backend | Needs | Use it for |
|---|---|---|
| `stub` | nothing | CI, and any test of the coupling rather than the model |
| `python` | Python dev headers, numpy at run time | a model that is easier to express in Python than to trace; the `e3sm_emulator` package |
| `libtorch` | a libtorch install | running a traced TorchScript checkpoint directly — no interpreter in the process |

Select with `inference.backend` in the component's namelist. A backend name
that was not built says so, rather than saying the name is unknown.

### Things to know about the libtorch backend

- **The device is not negotiable.** Asking for `cuda` where CUDA is unavailable
  throws rather than falling back. A silent CPU fallback on a GPU run is a
  hundredfold slowdown nobody notices until they look at a timer.
- **No shape policy.** Each input goes to `forward` with the shape its own
  `Tensor` declares, positionally, in `TensorMap` order. Element counts are
  checked and a mismatch reports both shapes. A convenience reshape here is how
  a transposed field reaches a model with no NaN and no complaint.
- **A module traced on CUDA is pinned to CUDA.** The real ACE trace bakes
  `device=cuda:0` into a `torch.zeros` inside `fme/sht_fix.py`, so it cannot
  run under a CPU-only libtorch at all. Trace device-agnostically, or trace
  twice.
- **Version skew is mostly fine.** A TorchScript archive saved by torch 2.10
  loads in libtorch 2.6, including the real 1.87 GB traced ACE checkpoint.
- Floating-point traps are suspended around both the module load and every
  `forward` (`FpeGuard`). libtorch's kernels raise benign FPEs for the same
  reason numpy's imports do, and an E3SM debug build traps them.

### Known friction in the interface

Recorded rather than fixed, because each is a real cost and the fix is a
contract change:

1. `Tensor` is `double` only, so a float32 model pays a convert-in and
   convert-out over every field, every step. A dtype tag would delete two full
   passes per coupler step.
2. `infer_impl` has no way to hand back a model-allocated tensor, so the caller
   must pre-size the outputs exactly. There is no "what shapes does this model
   produce" query, which makes bringing up a new checkpoint blind — the real
   ACE trace turned out to have 44 output channels, not the 51 in our notes,
   and the error message is what said so.
3. `TensorMap` has no by-name lookup, so a backend is strictly positional and a
   reordered map is undetectable. Fine for one packed tensor; a trap for a
   multi-input trace.
4. Nothing stays on the device: every step is host→device in, device→host out.
   For an autoregressive model whose carried-forward channels are its own last
   prediction, that round trip is pure waste.

## Building and testing

Standalone, which is the loop to develop in:

```bash
cd components/emulators
./test --no-moab            # configure, build, run the unit tests
./test --no-moab --python   # ...with the embedded-Python backend
./test --clean-only
```

`--no-moab` matters. MOAB is how a component publishes its mesh to the coupler
and nothing in the inference layer, the channel tables or the coupling
accumulators touches it — but in standalone mode it is an `ExternalProject`
build of several minutes that every test target waits on, and if that build is
interrupted, every test fails to link with `No rule to make target
lib/libMOAB.a`. With it off the loop is about ten seconds. `EMULATOR_ENABLE_MOAB`
defaults to `ON`, so a coupled build is unchanged.

With libtorch:

```bash
cmake -S . -B build-torch -DCMAKE_BUILD_TYPE=Release -DBUILD_EMULATOR_TESTS=ON \
  -DSTANDALONE_MODE=ON -DEMULATOR_ENABLE_MOAB=OFF -DEMULATOR_ENABLE_LIBTORCH=ON \
  -DCMAKE_PREFIX_PATH="/global/cfs/cdirs/e3sm/software/libtorch/libtorch-cxx11-abi-shared-with-deps-2.6.0+cpu" \
  -DEMULATOR_TORCH_PYTHON=/pscratch/sd/m/mahf708/ace/.venv/bin/python
cmake --build build-torch --parallel 16 && (cd build-torch && ctest)
```

`EMULATOR_TORCH_PYTHON` is only used to generate the test fixtures — a python
with torch, to write the tiny traced modules the backend tests load. Without
one the libtorch test is skipped rather than failing the build.

> **Do not point `EMULATOR_ENABLE_PYTHON` at a venv.** Embedding a virtualenv
> interpreter fails at `Py_Initialize` with
> `Fatal Python error: Failed to import encodings module`, because the venv's
> prefix has no stdlib; setting `PYTHONHOME` to `sys.base_prefix` gets the
> interpreter up and then loses the venv's `site-packages`, so numpy is
> missing instead. Use a real install — on Perlmutter
> `/opt/cray/pe/python/3.12.12/bin/python3.12` has numpy 2.3.5 and the backend
> tests pass against it. The fixture interpreter (`EMULATOR_TORCH_PYTHON`) is
> a *subprocess*, not embedded, so a venv is fine there.

### Four standalone configurations, all green

| configuration | result |
|---|---|
| bare | 16 of 18 |
| `+netcdf` | 17 of 19 |
| `+python` (system interpreter) | 17 of 19 |
| `+libtorch` (CPU 2.6 and CUDA 2.10, the latter on an A100 node) | 17 of 19 |

In every case the only failures are `test_ekat_yaml` and
`test_coupler_driver`.

### Two tests fail on this branch, and did before this work

`test_ekat_yaml` (SEGFAULT) and `test_coupler_driver` are in the WIP coupler
API and fail identically at the branch point. Everything else passes.

## Where each Fortran file went

| Fortran (`emulator_comps/eocn/src/`) | C++ |
|---|---|
| `eocn_channels_mod.F90` | `common/src/channels/channel_table.*` + `emulatorocn/src/samudra_channels.cpp` |
| `eocnMod.F90` (accumulators) | `common/src/coupling/flux_accumulator.*` |
| `eocnMod.F90` (`eocn_elapsed`, advance guard) | `common/src/coupling/emulator_clock.*` |
| `eocnMod.F90` (`t_eocn_interpolator`) | `common/src/coupling/state_interpolator.*` |
| `eocnMod.F90` (`ocn_mask`, `ice_mask`) | `common/src/coupling/mask_set.*` |
| `eocnMod.F90` (namelist vars) | `OceanConfig` in `emulatorocn/src/ocn.hpp` |
| `samudra_comp_mod.F90` (`samudra_import_forcing`) | `emulatorocn/src/ocean_forcing.*` |
| `samudra_comp_mod.F90` (`samudra_export`) | `emulatorocn/src/ocean_export.*` |
| `samudra_comp_mod.F90` (FTorch calls) | `common/src/inference/libtorch_inference_backend.*` |
| `samudra_comp_mod.F90` (run loop) | `EmulatorOcn::run_impl` |
| `eocn_comp_mod.F90` | `EmulatorOcn::init_impl` / `final_impl` |
| `eocn_restart_mod.F90` | `common/src/coupling/restart_state.*` + `EmulatorOcn::{save,load}_restart` (no file writer yet) |
| `eocnIO.F90` | **not ported, and should not be.** 77 KB of generic netCDF helpers copied from ELM; replaced by `emulatorocn/src/netcdf_state_source.*` behind `OceanStateSource` |
| `share/util/shr_emul_{flux,ice}_mod.F90` | `common/src/coupling/side_channel.*` |
| `ocn_comp_mct.F90`, `ocn_cpl_indices.F90` | **not yet ported** |

## What is done, and what is not

**Done and unit tested**

- the reusable types — channel table and registry, clock, flux accumulator,
  state interpolator, mask set, side channel, restart seam — including every
  failure path
- the Samudra ocean channel table, registered by name
- both forcing paths, their conversions, and the two-path comparison
- the surface export, its land fill, its mask bounding and its periodic SSH
  slope
- the component's lifecycle, cadence, idempotence guard and blending
- restart: save and load, with a 203-step surface comparison across a restart
- the netCDF initial-condition reader, verified bit-identical to python
  against the real `samudra_ocn_ic_0_icemask.nc`
- the libtorch backend, against libtorch 2.6.0+cpu and 2.10.0+cu128, CPU and
  CUDA, on an A100 node
- `FpeGuard` for both ML backends
- CIME registration: `config_component.xml`, `buildnml`, `buildlib_cmake`,
  `config_archive.xml`, a `user_nl` template, and the `config_files.xml`
  entries

**Not done**

- **A scientifically meaningful compset.** `EX2000-EMULOCN` (emulated ocean
  under a stub atmosphere) and `EX2000-EMULATM-EMULOCN` (the emulated pair)
  now exist, and a case can be created, set up and built. But nothing forces
  the ocean in the first, and `EmulatorAtm::init_impl`/`run_impl` are still
  stubs in the second, so both are plumbing tests. They are what the Fortran
  caps needed in order to be compiled inside E3SM at all.
- **Running the MCT cap.** It is written and it compiles, and a case gets as
  far as `ocn_init_mct complete` -- but its import and export loops have never
  executed, because the coupler rejects the pair before the first step. The
  sign conventions are reasoned line by line against the Fortran and against
  `CouplerForcingSource`'s sign table; reasoned to match is not measured to
  match.
- **A restart file writer.** The seam and the round trip are tested; nothing
  writes netCDF yet. This is where SCORPIO belongs.
- **An off switch.** `OceanConfig` has no equivalent of `do_eocn`, so
  `EMULATOROCN_MODE=NULL` affects only the build.
- **Bit-comparison against the Fortran.** The point of keeping both trees.
  Now unblocked — a compset and the MCT cap both exist — and it is the next
  thing to do.
- **Moving the coupler-path reconstructions to where they belong.** The
  open-water un-weighting, the stress un-weighting and the shortwave up/down
  split are hard-coded module parameters in the ocean's MCT cap. They belong
  in `CouplerForcingSource`, which is the type that exists to hold exactly
  those reconstructions — but that needs its interface to take net shortwave
  and an ice fraction rather than `FSDS`/`FSUS`, and the three knobs to become
  `OceanConfig` fields. Today the values are logged at init so a run at least
  records the choice, which is not the same as being able to change it.
- **A grid for `emulatoratm`.** Its `init_impl` never populates lat/lon, so
  the coupler's domain check sees latitude 0.0 from the atmosphere and rejects
  the pair. This is the one thing standing between the C++ ocean and a run,
  and it is upstream of the ocean entirely.
- **EICE**, and the atmosphere's side of the side channel — `emulatoratm` is
  still a skeleton, so `atm_raw` has no producer in the C++ build and falls
  back to `coupler`.

## Verified on hardware

Run on this branch, on Perlmutter, 2026-09-12:

- **Standalone unit tests on an A100 compute node** against CUDA libtorch
  (2.10.0+cu128): 17 of 19 pass. The two failures are `test_ekat_yaml`
  (SEGFAULT) and `test_coupler_driver`, both in the WIP coupler API and both
  failing identically at the branch point.
- **The same suite in four configurations** — bare, `+python`, `+libtorch`
  (CPU 2.6.0), `+netcdf` — each with the same two pre-existing failures and
  nothing else.
- **A full E3SM build and run of the Fortran emulator compset**
  (`E2000-EATM-EOCN-EICE` at `gauss180x360_gauss180x360`, pm-gpu, MCT driver,
  11 days). This exercises the whole transplanted CIME and CMake path — the
  component roots, the grid, the compset, `find_dep_packages.cmake`'s
  conditional FTorch and `build_model.cmake`'s FTorch/libtorch link — and the
  generated `eocn_in` resolves the transplanted defaults correctly, including
  `eocn_forcing_source = 'atm_raw'`, the masked trace and the ice-mask
  initial condition.

  The run closed two full emulator windows, both reporting
  `240 step flux window (240 with published raw forcing)`, so the
  atmosphere→ocean side channel is live and the reference forcing path is the
  one being used.

  **And it is bit-identical to the run that was validated on the old
  branch.** Sea surface temperature, salinity and exported ice fraction at
  day 11 all compare exactly equal to the corresponding `fix-all` output from
  `mahf708/eocn/add-samudra`. That is the property the transplant had to have:
  moving these components onto a newer base changed nothing about what they
  compute.

### How far a real case gets today

`EX2000-EMULATM-EMULOCN` at `gauss180x360_gauss180x360`, pm-gpu, MCT driver.
It builds, and **`emulatorocn` initializes correctly**:

```
(emulatorocn) ocn_init_mct starting
(ocn_read_scrip_mesh) reading .../gaussian_180x360_latlon.scrip.20260127.nc
(emulatorocn) ocean mask: 44892 of 64800 cells are ocean
(emulatorocn) grid: 360 x 180 = 64800 cells
(emulatorocn) ocn_init_mct complete
```

44,892 is the right number — the same count the checkpoint's own initial
condition carries — so the SCRIP read, the grid, the netCDF initial-condition
reader and the mask all work through the real CIME path.

It then stops in the **coupler's** domain check:

```
seq_domain_check_grid - n:*** d1: 0.000000 d2: 89.236642 diff: 89.236642
(seq_domain_check_grid) maximum difference for lat 89.2366416692184
ERROR: (seq_domain_check_grid) incompatible domain grid coordinates
```

`d1` is the *atmosphere's* latitude and it is zero; `d2` is the ocean's, and
89.2366 is the first Gaussian latitude of a 180-point grid — correct.
`EmulatorAtm::init_impl` is still a stub that never populates its grid, and its
buildnml reports `nx: 64800, ny: 1`. So the blocker is entirely on the
atmosphere side, and the next step is to give `emulatoratm` a real grid rather
than anything in the ocean.

### Two traps worth knowing before you try this

**The `cime` submodule in a working tree may be older than the branch
records.** If `create_newcase` dies with

```
FileNotFoundError: ... env_case.xml
```

or with `element BATCHED_BUILD: This element is not expected`, check
`git -C cime rev-parse HEAD` against `git ls-tree HEAD cime`. An older cime
has a `config_machines.xsd` without `BATCHED_BUILD` and a
`GenericXML.write(force_write=True)` that stats a file it has not written
yet. It is not compset-specific — a plain `F2010` case fails the same way,
which is the cheap way to confirm it is not your change.

**`emulatoratm`'s Fortran cap was commented out of its own CMakeLists**, so
`libemulatoratm` shipped no `atm_comp_mct.mod` and the driver failed to link
with `Cannot open module file 'atm_comp_mct.mod'`.  Enabled — which was only
possible after declaring the two undeclared variables that stopped the file
compiling in the first place.  Its `atm_factory.cpp`, which provides the
`emulator_create` the cap calls, was commented out for the integrated build
too.

**`emulator_common` did not compile inside E3SM at all.** It included
`moab/iMOAB.h` unconditionally and linked a MOAB target only the standalone
build creates, so the first case ever created with a C++ emulator component
died on `fatal error: moab/iMOAB.h: No such file or directory`. Fixed:
`EMULATOR_HAVE_MOAB` now follows E3SM's `USE_MOAB` in the integrated build —
false for an MCT-driver case, which is what these components run in — and the
resolution is printed at configure time. This is the class of bug a compset
exists to find.

**The newer cime defaults `COMP_INTERFACE` to `moab`, and the Fortran
emulator components only have MCT caps.** A case built that way segfaults in
`iMOAB_DefineTagStorage` on the first coupler step. `./xmlchange
COMP_INTERFACE=mct`, then `./case.build --clean-all` and rebuild. Worth fixing
properly by either giving the components MOAB caps or forcing the interface
from their `config_component.xml`.

## Adding things

**A new checkpoint family:** write a builder that fills a `ChannelTable`, and a
file-scope `RegisterChannelTable` next to it. Give something a reason to link
the file. Nothing else changes.

**A new backend:** implement `InferenceBackend`, register it in
`create_inference_backend.cpp` behind its own `EMULATOR_ENABLE_*`, add it to
`available_backends()`. Copy `stub_inference_backend.*` for the shape.

**A new component:** copy `emulatorocn`'s directory layout. Derive from
`Emulator`, keep the science in named pieces beside the class rather than
inside it, and take your I/O through an injected interface so the coupling
logic stays testable without a data file.
