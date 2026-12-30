"""Write emulator_config.yaml and coupling_plan.yaml for an fme (ACE) atmosphere coupled to CPL7.

The atmosphere's inputs and outputs are CPL7's own x2a/a2x field names, so the cap binds them to the coupler's
attribute vectors by name and no mapping is configured anywhere else.

Usage:
  python make_ace_configs.py OUTDIR --checkpoint CKPT --initial-condition H0 --start ISO --co2-file NC
                             [--python-path DIRS] [--python-home DIR] [--device cuda] [--seed 0]
                             [--coupling-dt 1800] [--name atm] [--diagnostics NAME ...]
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts" / "config"))
sys.path.insert(0, str(HERE.parent))

from emulator_config_api import CoupledField, CouplingPlan, EmulatorConfig, Field, Model  # noqa: E402
from e3sm_fme.ace_atmosphere import A2X_EXTRA, X2A_FIELDS  # noqa: E402
from e3sm_fme.prescribed import AEROSOL_DEPOSITION  # noqa: E402
from e3sm_fme.surface import A2X_FIELDS  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("outdir", type=Path)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--initial-condition", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--co2-file", required=True)
    p.add_argument("--python-path", default="", help="colon-separated; e3sm_fme's parent is prepended")
    p.add_argument("--python-home", default="", help="the interpreter's sys.base_prefix, for embedding")
    p.add_argument("--device", default="")
    p.add_argument("--seed", default="0")
    p.add_argument("--coupling-dt", default="1800")
    p.add_argument("--name", default="atm")
    p.add_argument("--aerosol-files", default="", help="colon-separated prescribed aerosol deposition files")
    p.add_argument("--surface-layer", default="near_surface", choices=("near_surface", "lowest_level"))
    p.add_argument("--reference-height", default="10")
    p.add_argument("--fractions", default="training", choices=("training", "coupler"))
    p.add_argument("--monthly-means", default="", help="file name prefix of monthly means of all outputs")
    p.add_argument("--land-ts", default="coupler", choices=("coupler", "self", "fme"))
    p.add_argument("--forcing-file", default="", help="eam.h0 pattern to read SOLIN and CO2 from (checks against fme)")
    p.add_argument("--sw-partition", default="datm", choices=("datm", "erbs"))
    p.add_argument("--replay", default="", help="E3SM eam.h0 file pattern ({year}, {month}): replay it instead of "
                   "stepping ACE (diagnostic: the same coupling forced by E3SM's own atmosphere)")
    p.add_argument("--diagnostics", nargs="*", default=[],
                   help="ACE outputs to export under their own names (to cpl7 history or tests)")
    a = p.parse_args(argv)

    column = ["column"]
    inputs = [Field(name=n, dimensions=column) for n in X2A_FIELDS]
    aerosols = tuple(AEROSOL_DEPOSITION.values()) if a.aerosol_files else ()
    outputs = [Field(name=n, dimensions=column) for n in (*A2X_FIELDS, *A2X_EXTRA, *aerosols, *a.diagnostics)]
    python_path = ":".join(x for x in (str(HERE.parent), a.python_path) if x)
    options = {
        "python_module": "e3sm_fme.ace_atmosphere",
        "python_path": python_path,
        "checkpoint": a.checkpoint,
        "initial_condition": a.initial_condition,
        "start": a.start,
        "co2_file": a.co2_file,
        "seed": a.seed,
        "coupling_dt": a.coupling_dt,
    }
    if a.device:
        options["device"] = a.device
    if a.python_home:
        options["python_home"] = a.python_home
    if a.aerosol_files:
        options["aerosol_files"] = a.aerosol_files
    options["surface_layer"] = a.surface_layer
    options["reference_height"] = a.reference_height
    options["land_ts"] = a.land_ts
    options["fractions"] = a.fractions
    options["sw_partition"] = a.sw_partition
    if a.monthly_means:
        options["monthly_means"] = a.monthly_means
    if a.replay:
        options["replay"] = a.replay
    if a.forcing_file:
        options["forcing_file"] = a.forcing_file
    atm = EmulatorConfig(name=a.name, model=Model(backend="python", path=a.checkpoint, options=options),
                         dimensions=column, inputs=inputs, outputs=outputs)
    cpl7 = EmulatorConfig(name="ext", model=Model(backend="stub"), dimensions=column,
                          inputs=outputs, outputs=inputs)
    a.outdir.mkdir(parents=True, exist_ok=True)
    atm.write(a.outdir / "emulator_config.yaml")
    CouplingPlan(fields=[
        *(CoupledField(field=f, kind="state", sources=[cpl7], destinations=[atm]) for f in inputs),
        *(CoupledField(field=f, kind="flux" if f.name.startswith("F") else "state", sources=[atm],
                       destinations=[cpl7]) for f in outputs),
    ]).write(a.outdir / "coupling_plan.yaml")
    print(f"wrote {a.outdir}/emulator_config.yaml and coupling_plan.yaml "
          f"({len(inputs)} imports, {len(outputs)} exports)")


if __name__ == "__main__":
    main()
