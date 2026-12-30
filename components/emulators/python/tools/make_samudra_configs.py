"""Write emulator_config.yaml and coupling_plan.yaml for an fme Samudra ocean coupled to CPL7.

The ocean's inputs and outputs are CPL7's own x2o/o2x field names, so the cap binds them to the coupler's
attribute vectors by name and no mapping is configured anywhere else.

Usage:
  python make_samudra_configs.py OUTDIR --checkpoint CKPT --initial-condition FILES --static-file NC --start ISO
                                 [--python-path DIRS] [--python-home DIR] [--device cuda] [--seed 0]
                                 [--coupling-dt 1800] [--input-interval ending] [--name ocn]
                                 [--diagnostics NAME ...]
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts" / "config"))
sys.path.insert(0, str(HERE.parent))

from emulator_config_api import CoupledField, CouplingPlan, EmulatorConfig, Field, Model  # noqa: E402
from e3sm_fme.samudra_ocean import O2X_FIELDS, X2O_FIELDS  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("outdir", type=Path)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--initial-condition", required=True,
                   help="comma-separated netCDF files (fmeDepthCoarsening5D, fmeDerivedFields5D, "
                        "fmeSeaiceDerivedFields5D of the start month), or one merged file")
    p.add_argument("--static-file", default="", help="netCDF with LANDFRAC and sea_surface_fraction")
    p.add_argument("--start", required=True, help="a 5-day stamp, e.g. 1995-01-01T00:00:00")
    p.add_argument("--python-path", default="", help="colon-separated; e3sm_fme's parent is prepended")
    p.add_argument("--python-home", default="", help="the interpreter's sys.base_prefix, for embedding")
    p.add_argument("--device", default="")
    p.add_argument("--seed", default="0")
    p.add_argument("--coupling-dt", default="1800")
    p.add_argument("--input-interval", default="ending", choices=("ending", "starting"))
    p.add_argument("--forcing-source", default="coupler", choices=("coupler", "atmosphere"))
    p.add_argument("--monthly-means", default="", help="file name prefix of monthly means of all outputs")
    p.add_argument("--freezing-excess-ramp", default="", help="start,end (K) of the release's sea-ice ramp")
    p.add_argument("--name", default="ocn")
    p.add_argument("--diagnostics", nargs="*", default=[],
                   help="Samudra outputs or forcing channels to export under their own names")
    a = p.parse_args(argv)

    column = ["column"]
    inputs = [Field(name=n, dimensions=column) for n in X2O_FIELDS]
    outputs = [Field(name=n, dimensions=column) for n in (*O2X_FIELDS, *a.diagnostics)]
    python_path = ":".join(x for x in (str(HERE.parent), a.python_path) if x)
    options = {
        "python_module": "e3sm_fme.samudra_ocean",
        "python_path": python_path,
        "checkpoint": a.checkpoint,
        "initial_condition": a.initial_condition,
        "start": a.start,
        "seed": a.seed,
        "coupling_dt": a.coupling_dt,
        "input_interval": a.input_interval,
        "forcing_source": a.forcing_source,
    }
    for key, value in (("static_file", a.static_file), ("freezing_excess_ramp", a.freezing_excess_ramp),
                       ("monthly_means", a.monthly_means),
                       ("device", a.device), ("python_home", a.python_home)):
        if value:
            options[key] = value
    ocn = EmulatorConfig(name=a.name, model=Model(backend="python", path=a.checkpoint, options=options),
                         dimensions=column, inputs=inputs, outputs=outputs)
    cpl7 = EmulatorConfig(name="ext", model=Model(backend="stub"), dimensions=column,
                          inputs=outputs, outputs=inputs)
    a.outdir.mkdir(parents=True, exist_ok=True)
    ocn.write(a.outdir / "emulator_config.yaml")
    CouplingPlan(fields=[
        *(CoupledField(field=f, kind="flux" if f.name.startswith(("F", "PF")) else "state", sources=[cpl7],
                       destinations=[ocn]) for f in inputs),
        *(CoupledField(field=f, kind="flux" if f.name.startswith("F") else "state", sources=[ocn],
                       destinations=[cpl7]) for f in outputs),
    ]).write(a.outdir / "coupling_plan.yaml")
    print(f"wrote {a.outdir}/emulator_config.yaml and coupling_plan.yaml "
          f"({len(inputs)} imports, {len(outputs)} exports)")


if __name__ == "__main__":
    main()
