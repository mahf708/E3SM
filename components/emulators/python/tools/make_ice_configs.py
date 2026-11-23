"""Write emulator_config.yaml and coupling_plan.yaml for the sea ice of an emulated ocean (e3sm_fme.sea_ice).

Usage: python make_ice_configs.py OUTDIR [--python-path DIRS] [--python-home DIR] [--skin energy_balance|prescribed]
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts" / "config"))
sys.path.insert(0, str(HERE.parent))

from create_emulator_config_files import CoupledField, CouplingPlan, EmulatorConfig, Field, Model  # noqa: E402
from e3sm_fme.sea_ice import I2X_FIELDS, X2I_FIELDS  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("outdir", type=Path)
    p.add_argument("--python-path", default="")
    p.add_argument("--python-home", default="")
    p.add_argument("--skin", default="energy_balance", choices=("energy_balance", "prescribed"))
    p.add_argument("--name", default="ice")
    a = p.parse_args(argv)
    column = ["column"]
    inputs = [Field(name=n, dimensions=column) for n in X2I_FIELDS]
    outputs = [Field(name=n, dimensions=column) for n in I2X_FIELDS]
    options = {"python_module": "e3sm_fme.sea_ice",
               "python_path": ":".join(x for x in (str(HERE.parent), a.python_path) if x),
               "skin": a.skin}
    if a.python_home:
        options["python_home"] = a.python_home
    ice = EmulatorConfig(name=a.name, model=Model(backend="python", path="", options=options),
                         dimensions=column, inputs=inputs, outputs=outputs)
    cpl7 = EmulatorConfig(name="cpl7", model=Model(backend="stub"), dimensions=column, inputs=outputs, outputs=inputs)
    a.outdir.mkdir(parents=True, exist_ok=True)
    ice.write(a.outdir / "emulator_config.yaml")
    CouplingPlan(fields=[
        *(CoupledField(field=f, kind="state", sources=[cpl7], destinations=[ice]) for f in inputs),
        *(CoupledField(field=f, kind="flux" if f.name.startswith("F") else "state", sources=[ice],
                       destinations=[cpl7]) for f in outputs),
    ]).write(a.outdir / "coupling_plan.yaml")
    print(f"wrote {a.outdir}/emulator_config.yaml and coupling_plan.yaml ({len(inputs)} imports, {len(outputs)} exports)")


if __name__ == "__main__":
    main()
