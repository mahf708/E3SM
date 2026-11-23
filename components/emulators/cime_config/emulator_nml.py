"""Helpers shared by the emulated components' buildnml scripts."""

import os
import subprocess


def python_info(python):
    """(sys.base_prefix, site-packages) of the emulators' interpreter."""
    out = subprocess.check_output(
        [python, "-I", "-c", "import site, sys; print(sys.base_prefix); print(':'.join(site.getsitepackages()))"],
        text=True).splitlines()
    return out[0], out[1]


def write_input_file(case, caseroot, comp, outdir, domain):
    """<comp>_in for the generic CPL7 cap, and copies in CaseDocs."""
    from CIME.utils import safe_copy

    rundir = case.get_value("RUNDIR")
    nml = os.path.join(rundir, f"{comp}_in")
    with open(nml, "w") as f:
        f.write("&emulator_inparm\n")
        f.write(f"  emulator_config = '{outdir}/emulator_config.yaml'\n")
        f.write(f"  coupling_plan   = '{outdir}/coupling_plan.yaml'\n")
        f.write(f"  domain_file     = '{domain}'\n")
        f.write("/\n")
    docs = os.path.join(caseroot, "CaseDocs")
    os.makedirs(docs, exist_ok=True)
    safe_copy(nml, os.path.join(docs, f"{comp}_in"))
    for name in ("emulator_config.yaml", "coupling_plan.yaml"):
        safe_copy(os.path.join(outdir, name), os.path.join(docs, f"emulator{comp}_{name}"))
