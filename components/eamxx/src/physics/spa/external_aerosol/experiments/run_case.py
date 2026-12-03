#!/usr/bin/env python3
"""Run doubly periodic CASS cases with different aerosol providers.

Builds each run directory from the input.yaml and namelist.nl that CMake rendered for
the homme_shoc_cld_spa_p3_rrtmgp_pg2_dp test, then launches that test's executable.

  run_case.py --build <eamxx build dir> --out <dir for runs> [--nsteps 60] [-n 2] CASE...

Use --list to see the cases.
"""

import argparse
import copy
import os
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
TEST = "homme_shoc_cld_spa_p3_rrtmgp_pg2_dp"
AREA = 5000.0 * 5000.0  # pg2 columns of the 5x5-element, 50 km fixture

PARTICULA = dict(release="background", release_p_top=70000.0, particles_per_cell=8,
                 number_per_kg=1.0e8)


def particula(**options):
    return dict(provider="particula_aerosol", options={**PARTICULA, **options})


CASES = {
    # Interface checks
    "spa": {},
    "spa_record": dict(record=True),
    "replay": dict(provider="replay_aerosol", options=dict(mode="replay")),
    # No aerosol at all, the reference for aerosol effects
    "none": dict(provider="replay_aerosol", options=dict(mode="constant")),
    # A plume released in the middle of the domain
    "plume": particula(release="plume", number_per_kg=1.0e9, snapshot_every=15),
    "plume_dry_optics": particula(release="plume", number_per_kg=1.0e9, wet_optics=False),
    # Uniform background below 700 hPa, varying only the number of particles
    "bg_n30": particula(number_per_kg=3.0e7),
    "bg_n100": particula(number_per_kg=1.0e8),
    "bg_n300": particula(number_per_kg=3.0e8),
    "bg_n1000": particula(number_per_kg=1.0e9),
    "bg_n3000": particula(number_per_kg=3.0e9),
    # The CCN of the bg_n* cases (a quarter of the number) without sampling noise or optics
    **{f"ccn_uniform_{n}": dict(provider="replay_aerosol",
                                options=dict(mode="constant", nccn=0.25e6 * n))
       for n in (30, 100, 300, 1000, 3000)},
    # P3 takes max(nc, nccn*cldfrac), so noise in nccn raises nc. More particles, less noise
    "bg_n1000_ppc32": particula(number_per_kg=1.0e9, particles_per_cell=32, publish_optics=False),
    "bg_n1000_ppc128": particula(number_per_kg=1.0e9, particles_per_cell=128, publish_optics=False),
    # Split the n1000 case by pathway
    "bg_n1000_ccn_only": particula(number_per_kg=1.0e9, publish_optics=False),
    "bg_n1000_optics_only": particula(number_per_kg=1.0e9, publish_ccn=False),
    # Seeds too small to be CCN at 0.1% that grow by condensing the product of A -> B
    "grow_off": particula(number_per_kg=3.0e8, seed_median_radius=30e-9, seed_gsd=1.4,
                          particles_per_cell=32,
                          gas_a="precursor_a", gas_b="vapor_b", initial_gas_a=5.0e-9,
                          rate_a_to_b=0.0),
    "grow_on": particula(number_per_kg=3.0e8, seed_median_radius=30e-9, seed_gsd=1.4,
                          particles_per_cell=32,
                         gas_a="precursor_a", gas_b="vapor_b", initial_gas_a=5.0e-9,
                         rate_a_to_b=2.0e-4),
}

# Output fields. Horizontal means and surface values use EAMxx output expressions.
PROFILES = ["qc", "nc", "qr", "qv", "T_mid", "cldfrac_liq", "nccn", "p_mid", "tke"]
FIELDS = [f"{f}_avg := {f}.mean('col')" for f in PROFILES] + [
    "SW_dn_sfc := SW_flux_dn.isel(lev=-1)", "SW_up_toa := SW_flux_up.isel(lev=0)",
    "LW_up_toa := LW_flux_up.isel(lev=0)", "LiqWaterPath", "RainWaterPath",
    "precip_liq_surf_mass", "nccn", "nc", "qc", "cldfrac_liq", "T_mid", "qv",
    "pseudo_density", "pseudo_density_dry", "p_mid", "aero_tau_sw"]


def configure(name, spec, args, rundir):
    cfg = yaml.safe_load((args.test_dir / "input.yaml").read_text())
    cfg["time_stepping"]["number_of_steps"] = args.nsteps
    cfg["initial_conditions"]["perturbation_random_seed"] = args.member
    physics = cfg["eamxx"]["physics"]
    physics["rrtmgp"]["do_aerosol_rad"] = True
    mic = physics["mac_aero_mic"]
    spec = copy.deepcopy(spec)
    if spec.get("record") or "provider" in spec:
        options = spec.get("options", dict(mode="record"))
        if spec.get("provider") == "particula_aerosol":
            options["seed"] = args.member
        proc = dict(py_module_name=spec.get("provider", "replay_aerosol"),
                    py_module_path=str(HERE.parent), provider_options=options)
        if spec.get("record"):
            proc["observe_feedback"] = True
            procs = ["tms", "shoc", "cld_fraction", "spa", "external_aerosol", "p3"]
        else:
            procs = ["tms", "shoc", "cld_fraction", "external_aerosol", "p3"]
            del mic["spa"]
        if spec.get("provider") == "replay_aerosol" and options["mode"] == "replay":
            options["prefix"] = str(args.out / f"m{args.member}" / "spa_record" / "spa_record")
        if spec.get("provider") == "particula_aerosol":
            options["optics_cache"] = str(args.out / "optics")
            proc.update(winds=True, pressure_motion=True, vertical_mixing=True,
                        water_heat_exchange=True, plane_cell_area_m2=AREA,
                        number_diagnostics=["particula_number"],
                        mass_diagnostics=["particula_water"])
            mic["shoc"]["export_mix_dz"] = True
            if options.get("gas_a"):
                gases = [options["gas_a"], options["gas_b"]]
                proc["mass_tracers"] = gases
                ic = cfg["initial_conditions"]["constant_fields"]["overrides"]
                ic.update({g: 0.0 for g in gases})
        mic["atm_procs_list"] = procs
        mic["external_aerosol"] = proc
    cfg["scorpio"]["output_yaml_files"] = ["output.yaml"]
    fields = list(FIELDS)
    if spec.get("provider") == "particula_aerosol":
        fields += ["particula_number", "particula_water"]
        if spec["options"].get("gas_a"):
            fields += [spec["options"]["gas_a"], spec["options"]["gas_b"]]
    out = dict(filename_prefix=name, averaging_type="instant", max_snapshots_per_file=100000,
               fields=dict(physics_pg2=dict(field_names=fields)),
               output_control=dict(frequency=args.every, frequency_units="nsteps"))
    for fname, data in (("input.yaml", cfg), ("output.yaml", out)):
        (rundir / fname).write_text("%YAML 1.1\n---\n" + yaml.safe_dump(data, sort_keys=False)
                                    + "...\n")
    (rundir / "namelist.nl").write_text((args.test_dir / "namelist.nl").read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="*")
    p.add_argument("--build", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--nsteps", type=int, default=60)
    p.add_argument("--every", type=int, default=1, help="output frequency in steps")
    p.add_argument("--member", type=int, default=1,
                   help="seed of the initial T perturbation and of the particle release")
    p.add_argument("-n", "--ranks", type=int, default=2)
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.list:
        print("\n".join(CASES))
        return 0
    if not (args.build and args.out and args.cases):
        p.error("--build, --out and at least one case are required")
    args.out = args.out.resolve()
    args.test_dir = args.build.resolve() / "tests/multi-process/dynamics_physics" / TEST
    status = 0
    for name in args.cases:
        rundir = args.out / f"m{args.member}" / name
        rundir.mkdir(parents=True, exist_ok=True)
        configure(name, CASES[name], args, rundir)
        env = dict(os.environ, OMP_NUM_THREADS="1")
        with open(rundir / "run.log", "w") as log:
            rc = subprocess.run(["mpirun", "-n", str(args.ranks), str(args.test_dir / TEST)],
                                cwd=rundir, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        print(f"{name}: {'ok' if rc == 0 else f'FAILED ({rc}), see {rundir}/run.log'}", flush=True)
        status |= rc != 0
    return status


if __name__ == "__main__":
    sys.exit(main())
