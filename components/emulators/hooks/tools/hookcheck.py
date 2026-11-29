#!/usr/bin/env python3
"""hookcheck: check a named-hook package against its contract (RFC 0001 §4.3).

    hookcheck.py CONTRACT.yaml PACKAGE_DIR [--reference FILE] [--write-reference N]

Checks, in order, and stops at the first failure:
  1. the contract is well formed (site, version, units on every field);
  2. package.yaml implements site@version and states the same units for every field;
  3. every file listed under sha256 matches;
  4. the package runs (python backend) on reference inputs and reproduces the
     reference outputs within its tolerances (rtol, atol attributes); masks are 0/1,
     outputs finite and within the contract's min/max.

The python backend is driven the way the E3SM runtime drives it:
create_emulator(config) -> obj.infer(inputs, outputs), with 1-D float64 arrays,
params as 1-element arrays among the inputs, masks among the outputs.

--write-reference N writes reference.nc from N synthetic points (inputs drawn
from the contract's min/max, or from --inputs-from a .npz). Package authors do
this once, from inputs that represent their training domain, and ship the file.
"""
import argparse, hashlib, importlib, os, sys
import numpy as np
import yaml


def fail(msg):
    print(f"FAIL {msg}")
    sys.exit(1)


def ok(msg):
    print(f"ok   {msg}")


def load_contract(path):
    c = yaml.safe_load(open(path))
    here = os.path.dirname(os.path.abspath(__file__))
    schema = next((f for f in (os.path.join(here, "contract.schema.json"),
                               os.path.join(here, "..", "contract", "contract.schema.json")) if os.path.exists(f)),
                  os.path.join(here, "contract.schema.json"))
    try:
        import json, jsonschema
        jsonschema.validate(c, json.load(open(schema)))
    except ImportError:
        print("WARN schema NOT checked: install jsonschema (pip install jsonschema)")
    except Exception as e:  # jsonschema.ValidationError
        fail(f"contract does not match contract/contract.schema.json: {getattr(e, 'message', e)}")
    for key in ("site", "version", "outputs"):
        if key not in c:
            fail(f"contract: missing '{key}'")
    for sec in ("inputs", "params", "outputs"):
        for name, f in (c.get(sec) or {}).items():
            if not isinstance(f, dict) or "units" not in f:
                fail(f"contract: {sec}.{name} has no units")
    c["key"] = f"{c['site']}@{c['version']}"
    ok(f"contract {c['key']}: {len(c.get('inputs') or {})} inputs, "
       f"{len(c.get('params') or {})} params, {len(c['outputs'])} outputs, "
       f"{len(c.get('masks') or {})} masks")
    return c


def check_package(c, pkg):
    p = yaml.safe_load(open(os.path.join(pkg, "package.yaml")))
    if p.get("implements") != c["key"]:
        fail(f"package implements {p.get('implements')}, contract is {c['key']}")
    units = p.get("units") or {}
    for sec in ("inputs", "params", "outputs"):
        for name, f in (c.get(sec) or {}).items():
            if name not in units:
                fail(f"package does not state units of '{name}'")
            if str(units[name]) != str(f["units"]):
                fail(f"'{name}': contract {f['units']}, package {units[name]}")
    ok(f"package implements {c['key']}; units agree")
    for fname, want in (p.get("sha256") or {}).items():
        got = hashlib.sha256(open(os.path.join(pkg, fname), "rb").read()).hexdigest()
        if got != want:
            fail(f"sha256 of {fname}")
    if p.get("sha256"):
        ok(f"sha256 of {len(p['sha256'])} files")
    must = [p["model"]] if p.get("model") else []
    mod = (p.get("options") or {}).get("python_module")
    if mod and os.path.exists(os.path.join(pkg, f"{mod}.py")):
        must.append(f"{mod}.py")
    unpinned = [f for f in must if f not in (p.get("sha256") or {})]
    if unpinned:
        print(f"WARN not pinned by sha256: {', '.join(unpinned)} (the runtime reports the package as unpinned)")
    return p


class LibTorchModel:
    """Drives a TorchScript module the way the libtorch backend does: inputs then
    params positionally, in contract order; outputs then masks, in contract order."""
    def __init__(self, path, c, opts):
        import torch
        self.torch, self.c = torch, c
        self.dtype = torch.float64 if opts.get("dtype", "float32") == "float64" else torch.float32
        self.m = torch.jit.load(path, map_location="cpu")

    def infer(self, inputs, outputs):
        t = self.torch
        args = [t.from_numpy(inputs[k]).to(self.dtype)
                for k in list(self.c.get("inputs") or {}) + list(self.c.get("params") or {})]
        with t.no_grad():
            res = self.m(*args)
        res = [res] if isinstance(res, t.Tensor) else list(res)
        names = list(self.c["outputs"]) + list(self.c.get("masks") or {})
        if len(res) != len(names):
            fail(f"TorchScript module returned {len(res)} tensors, contract has {len(names)} outputs+masks")
        for k, v in zip(names, res):
            outputs[k][:] = v.double().numpy()


def make_model(p, pkg, c):
    if p.get("backend") == "libtorch":
        return LibTorchModel(os.path.join(pkg, p["model"]), c, {k: str(v) for k, v in (p.get("options") or {}).items()})
    if p.get("backend") != "python":
        fail(f"hookcheck runs python and libtorch packages; this one is {p.get('backend')}")
    opts = {k: str(v) for k, v in (p.get("options") or {}).items()}
    for d in [pkg] + [x for x in opts.get("python_path", "").split(":") if x]:
        sys.path.insert(0, d)
    # Load extension modules as the runtime's python backend does (RTLD_DEEPBIND,
    # unless python_deepbind: "false"), so torch & co. use their own BLAS here too
    # Same rule as the runtime: auto = on unless libtorch is already loaded
    # (here: torch already imported, e.g. by a libtorch package)
    db = opts.get("python_deepbind", "auto").lower()   # YAML false arrives as "False"
    if db not in ("auto", "true", "false"):
        fail(f"python_deepbind must be auto, true or false, not {db!r}")
    if db == "auto":
        db = "false" if "torch" in sys.modules else "true"
    if db == "true" and not hasattr(os, "RTLD_DEEPBIND"):
        fail("python_deepbind: true, but this platform has no RTLD_DEEPBIND")
    flags = sys.getdlopenflags()
    if db == "true":
        sys.setdlopenflags(flags | os.RTLD_DEEPBIND)
    try:
        mod = importlib.import_module(opts["python_module"])
        cfg = dict(opts)
        cfg["model_path"] = os.path.join(pkg, p["model"]) if p.get("model") else ""
        return getattr(mod, opts.get("python_factory", "create_emulator"))(cfg)
    finally:
        sys.setdlopenflags(flags)


def shapes(c, inputs, given=None):
    """Output shapes: flat [n], or from per-field dims, with sizes read off the inputs."""
    batch = c.get("batch") or []
    fields = list((c.get("outputs") or {}).items()) + list((c.get("masks") or {}).items())
    has_dims = any(isinstance(f, dict) and f.get("dims") for _, f in
                   list((c.get("inputs") or {}).items()) + fields)
    if not has_dims:
        n = len(next(iter(inputs.values()))) if inputs else 0
        return {k: (n,) for k, _ in fields}
    size = dict(given or {})   # dims seen only on outputs (e.g. ngpt) must be given
    for k, f in (c.get("inputs") or {}).items():
        for d, s in zip(f.get("dims") or batch, np.shape(inputs[k])):
            if size.setdefault(d, s) != s:
                fail(f"input {k}: dim {d} is {s}, another input says {size[d]}")
    missing = {d for _, f in fields for d in (((f or {}).get("dims") if isinstance(f, dict) else None) or batch)
               if d not in size}
    if missing:
        fail(f"sizes of dims {sorted(missing)} are not visible from the inputs: give them (--dims, or reference outputs)")
    return {k: tuple(size[d] for d in ((f or {}).get("dims") if isinstance(f, dict) else None) or batch)
            for k, f in fields}


def run(c, model, inputs, params, sizes=None):
    ins = {k: np.ascontiguousarray(inputs[k], dtype=np.float64) for k in (c.get("inputs") or {})}
    for k in (c.get("params") or {}):
        ins[k] = np.array([params[k]], dtype=np.float64)
    # outputs start as NaN, as in the runtime: an output the package does not write fails
    outs = {k: np.full(shp, np.nan) for k, shp in shapes(c, inputs, sizes).items()}
    model.infer(ins, outs)
    return outs


def check_outputs(c, outs):
    for name, f in c["outputs"].items():
        v = outs[name]
        if not np.all(np.isfinite(v)):
            fail(f"{name} not finite")
        if "min" in f and np.any(v < float(f["min"])):
            fail(f"{name} below min")
        if "max" in f and np.any(v > float(f["max"])):
            fail(f"{name} above max")
    for m in (c.get("masks") or {}):
        if not np.all((outs[m] == 0) | (outs[m] == 1)):
            fail(f"mask {m} not 0/1")


def read_reference(path):
    """Returns (site, rtol, atol, cases). A case is a group with inputs/, params/,
    outputs/ subgroups; a file with those groups at the root is a single case.
    Several cases cover several param values (e.g. sunlit and shaded leaves)."""
    from netCDF4 import Dataset
    d = Dataset(path)
    def case(g):
        get = lambda s: {k: np.array(v[:], dtype=np.float64) for k, v in g.groups[s].variables.items()}
        return {"name": g.name, "inputs": get("inputs"), "outputs": get("outputs"),
                "params": {k: float(v[0]) for k, v in get("params").items()}}
    if "inputs" in d.groups:
        cases = [case(d)]
    else:
        cases = [case(g) for n, g in sorted(d.groups.items()) if n.startswith("case")]
    if not cases:
        fail(f"{path}: no inputs/params/outputs groups and no case* groups")
    out = (d.site, float(d.rtol), float(d.atol), cases)
    d.close()
    return out


def write_reference(path, c, inputs, params, outs, rtol, atol):
    from netCDF4 import Dataset
    d = Dataset(path, "w")
    d.site, d.rtol, d.atol = c["key"], rtol, atol
    d.createDimension("one", 1)
    for g, vals in (("inputs", inputs), ("outputs", outs)):
        grp = d.createGroup(g)
        for k, v in vals.items():
            v = np.asarray(v)
            dims = tuple(f"{k}_d{i}" for i in range(v.ndim))   # every field's own dims
            for nm, sz in zip(dims, v.shape):
                grp.createDimension(nm, sz)
            grp.createVariable(k, "f8", dims)[:] = v
    grp = d.createGroup("params")
    for k, v in params.items():
        grp.createVariable(k, "f8", ("one",))[:] = [v]
    d.close()


def ref_sizes(c, outputs):
    """Dim sizes read off the reference outputs (for dims no input carries)."""
    batch, size = c.get("batch") or [], {}
    for k, f in list((c.get("outputs") or {}).items()) + list((c.get("masks") or {}).items()):
        dims = ((f or {}).get("dims") if isinstance(f, dict) else None) or batch
        if k in outputs and len(dims) == np.ndim(outputs[k]):
            size.update(zip(dims, np.shape(outputs[k])))
    return size


def batch_invariance(c, p, model, cases):
    """Every reference case; see _batch_invariance."""
    worst, where, ntrials = 0.0, "", 0
    for i, case in enumerate(cases):
        r = _batch_invariance(c, model, case)
        if r is None:
            return
        w, wh, nt = r
        ntrials += nt
        if w > worst or (w == worst and wh and not where):
            worst, where = w, (f"case {i}, " if len(cases) > 1 else "") + wh
    declared = p.get("batch_invariant")
    if ntrials == 0:
        ok("batch invariance: not tested (reference cases too small; need >= 16 points)")
        return
    if not where:
        ok(f"batch invariance: bit-identical under {ntrials} adversarial batchings (permutation, odd splits)"
           + (f" over {len(cases)} cases" if len(cases) > 1 else "")
           + ("" if declared is not None else " (declare batch_invariant: true)"))
    elif declared is True:
        fail(f"package declares batch_invariant: true, but results differ by {worst:.2e} (relative; {where})")
    else:
        ok(f"batch invariance: NOT bit-identical (max rel diff {worst:.2e}, {where}); "
           f"declared batch_invariant: {declared}. replace-mode answers depend on decomposition")


def _batch_invariance(c, model, case):
    """Pointwise sites: the same points in another order, or in two batches, must
    give bit-identical results, or answers depend on the MPI decomposition."""
    if c.get("granularity", "pointwise") != "pointwise":
        ok("batch invariance: not tested (site is not pointwise; see the example's own column test)")
        return None
    ins, prm = case["inputs"], case["params"]
    n = len(next(iter(ins.values())))
    if n < 16:
        return 0.0, "", 0          # too small to split meaningfully; other cases decide
    base = run(c, model, ins, prm)
    # Adversarial batchings: a permutation, and splits at odd offsets so that
    # vectorised kernels see different tails (SIMD remainders, GEMM edge blocks).
    # A point must get the same bits whatever batch and position it lands in.
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    trials = [("permutation", perm, [n])]
    for cuts in ([1, n - 1], [7, n - 7], [13, 251, n - 264], [n // 2 + 3, n - n // 2 - 3]):
        if all(x > 0 for x in cuts) and sum(cuts) == n:
            trials.append((f"split {cuts}", np.arange(n), cuts))
    worst, where = 0.0, ""   # where != "" means some bits differ
    for name, order, sizes in trials:
        pieces, start = [], 0
        for sz in sizes:
            idx = order[start:start + sz]
            pieces.append((idx, run(c, model, {k: v[idx] for k, v in ins.items()}, prm)))
            start += sz
        for k in base:
            got = np.empty_like(base[k])
            for idx, out in pieces:
                got[idx] = out[k]
            # Compare bits (NaN == NaN only if same bits; -0.0 != 0.0)
            differ = got.view(np.uint64) != base[k].view(np.uint64)
            if not differ.any():
                continue
            with np.errstate(invalid="ignore"):
                d = np.abs(got - base[k]) / np.maximum(np.abs(base[k]), 1e-300)
            m = np.inf if np.isnan(d[differ]).any() else float(d[differ].max())
            if not where or m > worst:
                worst, where = m, f"{k}, {name}"
    return worst, where, len(trials)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("contract")
    ap.add_argument("package")
    ap.add_argument("--reference", help="default: PACKAGE/reference.nc")
    ap.add_argument("--write-reference", type=int, metavar="N")
    ap.add_argument("--inputs-from", help=".npz with input arrays (and params) for --write-reference")
    ap.add_argument("--dims", nargs="*", default=[], metavar="NAME=SIZE",
                    help="sizes of dims no input carries (e.g. ngpt=16), for --write-reference")
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--atol", type=float, default=0.0)
    a = ap.parse_args()

    c = load_contract(a.contract)
    p = check_package(c, a.package)
    model = make_model(p, a.package, c)
    ref_path = a.reference or os.path.join(a.package, "reference.nc")

    if a.write_reference:
        rng = np.random.default_rng(0)
        src = np.load(a.inputs_from) if a.inputs_from else {}
        inputs, params = {}, {}
        for k, f in (c.get("inputs") or {}).items():
            # from a file: as given (shaped arrays for dims contracts); else N synthetic points
            inputs[k] = np.asarray(src[k]) if k in src else \
                rng.uniform(float(f.get("min", 0)), float(f.get("max", 1)), a.write_reference)
        for k in (c.get("params") or {}):
            params[k] = float(src[k]) if k in src else 1.0
        outs = run(c, model, inputs, params, {k: int(v) for k, v in (d.split("=") for d in a.dims)})
        check_outputs(c, outs)
        write_reference(ref_path, c, inputs, params, outs, a.rtol, a.atol)
        ok(f"wrote {ref_path} ({a.write_reference} points)")
        return

    if not os.path.exists(ref_path):
        fail(f"no reference file {ref_path}")
    site, rtol, atol, cases = read_reference(ref_path)
    if site != c["key"]:
        fail(f"reference is for {site}")
    worst, npts = 0.0, 0
    for case in cases:
        for k, f in (c.get("inputs") or {}).items():   # the runtime refuses out-of-range inputs
            v = np.asarray(case["inputs"][k])
            if ("min" in f and np.any(v < float(f["min"]))) or ("max" in f and np.any(v > float(f["max"]))):
                fail(f"{case['name']}: reference input {k} is outside its contract range")
        outs = run(c, model, case["inputs"], case["params"], ref_sizes(c, case["outputs"]))
        check_outputs(c, outs)
        for k, want in case["outputs"].items():
            got = outs[k]
            if not np.allclose(got, want, rtol=rtol, atol=atol):
                bad = np.argmax(np.abs(got - want) - atol - rtol * np.abs(want))
                fail(f"{case['name']}: {k} differs from reference at point {bad}: {got[bad]!r} vs {want[bad]!r}")
            scale = np.maximum(np.abs(want), 1e-300)
            worst = max(worst, float(np.max(np.abs(got - want) / scale)))
        npts += len(next(iter(outs.values())))
    ok(f"reproduces {ref_path} ({len(cases)} case(s), {npts} points, "
       f"max rel diff {worst:.2e}, rtol {rtol:g})")
    for case in cases:  # reference params must be ones the package says it supports
        for k, v in case["params"].items():
            r = (p.get("params") or {}).get(k) or {}
            if ("min" in r and v < float(r["min"])) or ("max" in r and v > float(r["max"])):
                fail(f"{case['name']}: reference uses {k}={v}, outside the package's params range {r}")
    batch_invariance(c, p, model, cases)
    print("PASS")


if __name__ == "__main__":
    main()
