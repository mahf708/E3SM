"""Compare two recordings of the same emulators' steps (see ``e3sm_fme/trace.py``), field by field.

Usage: python compare_traces.py REFERENCE_DIR OTHER_DIR [--steps atm.0,atm.1,ocn.0] [--rtol 1e-5]

For each step and field: the largest and the RMS difference over the points finite in both, the RMS relative to the
reference field's own spatial standard deviation, and how many points are finite in only one of them. Fields that agree
to ``rtol`` of their spatial standard deviation are only counted.
"""

import argparse
import re
from pathlib import Path

import numpy as np


def compare(a, b, rtol):
    rows, same = [], 0
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            rows.append((name, None, None, None, "only in " + ("reference" if name in a else "other")))
            continue
        x, y = a[name].astype(np.float64), b[name].astype(np.float64)
        fx, fy = np.isfinite(x), np.isfinite(y)
        both = fx & fy
        one = int((fx != fy).sum())
        if not both.any():
            continue
        d = np.abs(x - y)[both]
        scale = max(x[both].std(), abs(x[both].mean()) * 1e-3, 1e-30)
        rms = float(np.sqrt((d ** 2).mean()))
        if rms / scale <= rtol and not one:
            same += 1
        else:
            rows.append((name, float(d.max()), rms, rms / scale, f"{one} points finite in one only" if one else ""))
    return rows, same


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("other", type=Path)
    p.add_argument("--steps", default="")
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--top", type=int, default=0, help="only the N largest per step")
    args = p.parse_args()
    keys = {f.name for f in args.reference.glob("*.npz")} & {f.name for f in args.other.glob("*.npz")}
    if args.steps:
        want = {(s.split(".")[0], int(s.split(".")[1])) for s in args.steps.split(",")}
        keys = {k for k in keys if (k.split(".")[0], int(k.split(".")[1])) in want}
    for k in sorted(keys, key=lambda k: (k[:3], int(re.search(r"\d+", k).group()))):
        rows, same = compare(dict(np.load(args.reference / k)), dict(np.load(args.other / k)), args.rtol)
        print(f"== {k[:-4]}: {same} fields agree to {args.rtol:g}, {len(rows)} differ")
        rows.sort(key=lambda r: -(r[3] if r[3] is not None else np.inf))
        for name, mx, rms, rel, note in rows[: args.top or None]:
            print(f"   {name:42s} {note}" if mx is None else
                  f"   {name:42s} max {mx:10.3e}  rms {rms:10.3e}  rel {rel:8.1e}  {note}")


if __name__ == "__main__":
    main()
