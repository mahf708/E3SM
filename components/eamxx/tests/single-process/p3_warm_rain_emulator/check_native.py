#!/usr/bin/env python3
"""Native-replica report: hook raw rates (p3_hook_*) vs native P3 rates (extra_p3_diags),
split by liquid cloud fraction (read from the initial condition: P3 alone does not change
it). Exits 1 only if they disagree where cldfrac_liq == 1.
    check_native.py <output.nc> <initial_condition.nc>"""
import sys
import numpy as np
from netCDF4 import Dataset

d = Dataset(sys.argv[1])
nt = d['qc2qr_autoconv'].shape[0] - 1                     # step outputs (index 0 = initial state)
cf = np.broadcast_to(np.array(Dataset(sys.argv[2])['cldfrac_liq'][0]), (nt,) + d['qc2qr_autoconv'].shape[1:])
worst_full = 0.0
for hook, nat in (('p3_hook_qc2qr_autoconv_tend', 'qc2qr_autoconv'), ('p3_hook_qc2qr_accret_tend', 'qc2qr_accret')):
    h, n = np.array(d[hook][1:]), np.array(d[nat][1:])
    act = (np.abs(n) > 0) | (np.abs(h) > 0)
    rel = np.where(act, np.abs(h - n) / np.maximum(np.maximum(np.abs(h), np.abs(n)), 1e-300), 0.0)
    for name, sel in (('cldfrac=1', act & (cf >= 1.0)), ('cldfrac<1', act & (cf < 1.0))):
        if sel.any():
            r = rel[sel]
            print(f'{nat:15s} {name}: {sel.sum():6d} active, {100*np.mean(r < 1e-10):5.1f}% agree to 1e-10, '
                  f'median rel diff {np.median(r):.2e}, max {r.max():.2e}')
            if name == 'cldfrac=1':
                worst_full = max(worst_full, float(np.percentile(r, 99)))
print('p99 rel diff where cldfrac=1:', worst_full)
sys.exit(0 if worst_full < 1e-6 else 1)
