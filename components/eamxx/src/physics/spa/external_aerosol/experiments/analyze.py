#!/usr/bin/env python3
"""Summarize the runs made by run_case.py: tables (csv) and figures (png).

  analyze.py <dir given to run_case.py --out> <dir for results>
"""

import csv
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np

GRAV = 9.80616
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
START_HOUR = 61100 / 3600.0      # run_t0, UTC
WINDOW = (18.0, 22.0)            # UTC hours with cumulus in this case
DOSE = {"bg_n30": 30, "bg_n100": 100, "bg_n300": 300, "bg_n1000": 1000, "bg_n3000": 3000}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.axisbelow": True, "font.size": 10,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 10.5,
                     "axes.titlelocation": "left", "lines.linewidth": 2})


def load(root, member, case):
    path = glob.glob(f"{root}/m{member}/{case}/{case}.INSTANT*.nc")
    return netCDF4.Dataset(path[0]) if path else None


def hours(d):
    return START_HOUR + 24 * np.asarray(d["time"][:])


def in_cloud_number(d, sel=slice(None)):
    """Droplets per mg of cloudy air at each time. nc is a grid mean, so divide by cloud fraction."""
    g = lambda v: np.ma.filled(d[v][sel].astype(float), 0.0)
    air, qc, cf = g("pseudo_density"), g("qc"), g("cldfrac_liq")
    cloudy = (qc > 1e-6) & (cf > 1e-3)
    area = np.where(cloudy, cf * air, 0.0).sum((1, 2))
    drops = np.where(cloudy, g("nc") * air, 0.0).sum((1, 2))
    return np.divide(drops, area, out=np.full(area.shape, np.nan), where=area > 0) * 1e-6


def metrics(d):
    """Means over the cloudy window. Step 0 is skipped: radiation has not run yet."""
    t = hours(d)
    w = (t >= WINDOW[0]) & (t <= WINDOW[1])
    get = lambda v: np.ma.filled(d[v][w].astype(float), np.nan)
    return {
        "droplets_per_mg": float(np.nanmean(in_cloud_number(d, w))),
        "lwp_g_m2": float(get("LiqWaterPath").mean() * 1e3),
        # precip_liq_surf_mass is the amount in the last 100 s step
        "rain_mm_day": float(get("precip_liq_surf_mass").mean() / 100.0 * 86400.0),
        "sw_up_toa": float(get("SW_up_toa").mean()),
        "sw_dn_sfc": float(get("SW_dn_sfc").mean()),
        "aod_visible": float(get("aero_tau_sw")[:, :, 10].sum(-1).mean()),
        "column_ccn_m2": float((get("nccn") * get("pseudo_density_dry") / GRAV).sum(-1).mean()),
    }


def summarize(root, out):
    members = sorted(int(Path(p).name[1:]) for p in glob.glob(f"{root}/m[0-9]*"))
    rows = {}
    for m in members:
        for p in sorted(glob.glob(f"{root}/m{m}/*/")):
            c = Path(p).name
            d = load(root, m, c)
            if d is not None and len(d["time"]) > 100:
                rows[m, c] = metrics(d)
    keys = list(next(iter(rows.values())))
    with open(out / "members.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["member", "case", *keys])
        for (m, c), v in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            w.writerow([m, c, *(f"{v[k]:.6g}" for k in keys)])
    cases = sorted({c for _, c in rows})
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "members", *(f"{k}{s}" for k in keys for s in ("", "_sd")),
                    *(f"d_{k}{s}" for k in keys for s in ("", "_se"))])
        for c in cases:
            ms = [m for m in members if (m, c) in rows]
            a = np.array([[rows[m, c][k] for k in keys] for m in ms])
            pair = [m for m in ms if (m, "none") in rows]
            b = np.array([[rows[m, c][k] - rows[m, "none"][k] for k in keys] for m in pair])
            sd = a.std(0, ddof=1) if len(ms) > 1 else a[0] * np.nan
            se = b.std(0, ddof=1) / np.sqrt(len(pair)) if len(pair) > 1 else b[0] * np.nan
            w.writerow([c, len(ms), *(f"{x:.5g}" for i in range(len(keys)) for x in (a.mean(0)[i], sd[i])),
                        *(f"{x:.5g}" for i in range(len(keys)) for x in (b.mean(0)[i], se[i]))])
    return members, rows


def fig_dose(members, rows, out):
    panels = [("droplets_per_mg", "In-cloud droplet number (per mg)"),
              ("lwp_g_m2", "Liquid water path (g m$^{-2}$)"),
              ("rain_mm_day", "Surface rain (mm day$^{-1}$)"),
              ("sw_up_toa", "Reflected SW at TOA (W m$^{-2}$)")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), constrained_layout=True)
    cases = [c for c in DOSE if (members[0], c) in rows]
    x = np.array([DOSE[c] for c in cases])
    for ax, (k, title) in zip(axes, panels):
        y = np.array([[rows[m, c][k] for c in cases] for m in members if (m, cases[0]) in rows])
        ax.plot(x, y.T, "o", ms=4, color=BLUE, alpha=0.35, mec="none")
        ax.plot(x, y.mean(0), "o-", ms=7, color=BLUE, mec="white", label="Particula background")
        u = np.array([[rows[m, f"ccn_uniform_{DOSE[c]}"][k] for c in cases] for m in members
                      if (m, f"ccn_uniform_{DOSE[cases[0]]}") in rows])
        if u.size:
            ax.plot(x, u.mean(0), "s-", ms=6, color=AQUA, mec="white", label="Uniform CCN, no optics")
        for ref, color, ls, lab in (("none", MUTED, ":", "No aerosol"), ("spa", ORANGE, "--", "Stock SPA")):
            r = [rows[m, ref][k] for m in members if (m, ref) in rows]
            if r:
                ax.axhline(np.mean(r), color=color, ls=ls, label=lab)
        ax.set(xscale="log", title=title, xlabel="Aerosol number (per mg of air)")
        ax.set_xticks(x, [str(v) for v in x])
        ax.minorticks_off()
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(out / "dose_response.png", dpi=170)


def fig_pathway(members, rows, out):
    cases = [("bg_n1000_optics_only", "Optics only"), ("bg_n1000_ccn_only", "CCN only"), ("bg_n1000", "Both")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), constrained_layout=True)
    fig.suptitle("1000 particles per mg, relative to no aerosol (bars: mean, dots: members)",
                 x=0.01, ha="left", fontsize=11)
    for ax, (k, title) in zip(axes, [("sw_up_toa", "Reflected SW at TOA, change (W m$^{-2}$)"),
                                     ("sw_dn_sfc", "Surface downward SW, change (W m$^{-2}$)"),
                                     ("lwp_g_m2", "Liquid water path, change (g m$^{-2}$)")]):
        for i, (c, _) in enumerate(cases):
            d = np.array([rows[m, c][k] - rows[m, "none"][k] for m in members if (m, c) in rows])
            ax.bar(i, d.mean(), width=0.55, color=BLUE)
            ax.plot(np.full(d.size, i), d, "o", ms=5, color=INK, mec="white", alpha=0.8)
        ax.axhline(0, color=MUTED, lw=1)
        ax.grid(axis="x", visible=False)
        ax.set_xticks(range(3), [lab for _, lab in cases])
        ax.set_title(title)
    fig.savefig(out / "pathways.png", dpi=170)


def budget(root, m, case):
    with open(f"{root}/m{m}/{case}/particula_budget.csv") as f:
        r = list(csv.DictReader(f))
    return {k: np.array([float(x[k]) for x in r]) for k in r[0] if k != "timestamp"}


def fig_growth(root, members, rows, out):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), constrained_layout=True)
    for case, color, lab in (("grow_on", BLUE, "Chemistry on"), ("grow_off", ORANGE, "Chemistry off")):
        b = budget(root, 1, case)
        t = START_HOUR + b["step"] * 100 / 3600
        axes[0].plot(t, b["mean_dry_radius"] * 1e9, color=color, label=lab)
        axes[1].plot(t, 100 * b["ccn_fraction"], color=color)
        ys = []
        for m in members:
            d = load(root, m, case)
            if d is None:
                continue
            ys.append(in_cloud_number(d))
            td = hours(d)
        y = np.array(ys)
        axes[2].plot(td, y.T, color=color, lw=0.7, alpha=0.35)
        axes[2].plot(td, y.mean(0), color=color)
    b = budget(root, 1, "grow_on")
    t = START_HOUR + b["step"] * 100 / 3600
    for k, color, lab in (("gas_a_kg", AQUA, "Gas A"), ("gas_b_kg", ORANGE, "Gas B"),
                          ("condensed_b_kg", BLUE, "B on particles")):
        axes[3].plot(t, b[k] / 1e3, color=color, label=lab)
    axes[0].legend(frameon=False)
    axes[3].legend(frameon=False)
    for ax, title in zip(axes, ["Mean dry radius (nm)", "Particles that are CCN at 0.1% (%)",
                                "In-cloud droplet number (per mg)", "Domain mass (t), chemistry on"]):
        ax.set(title=title, xlabel="Hour (UTC)")
        ax.set_ylim(bottom=0)
    fig.savefig(out / "growth.png", dpi=170)


def fig_plume(root, out):
    d = load(root, 1, "plume")
    t = hours(d)
    col = (d["particula_number"][:].astype(float) * d["pseudo_density"][:] / GRAV).sum(-1) / 1e12
    x, y = np.asarray(d["lon"][:]), np.asarray(d["lat"][:])
    nx = len(np.unique(np.round(x)))
    order = np.lexsort((np.round(x), np.round(y)))
    want = [START_HOUR + h for h in (100 / 1800, 1, 3, 6)]
    idx = [max(1, int(np.argmin(abs(t - w)))) for w in want]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), constrained_layout=True)
    for ax, i in zip(axes, idx):
        im = ax.imshow(col[i][order].reshape(-1, nx), origin="lower", extent=(0, 50, 0, 50),
                       cmap="Blues", vmin=0, vmax=col[idx[0]].max())
        ax.grid(False)
        ax.set(title=f"{t[i] - START_HOUR:.1f} h after release", xlabel="x (km)")
    axes[0].set_ylabel("y (km)")
    fig.colorbar(im, ax=axes, label="Column number (10$^{12}$ m$^{-2}$)")
    fig.savefig(out / "plume.png", dpi=170)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    members, rows = summarize(root, out)
    fig_dose(members, rows, out)
    fig_pathway(members, rows, out)
    fig_growth(root, members, rows, out)
    fig_plume(root, out)


if __name__ == "__main__":
    main()
