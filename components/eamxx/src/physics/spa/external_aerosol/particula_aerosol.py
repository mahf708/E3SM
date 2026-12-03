"""Particle-resolved aerosol for EAMxx's external_aerosol process, using Particula.

EAMxx calls create_provider(context, options) once and provider.step(timestamp,
dt, fields) every physics step, after SHOC/cld_fraction and before P3.

The provider owns a set of weighted particles. Each one represents many identical
real particles and carries its position (x, y in m, p in Pa), a seed mass, a mass of
condensed organic vapor and a mass of liquid water. Every step it

  1. moves particles with the host wind and omega, and optionally between levels at
     random, as SHOC's eddy diffusivity would mix a tracer;
  2. (optional) converts gas A to gas B and condenses B on particles, charging each
     cell for the time particles spent in it;
  3. (optional) re-equilibrates particle water with the humidity of the cell the
     particle is in, returning the water and latent heat exchanged to the host;
  4. fills nccn, aero_tau_sw, aero_ssa_sw, aero_g_sw and aero_tau_lw.

Particula supplies the aerosol physics: kappa-Koehler equilibrium growth, the CCN
critical diameter, Fuchs-Sutugin uptake, refractive index mixing and Mie scattering.
Transport and the bookkeeping that ties particles to host cells are written here.

Every rank holds all the particles and all the columns, and uses the same random
numbers. Results do not depend on the rank count for given host fields, but this is
only suitable for small doubly periodic domains.
"""

import csv
import hashlib
import os
from pathlib import Path

import numpy as np
from mpi4py import MPI

from particula.dynamics.condensation.mass_transfer import (
    get_first_order_mass_transport_k,
)
from particula.gas.properties.mean_free_path import get_molecule_mean_free_path
from particula.optics.cross_sections import get_cross_sections
from particula.optics.humidity import hydrate_index, subsaturated_growth
from particula.optics.mie import get_mie_efficiencies
from particula.particles.properties.kappa_kohler import (
    get_kappa_kohler_critical_dry_diameter,
)
from particula.particles.properties.kelvin_effect_module import get_kelvin_radius
from particula.particles.properties.knudsen_number_module import get_knudsen_number
from particula.particles.properties.vapor_correction_module import (
    get_vapor_transition_correction,
)

GRAV = 9.80616       # m/s2, EAMxx physics::Constants::gravit
RDRY = 287.042       # J/kg/K
EPS = 18.016 / 28.966  # Mw/Md, as in EAMxx
RHO_W = 1000.0       # kg/m3
M_W = 0.01801528     # kg/mol
SIGMA_W = 0.072      # N/m

# Band limits (1/cm) of rrtmgp-data-sw-g112-210809.nc and rrtmgp-data-lw-g128-210809.nc
SW_BANDS = np.array([[820, 2680], [2680, 3250], [3250, 4000], [4000, 4650], [4650, 5150],
                     [5150, 6150], [6150, 7700], [7700, 8050], [8050, 12850], [12850, 16000],
                     [16000, 22650], [22650, 29000], [29000, 38000], [38000, 50000]], float)
LW_BANDS = np.array([[10, 250], [250, 500], [500, 630], [630, 700], [700, 820], [820, 980],
                     [980, 1080], [1080, 1180], [1180, 1390], [1390, 1480], [1480, 1800],
                     [1800, 2080], [2080, 2250], [2250, 2390], [2390, 2680], [2680, 3250]], float)

DEFAULTS = dict(
    seed=1, substep_seconds=5.0, turbulent_mixing=True,
    # Release. "background" fills every cell below (at higher p than) release_p_top;
    # "plume" also restricts it to a box, given as fractions of the domain.
    release="background", release_p_top=70000.0,
    plume_x0=0.3, plume_x1=0.7, plume_y0=0.3, plume_y1=0.7,
    particles_per_cell=8, number_per_kg=1.0e8,
    seed_median_radius=50e-9, seed_gsd=1.6, seed_density=1770.0, kappa_seed=0.6,
    # Gas A -> gas B -> particles. Off unless both tracer names are set.
    gas_a="", gas_b="", initial_gas_a=0.0, rate_a_to_b=0.0,
    b_molar_mass=0.15, b_density=1400.0, b_diffusivity=7.0e-6, b_accommodation=1.0,
    kappa_b=0.1,
    # Water and optics
    water=True, rh_max=0.98, wet_optics=True, ccn_supersaturation=0.001,
    dry_index_real=1.53, dry_index_imag=0.0,
    # Feedback switches: zero what the host sees while the particles still evolve
    publish_ccn=True, publish_optics=True,
    # Output
    budget_file="particula_budget.csv", snapshot_every=0, snapshot_prefix="particles",
    checkpoint_every=0, checkpoint_prefix="particula_state", optics_cache="particula_optics",
)


def convert(default, value):
    """Give an option the type of its default. CIME cases pass every option as a
    string, and bool("false") is True."""
    if isinstance(default, bool) and isinstance(value, str):
        if value.strip().lower() not in ("true", "false"):
            raise ValueError(f"Expected true or false, got {value!r}")
        return value.strip().lower() == "true"
    return type(default)(value)


def saturation_pressure_liquid(t):
    """Buck (1981) saturation vapor pressure over liquid water [Pa], also below 0 C."""
    c = np.asarray(t) - 273.15
    return 611.21 * np.exp((18.678 - c / 234.5) * c / (257.14 + c))


def sphere_radius(volume):
    return np.cbrt(3.0 * volume / (4.0 * np.pi))


class OpticsTable:
    """Band-mean Mie efficiencies on a (wet radius, water volume fraction) grid.

    Calling Mie for every particle, band and step is too slow in python, so tabulate
    Particula's efficiencies once and interpolate. Weights are the Planck function at
    5778 K (shortwave) or 288 K (longwave) at `nquad` midpoints in wavenumber.
    """

    def __init__(self, dry_index, nquad=8, nr=180, nf=33, cache=None):
        self.logr = np.linspace(np.log(5e-9), np.log(1e-5), nr)
        # Finer near f=1, where dilute particles live
        self.f = 1.0 - np.linspace(1.0, 0.0, nf) ** 1.5
        self.dry_index = complex(dry_index)
        key = hashlib.sha1(repr((self.dry_index, nquad, nr, nf, "v1")).encode()).hexdigest()[:12]
        path = f"{cache}_{key}.npz" if cache else None
        if path and os.path.exists(path):
            with np.load(path) as d:
                self.table = d["table"]
            return
        water = np.loadtxt(Path(__file__).parent / "data/water_index_segelstein.csv",
                           delimiter=",")
        radius = np.exp(self.logr)[:, None]
        ratio = np.where(self.f < 1, self.f / np.maximum(1 - self.f, 1e-300), 1e12)
        # last axis: Q_ext, Q_sca, g*Q_sca, Q_abs
        self.table = np.zeros((len(SW_BANDS) + len(LW_BANDS), nr, nf, 4))
        for b, (lo, hi) in enumerate(np.concatenate([SW_BANDS, LW_BANDS])):
            nu = lo + (np.arange(nquad) + 0.5) * (hi - lo) / nquad
            temp = 5778.0 if b < len(SW_BANDS) else 288.0
            w = nu**3 / np.expm1(1.438777 * nu / temp)
            for wt, lam in zip(w / w.sum(), 1e-2 / nu):
                m_w = complex(np.interp(lam * 1e6, water[:, 0], water[:, 1]),
                              np.interp(lam * 1e6, water[:, 0], water[:, 2]))
                idx = hydrate_index(self.dry_index, m_w, ratio)
                e = get_mie_efficiencies(radius, lam, idx[None, :])
                self.table[b] += wt * np.stack(
                    [e.extinction, e.scattering, e.asymmetry * e.scattering, e.absorption], -1)
        if path:
            np.savez(path, table=self.table)

    def __call__(self, radius, water_fraction):
        """Return (band, particle, 4) cross sections [m2] by bilinear interpolation."""
        lr = np.clip(np.log(radius), self.logr[0], self.logr[-1])
        i = np.clip(np.searchsorted(self.logr, lr) - 1, 0, self.logr.size - 2)
        a = (lr - self.logr[i]) / (self.logr[i + 1] - self.logr[i])
        wf = np.clip(water_fraction, 0.0, 1.0)
        j = np.clip(np.searchsorted(self.f, wf) - 1, 0, self.f.size - 2)
        c = (wf - self.f[j]) / (self.f[j + 1] - self.f[j])
        a, c = a[None, :, None], c[None, :, None]
        t = self.table
        q = ((1 - a) * (1 - c) * t[:, i, j] + a * (1 - c) * t[:, i + 1, j]
             + (1 - a) * c * t[:, i, j + 1] + a * c * t[:, i + 1, j + 1])
        return q * (np.pi * radius**2)[None, :, None]


class Grid:
    """Uniform doubly periodic columns. In planar EAMxx runs lon and lat hold x, y in m."""

    def __init__(self, x, y):
        ux, uy = np.unique(np.round(x, 3)), np.unique(np.round(y, 3))
        self.nx, self.ny = ux.size, uy.size
        if self.nx * self.ny != x.size or self.nx < 2 or self.ny < 2:
            raise ValueError("Expected a uniform rectangular planar grid of columns")
        self.dx, self.dy = ux[1] - ux[0], uy[1] - uy[0]
        for u, d in ((ux, self.dx), (uy, self.dy)):
            if not np.allclose(np.diff(u), d, rtol=1e-6):
                raise ValueError("Planar columns are not uniformly spaced")
        self.x0, self.y0 = ux[0] - self.dx / 2, uy[0] - self.dy / 2
        self.lx, self.ly = self.nx * self.dx, self.ny * self.dy
        self.area = self.dx * self.dy
        # Map (iy, ix) to a position in the gid-sorted column arrays
        ix = np.rint((x - ux[0]) / self.dx).astype(int)
        iy = np.rint((y - uy[0]) / self.dy).astype(int)
        self.col = np.empty((self.ny, self.nx), int)
        self.col[iy, ix] = np.arange(x.size)
        self.ix, self.iy = ix, iy

    def wrap(self, x, y):
        return (self.x0 + np.mod(x - self.x0, self.lx), self.y0 + np.mod(y - self.y0, self.ly))

    def column(self, x, y):
        ix = np.minimum(((x - self.x0) / self.dx).astype(int), self.nx - 1)
        iy = np.minimum(((y - self.y0) / self.dy).astype(int), self.ny - 1)
        return self.col[iy, ix]

    def bilinear(self, x, y):
        """Return the 4 surrounding columns and weights (both 4 x particles)."""
        fx, fy = (x - self.x0) / self.dx - 0.5, (y - self.y0) / self.dy - 0.5
        ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
        ax, ay = fx - ix, fy - iy
        i0, i1, j0, j1 = ix % self.nx, (ix + 1) % self.nx, iy % self.ny, (iy + 1) % self.ny
        return (np.stack([self.col[j0, i0], self.col[j0, i1], self.col[j1, i0], self.col[j1, i1]]),
                np.stack([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay]))


def find_level(p_int, col, p):
    """Index k with p_int[col,k] <= p < p_int[col,k+1]."""
    k = np.searchsorted(p_int.mean(axis=0), p, side="right") - 1
    nlev = p_int.shape[1] - 1
    k = np.clip(k, 0, nlev - 1)
    for _ in range(nlev):
        step = (p >= p_int[col, k + 1]).astype(int) - (p < p_int[col, k]).astype(int)
        new = np.clip(k + step, 0, nlev - 1)
        if np.array_equal(new, k):
            return k
        k = new
    return k


class ParticulaAerosol:
    def __init__(self, context, options):
        unknown = set(options) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown provider_options: {sorted(unknown)}")
        self.o = {k: convert(v, options.get(k, v)) for k, v in DEFAULTS.items()}
        self.comm = MPI.Comm.f2py(context["communicator"])
        self.rank = context["rank"]
        self.latent_heat = context["latent_heat"]
        self.gids = np.array(context["gids"])
        self.order = np.argsort(np.concatenate(self.comm.allgather(self.gids)), kind="stable")
        all_gids = np.concatenate(self.comm.allgather(self.gids))[self.order]
        self.mine = np.searchsorted(all_gids, self.gids)
        self.grid = Grid(self._gather(context["lon"]), self._gather(context["lat"]))
        if "cell_area_m2" in context and not np.isclose(context["cell_area_m2"], self.grid.area,
                                                        rtol=1e-6):
            raise ValueError(f"plane_cell_area_m2={context['cell_area_m2']} but the grid "
                             f"spacing gives {self.grid.area}")
        self.kelvin_t = get_kelvin_radius(SIGMA_W, RHO_W, M_W, 1.0)  # radius form, times T
        index = complex(self.o["dry_index_real"], self.o["dry_index_imag"])
        cache = self.o["optics_cache"] or None
        if self.rank == 0:
            self.optics = OpticsTable(index, cache=cache)
        self.optics = self.comm.bcast(self.optics if self.rank == 0 else None)
        self.particles = None
        self.nstep = 0

    def _gather(self, local):
        return np.concatenate(self.comm.allgather(np.array(local)))[self.order]

    # ---- state -----------------------------------------------------------------------

    def release(self, p_int, air):
        """Place particles stratified in x, y, p and dry size within every chosen cell."""
        o, g = self.o, self.grid
        rng = np.random.default_rng([o["seed"], 0])
        ncol, nlev = air.shape
        pm = 0.5 * (p_int[:, 1:] + p_int[:, :-1])
        chosen = pm >= o["release_p_top"]
        if o["release"] == "plume":
            fx, fy = (g.ix + 0.5) / g.nx, (g.iy + 0.5) / g.ny
            inside = ((fx >= o["plume_x0"]) & (fx < o["plume_x1"])
                      & (fy >= o["plume_y0"]) & (fy < o["plume_y1"]))
            chosen &= inside[:, None]
        elif o["release"] != "background":
            raise ValueError("release must be 'background' or 'plume'")
        col, lev = np.nonzero(chosen)
        m = o["particles_per_cell"]
        col, lev = np.repeat(col, m), np.repeat(lev, m)
        q = np.tile((np.arange(m) + 0.5) / m, col.size // m)
        # Lognormal quantiles, so every cell starts with the same size distribution
        from scipy.special import ndtri
        radius = o["seed_median_radius"] * np.exp(np.log(o["seed_gsd"]) * ndtri(q))
        u = rng.random((3, col.size))
        strat = (np.argsort(rng.random((col.size // m, m)), axis=1).ravel() + u[2]) / m
        return dict(
            x=g.x0 + (g.ix[col] + u[0]) * g.dx, y=g.y0 + (g.iy[col] + u[1]) * g.dy,
            p=p_int[col, lev] + strat * (p_int[col, lev + 1] - p_int[col, lev]),
            n=o["number_per_kg"] * air[col, lev] / m,
            seed=o["seed_density"] * 4 / 3 * np.pi * radius**3,
            b=np.zeros(col.size), w=np.zeros(col.size))

    def save(self, path):
        if self.rank == 0:
            tmp = path + ".tmp.npz"
            np.savez(tmp, nstep=self.nstep, **self.particles)
            os.replace(tmp, path)

    def restore(self, timestamp):
        with np.load(f"{self.o['checkpoint_prefix']}.{timestamp}.npz") as d:
            self.nstep = int(d["nstep"])
            self.particles = {k: d[k] for k in ("x", "y", "p", "n", "seed", "b", "w")}

    # ---- physics ---------------------------------------------------------------------

    def move(self, dt, h, conductance):
        """Advance positions. Return the (cell, weight) visits used to charge gas uptake."""
        P, g = self.particles, self.grid
        p_int, nlev = h["p_int"], h["p_mid"].shape[1]
        nsub = max(1, int(np.ceil(dt / self.o["substep_seconds"])))
        ds = dt / nsub
        rng = np.random.default_rng([self.o["seed"], 1, self.nstep])
        # Nodes at the top interface, mid points and the surface; omega vanishes at both ends
        nodes = np.concatenate([p_int[:, :1], h["p_mid"], p_int[:, -1:]], axis=1)
        u = np.concatenate([h["u"][:, :1], h["u"], h["u"][:, -1:]], axis=1)
        v = np.concatenate([h["v"][:, :1], h["v"], h["v"][:, -1:]], axis=1)
        om = np.pad(h["omega"], ((0, 0), (1, 1)))

        def wind(x, y, p):
            col = g.column(x, y)
            k = find_level(nodes, col, p)
            a = np.clip((p - nodes[col, k]) / (nodes[col, k + 1] - nodes[col, k]), 0, 1)
            cols, w = g.bilinear(x, y)
            return [np.sum(w * ((1 - a) * f[cols, k] + a * f[cols, k + 1]), axis=0)
                    for f in (u, v, om)]

        mixing = self.o["turbulent_mixing"]
        if mixing:
            # K in pressure coordinates, (dp/dz)^2 K_z, at the interfaces
            kp = h["kh"] * (h["dp"] / h["dz"]) ** 2
            ki = np.zeros_like(p_int)
            ki[:, 1:-1] = 0.5 * (kp[:, 1:] + kp[:, :-1])
            jump = level_jumps(p_int, ki, ds)
        visits = []
        x, y, p = P["x"], P["y"], P["p"]
        for _ in range(nsub):
            ux, uy, uz = wind(x, y, p)
            xm, ym = g.wrap(x + 0.5 * ds * ux, y + 0.5 * ds * uy)
            ux, uy, uz = wind(xm, ym, p + 0.5 * ds * uz)
            x, y = g.wrap(x + ds * ux, y + ds * uy)
            p = p + ds * uz
            col = g.column(x, y)
            top, sfc = p_int[col, 0], p_int[col, -1]
            p = reflect(p, top, sfc)
            if mixing:
                # Particles that change level land anywhere in it, the others stay put
                k = find_level(p_int, col, p)
                row = col * nlev + k
                new = np.searchsorted(jump, row + rng.random(p.size), side="right") - row * nlev
                new = np.clip(new, 0, nlev - 1)
                land = p_int[col, new] + rng.random(p.size) * (p_int[col, new + 1] - p_int[col, new])
                p = np.where(new == k, p, land)
            if conductance is not None:
                k = find_level(p_int, col, p)
                visits.append((col * nlev + k, conductance[k, np.arange(p.size)] * ds))
        P["x"], P["y"], P["p"] = x, y, p
        return visits

    def react(self, dt, h, visits, qa, qb):
        """A -> B at a fixed rate, then B onto particles. Returns new qa, qb (kg/kg)."""
        P, shape = self.particles, qa.shape
        made = -qa * np.expm1(-self.o["rate_a_to_b"] * dt)
        qa, qb = qa - made, qb + made
        ncell = qa.size
        g = np.zeros(ncell)
        for cell, k in visits:
            g += np.bincount(cell, P["n"] * k, ncell)
        volume = (h["air"] / h["rho"]).ravel()
        lost = (qb * h["air"]).ravel() * -np.expm1(-g / volume)
        share = np.divide(lost, g, out=np.zeros(ncell), where=g > 0)
        for cell, k in visits:
            P["b"] = P["b"] + share[cell] * k
        return qa, qb - (lost / h["air"].ravel()).reshape(shape)

    def uptake_conductance(self, h):
        """Fuchs-Sutugin rate [m3/s] per particle at each level, from Particula."""
        o, r = self.o, self.wet_radius()[0]
        t, p = h["t"].mean(axis=0), h["p_mid"].mean(axis=0)
        out = np.empty((t.size, r.size))
        for k in range(t.size):
            mfp = float(get_molecule_mean_free_path(o["b_molar_mass"], float(t[k]), float(p[k])))
            kn = get_knudsen_number(mfp, r)
            beta = get_vapor_transition_correction(kn, o["b_accommodation"])
            out[k] = get_first_order_mass_transport_k(r, beta, o["b_diffusivity"])
        return out

    def dry(self):
        """Return dry volume per particle [m3] and its volume-mean kappa."""
        o, P = self.o, self.particles
        vs, vb = P["seed"] / o["seed_density"], P["b"] / o["b_density"]
        return vs + vb, (vs * o["kappa_seed"] + vb * o["kappa_b"]) / (vs + vb)

    def wet_radius(self):
        vd = self.dry()[0]
        vw = self.particles["w"] / RHO_W
        return sphere_radius(vd + vw), vw / (vd + vw)

    def equilibrate_water(self, h, cell, ncell):
        """Relax particle water to equilibrium. Returns water condensed per cell [kg]."""
        P = self.particles
        vd, kappa = self.dry()
        t = h["t"].ravel()[cell]
        rh = np.clip(h["rh"].ravel()[cell], 0.0, self.o["rh_max"])
        _, ratio = subsaturated_growth(sphere_radius(vd), rh, kappa, self.kelvin_t / t)
        new = ratio * vd * RHO_W
        dm = P["n"] * (new - P["w"])
        # Limit condensation to a fraction of the vapor in the cell
        take = np.bincount(cell, np.maximum(dm, 0), ncell)
        have = 0.5 * (h["qv"] * h["air"]).ravel()
        scale = np.minimum(1.0, np.divide(have, take, out=np.ones(ncell), where=take > 0))
        dm = np.where(dm > 0, dm * scale[cell], dm)
        P["w"] = np.maximum(P["w"] + dm / P["n"], 0.0)
        return np.bincount(cell, dm, ncell)

    # ---- host interface --------------------------------------------------------------

    def host_state(self, fields):
        need = ["p_mid", "p_int", "pseudo_density", "pseudo_density_dry", "T_mid", "qv",
                "horiz_winds", "omega"]
        if self.o["turbulent_mixing"]:
            need += ["eddy_diff_heat", "shoc_mix_dz"]
        missing = [f for f in need if f not in fields]
        if missing:
            raise ValueError(f"external_aerosol does not provide {missing}; enable winds, "
                             "thermodynamics or water_heat_exchange, pressure_motion and "
                             "vertical_mixing")
        f = {k: self._gather(fields[k]) for k in need}
        h = dict(p_mid=f["p_mid"], p_int=f["p_int"], dp=f["pseudo_density"], t=f["T_mid"],
                 qv=f["qv"], u=f["horiz_winds"][:, 0], v=f["horiz_winds"][:, 1], omega=f["omega"])
        if self.o["turbulent_mixing"]:
            h.update(kh=f["eddy_diff_heat"], dz=f["shoc_mix_dz"])
        # qv is per kg of moist air
        h["air"] = h["dp"] * self.grid.area / GRAV
        h["dry_air"] = f["pseudo_density_dry"] * self.grid.area / GRAV
        h["rho"] = h["p_mid"] / (RDRY * h["t"] * (1 + (1 / EPS - 1) * h["qv"]))
        e = h["qv"] * h["p_mid"] / (EPS + (1 - EPS) * h["qv"])
        h["rh"] = e / saturation_pressure_liquid(h["t"])
        return h

    def step(self, timestamp, dt, fields):
        o, h = self.o, self.host_state(fields)
        shape = h["air"].shape
        ncell = h["air"].size
        chem = bool(o["gas_a"] and o["gas_b"])
        qa = qb = None
        if chem:
            qa, qb = self._gather(fields[o["gas_a"]]), self._gather(fields[o["gas_b"]])
        first = self.particles is None
        if first:
            self.particles = self.release(h["p_int"], h["air"])
            if chem:
                qa, qb = np.full(shape, o["initial_gas_a"]), np.zeros(shape)
        before = self.inventory(h, qa, qb)
        if not first:
            visits = self.move(dt, h, self.uptake_conductance(h) if chem else None)
            if chem:
                qa, qb = self.react(dt, h, visits, qa, qb)
        P = self.particles
        col = self.grid.column(P["x"], P["y"])
        cell = col * shape[1] + find_level(h["p_int"], col, P["p"])
        condensed = self.equilibrate_water(h, cell, ncell) if o["water"] else np.zeros(ncell)
        out = self.diagnose(h, cell, ncell)
        self.publish(fields, out, qa, qb, shape)
        self.nstep += 1
        self.report(timestamp, h, out, before, condensed, qa, qb)
        condensed = condensed.reshape(shape)[self.mine]
        return np.ascontiguousarray(condensed), np.ascontiguousarray(condensed * self.latent_heat)

    def diagnose(self, h, cell, ncell):
        P = self.particles
        vd, kappa = self.dry()
        crit = get_kappa_kohler_critical_dry_diameter(
            kappa, 1.0 + self.o["ccn_supersaturation"], 2 * self.kelvin_t / h["t"].ravel()[cell])
        active = 2 * sphere_radius(vd) >= crit
        dry_air = h["dry_air"].ravel()
        r, f = self.wet_radius()
        if not self.o["wet_optics"]:
            r, f = sphere_radius(vd), np.zeros_like(f)
        sigma = self.optics(r, f)
        nb = sigma.shape[0]
        sums = np.array([[np.bincount(cell, P["n"] * sigma[b, :, q], ncell) for q in range(4)]
                         for b in range(nb)]) / self.grid.area
        nsw = len(SW_BANDS)
        ext, sca, gsca = sums[:nsw, 0], sums[:nsw, 1], sums[:nsw, 2]
        safe = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 0)
        return dict(nccn=np.bincount(cell, P["n"] * active, ncell) / dry_air,
                    number=np.bincount(cell, P["n"], ncell) / h["air"].ravel(),
                    water=np.bincount(cell, P["n"] * P["w"], ncell) / h["air"].ravel(),
                    tau_sw=ext, ssa_sw=np.clip(safe(sca, ext), 0, 1),
                    g_sw=np.clip(safe(gsca, sca), 0, 1), tau_lw=sums[nsw:, 3], active=active)

    def publish(self, fields, out, qa, qb, shape):
        loc = lambda a: a.reshape(shape)[self.mine]
        bands = lambda a: np.swapaxes(a.reshape(a.shape[0], *shape), 0, 1)[self.mine]
        fields["nccn"][...] = loc(out["nccn"]) if self.o["publish_ccn"] else 0.0
        for name, key in (("aero_tau_sw", "tau_sw"), ("aero_ssa_sw", "ssa_sw"),
                          ("aero_g_sw", "g_sw"), ("aero_tau_lw", "tau_lw")):
            fields[name][...] = bands(out[key]) if self.o["publish_optics"] else 0.0
        for name, key in (("particula_number", "number"), ("particula_water", "water")):
            if name in fields:
                fields[name][...] = loc(out[key])
        if qa is not None:
            fields[self.o["gas_a"]][...] = qa[self.mine]
            fields[self.o["gas_b"]][...] = qb[self.mine]

    # ---- diagnostics -----------------------------------------------------------------

    def inventory(self, h, qa, qb):
        P = self.particles
        gas = 0.0 if qa is None else float(np.sum((qa + qb) * h["air"]))
        return dict(gas=gas, b=float(P["n"] @ P["b"]), w=float(P["n"] @ P["w"]))

    def report(self, timestamp, h, out, before, condensed, qa, qb):
        P, o = self.particles, self.o
        if o["snapshot_every"] and self.nstep % o["snapshot_every"] == 1 % o["snapshot_every"]:
            self.save(f"{o['snapshot_prefix']}.{timestamp}.npz")
        if o["checkpoint_every"] and self.nstep % o["checkpoint_every"] == 0:
            self.save(f"{o['checkpoint_prefix']}.{timestamp}.npz")
        if self.rank != 0 or not o["budget_file"]:
            return
        after = self.inventory(h, qa, qb)
        n = P["n"].sum()
        row = dict(
            timestamp=timestamp, step=self.nstep, particles=P["n"].size, number=n,
            ccn_fraction=float(P["n"] @ out["active"]) / n,
            mean_dry_radius=float(P["n"] @ sphere_radius(self.dry()[0])) / n,
            mean_wet_radius=float(P["n"] @ self.wet_radius()[0]) / n,
            particle_water_kg=after["w"], condensed_b_kg=after["b"],
            gas_a_kg=0.0 if qa is None else float(np.sum(qa * h["air"])),
            gas_b_kg=0.0 if qb is None else float(np.sum(qb * h["air"])),
            water_residual_kg=after["w"] - before["w"] - float(condensed.sum()),
            gas_residual_kg=after["gas"] + after["b"] - before["gas"] - before["b"],
            aod_visible=float(out["tau_sw"][10].sum()) / (self.grid.nx * self.grid.ny))
        new = self.nstep == 1 or not os.path.exists(o["budget_file"])
        with open(o["budget_file"], "w" if new else "a", newline="") as f:
            w = csv.DictWriter(f, row)
            if new:
                w.writeheader()
            w.writerow({k: float(v) if isinstance(v, np.floating) else v for k, v in row.items()})


def level_jumps(p_int, ki, dt):
    """Cumulative probabilities of ending in each level, for a particle starting in each
    (column, level), plus the row number, flattened so that one searchsorted serves all.

    The probabilities are the rows of (I - dt L)^-1, with L the finite volume diffusion
    operator on the host levels. They preserve a tracer that is uniform per unit air mass
    for any dt. A random walk with a drift term does not where K changes by orders of
    magnitude between two levels, as at cloud top: particles pile up on the low K side.
    """
    dp = np.diff(p_int, axis=1)
    ncol, nlev = dp.shape
    flux = dt * ki[:, 1:-1] / (0.5 * (dp[:, 1:] + dp[:, :-1]))
    a = np.zeros((ncol, nlev, nlev))
    k = np.arange(nlev)
    a[:, k, k] = 1.0
    a[:, k[:-1], k[:-1]] += flux / dp[:, :-1]
    a[:, k[1:], k[1:]] += flux / dp[:, 1:]
    a[:, k[:-1], k[1:]] = -flux / dp[:, :-1]
    a[:, k[1:], k[:-1]] = -flux / dp[:, 1:]
    cdf = np.cumsum(np.maximum(np.linalg.inv(a), 0.0), axis=2)
    cdf /= cdf[:, :, -1:]
    return (cdf + np.arange(ncol * nlev).reshape(ncol, nlev, 1)).ravel()


def reflect(p, top, sfc):
    p = np.where(p > sfc, 2 * sfc - p, p)
    p = np.where(p < top, 2 * top - p, p)
    return np.clip(p, top, np.nextafter(sfc, top))


def create_provider(context, options):
    return ParticulaAerosol(context, dict(options))
