"""Sectional aerosol provider for the EAMxx ``external_aerosol`` process.

The dry size distribution is carried by EAMxx as one number tracer (#/kg) per
size bin, so the host does transport, SHOC mixing and restart. Particula
supplies the Brownian coagulation kernel, the kappa-Koehler activation
diameter, the humidified radius and the Mie optics.

One call to ``step`` does, for every cell, in this order:
  1. coagulation (Particula kernel on dry sizes; fixed-pivot gain that
     conserves number and mass, except that the last bin conserves mass only)
  2. in-cloud (nucleation) scavenging: the cloudy part of the cell loses its
     activated aerosol at the rate at which P3 is about to turn that cloud
     water into rain (KK2000, same cloud and rain fractions, same dry basis)
  3. CCN at a fixed supersaturation, or, with activation=updraft, the number
     activated in SHOC's updrafts in cloudy cells     -> nccn   [#/kg]
  4. wet optical properties in the RRTMGP bands       -> aero_{tau,ssa,g}_sw,
                                                         aero_tau_lw
Keep in step with the case: ``rain_fraction_one`` must equal
``p3::set_cld_frac_r_to_one``, and the KK2000 constants must equal P3's.

Not included: resuspension by evaporating rain, below-cloud scavenging, dry
deposition, surface sources, condensational growth, collection of unactivated
particles by droplets. With the default activation=fixed, ``nccn`` is linear in
the number and the supersaturation cannot respond to scavenging.
The optics count all particles, including those inside cloud droplets. The
aerosol is a single internally-mixed, fully soluble material (default:
ammonium sulfate).

The number of bins is the number of ``number_tracers`` in the case (EAMxx must
be built with SCREAM_NUM_TRACERS >= 10 + bins); run this file as a script to
print the matching ``atmchange`` commands. With 12 bins and the RF02 aerosol,
CCN is within 2% of the exact value at 0.1-0.3% supersaturation, but 19% high
at 1%, where activation cuts the narrow Aitken mode: use 24 bins there.
"""

import argparse
import re
import sys

import netCDF4
import numpy as np
from particula.dynamics.coagulation.brownian_kernel import (
    get_brownian_kernel_via_system_state)
from particula.optics import get_cross_sections, get_mie_efficiencies
from particula.optics.humidity import hydrate_index, subsaturated_growth
from particula.particles.properties.kappa_kohler import (
    get_kappa_kohler_critical_dry_diameter)
from scipy.special import erf, ndtri

GRAV = 9.80616
RD = 287.042
RV = 461.505

# RRTMGP band limits [1/cm], in the order of the EAMxx coefficient files
# (rrtmgp-data-{sw-g112,lw-g128}-210809.nc).
SW_BANDS = np.array([
    [820, 2680], [2680, 3250], [3250, 4000], [4000, 4650], [4650, 5150],
    [5150, 6150], [6150, 7700], [7700, 8050], [8050, 12850], [12850, 16000],
    [16000, 22650], [22650, 29000], [29000, 38000], [38000, 50000]], float)
LW_BANDS = np.array([
    [10, 250], [250, 500], [500, 630], [630, 700], [700, 820], [820, 980],
    [980, 1080], [1080, 1180], [1180, 1390], [1390, 1480], [1480, 1800],
    [1800, 2080], [2080, 2250], [2250, 2390], [2390, 2680], [2680, 3250]],
    float)

DEFAULTS = dict(
    r_min=5.0e-9,            # smallest dry bin edge [m]
    r_max=1.0e-6,            # largest dry bin edge [m]
    kappa=0.61,              # hygroscopicity (ammonium sulfate)
    dry_density=1770.0,      # [kg/m3]
    supersaturation=0.003,   # S-1 used for CCN and for in-cloud activation
    activation="fixed",      # "updraft": solve for S in cloudy cells, see below
    updraft_min=0.1,         # floor of the standard deviation of w [m/s]
    coagulation=True,
    scavenging=True,
    scavenging_efficiency=1.0,  # times the number removed with the rain; the
                             # rain itself is unchanged. 1: number in
                             # proportion to cloud mass, as P3 does
    radiation=True,          # False: aerosol optical depths are zero
    rh_max=0.99,             # cap on RH used for hygroscopic growth
    physprops="/global/cfs/cdirs/e3sm/inputdata/atm/cam/physprops/"
              "sulfate_rrtmg_c080918.nc",
    # KK2000 as in P3 (keep in sync with the p3 namelist)
    auto_pref=1350.0, auto_qc_exp=2.47, auto_nc_exp=1.79,
    accr_pref=67.0, accr_qc_exp=1.15, accr_qr_exp=1.15,
    rain_fraction_one=True,  # same value as p3::set_cld_frac_r_to_one
    tracer_prefix="aer_n",
)

# DYCOMS-II RF02 (Ackerman et al. 2009): number [1/cm3], radius [m], sigma_g
RF02_MODES = ((125.0, 0.011e-6, 1.2), (65.0, 0.06e-6, 1.7))


def _coerce(default, value):
    """CIME open nodes hold strings; convert to the type of the default."""
    if isinstance(default, bool):
        if isinstance(value, str):
            low = value.strip().lower()
            if low not in ("true", "false", "0", "1"):
                raise ValueError(f"not a logical: {value!r}")
            return low in ("true", "1")
        return bool(value)
    return type(default)(value)


def parse_options(options):
    opts = dict(DEFAULTS)
    for key, value in dict(options).items():
        if key not in opts:
            raise KeyError(f"unknown provider option '{key}'. "
                           f"Valid: {sorted(opts)}")
        opts[key] = _coerce(opts[key], value)
    return opts


def ordered_sum(terms):
    """Sum over the first axis in a fixed order. numpy and BLAS reductions
    depend on the array shape, hence on the number of columns per rank."""
    out = np.zeros_like(terms[0])
    for term in terms:
        out += term
    return out


class Bins:
    """Log-spaced dry-radius bins, one-moment (number), pivot at log center."""

    def __init__(self, n, r_min, r_max, density):
        self.n = n
        self.edges = np.geomspace(r_min, r_max, n + 1)
        self.radius = np.sqrt(self.edges[1:] * self.edges[:-1])
        self.mass = density * 4.0 / 3.0 * np.pi * self.radius**3

    def lognormal(self, modes):
        """Number per bin for modes (number, median radius, sigma_g)."""
        out = np.zeros(self.n)
        for num, rg, sg in modes:
            cdf = 0.5 * (1 + erf(np.log(self.edges / rg)
                                 / (np.sqrt(2) * np.log(sg))))
            out += num * np.diff(cdf)
        return out

    def fraction_above(self, r_crit):
        """Fraction of each bin above r_crit, (bin,)+r_crit.shape. The number
        is taken as uniform in ln(r) within a bin, so it is continuous."""
        lo = np.log(self.edges[:-1]).reshape((-1,) + (1,) * np.ndim(r_crit))
        hi = np.log(self.edges[1:]).reshape(lo.shape)
        return np.clip((hi - np.log(r_crit)) / (hi - lo), 0.0, 1.0)


class Coagulation:
    """Particula Brownian kernel on a (T, ln p) table + fixed-pivot gain."""

    def __init__(self, bins, nt=13, np_=13):
        self.bins = bins
        self.t = np.linspace(180.0, 330.0, nt)
        self.lnp = np.linspace(np.log(1.0e4), np.log(1.1e5), np_)
        self.table = np.array([[
            get_brownian_kernel_via_system_state(
                bins.radius, bins.mass, t, float(np.exp(lp)))
            for lp in self.lnp] for t in self.t])
        m, n = bins.mass, bins.n
        # gain weight w[i,j,k]: particles put in bin i per (j,k) collision.
        w = np.zeros((n, n, n))
        for j in range(n):
            for k in range(n):
                v = m[j] + m[k]
                if v >= m[-1]:
                    w[-1, j, k] = v / m[-1]      # conserve mass at the top
                    continue
                i = np.searchsorted(m, v, side="right") - 1
                w[i, j, k] = (m[i + 1] - v) / (m[i + 1] - m[i])
                w[i + 1, j, k] = 1.0 - w[i, j, k]
        self.gains = [(i, j, k, 0.5 * w[i, j, k])
                      for i, j, k in zip(*np.nonzero(w))]

    def kernel(self, temp, pres):
        """Kernel [m3/s], shape (n, n, ncell)."""
        x = np.clip((temp - self.t[0]) / (self.t[1] - self.t[0]),
                    0, len(self.t) - 1.000001)
        y = np.clip((np.log(pres) - self.lnp[0]) / (self.lnp[1] - self.lnp[0]),
                    0, len(self.lnp) - 1.000001)
        i, j = x.astype(int), y.astype(int)
        fx, fy = (x - i)[:, None, None], (y - j)[:, None, None]
        tab = self.table
        k = ((1 - fx) * ((1 - fy) * tab[i, j] + fy * tab[i, j + 1])
             + fx * ((1 - fy) * tab[i + 1, j] + fy * tab[i + 1, j + 1]))
        return np.moveaxis(k, 0, -1)

    def rates(self, num, temp, pres, rho):
        """Gain and loss of number [#/kg/s] for num (bin, cell) [#/kg]."""
        pairs = self.kernel(temp, pres) * num[:, None] * num[None, :] * rho
        loss = ordered_sum(np.swapaxes(pairs, 0, 1))
        gain = np.zeros_like(loss)
        for i, j, k, weight in self.gains:
            gain[i] += weight * pairs[j, k]
        return gain, loss

    def tendency(self, num, temp, pres, rho):
        gain, loss = self.rates(num, temp, pres, rho)
        return gain - loss

    def step(self, num, temp, pres, rho, dt):
        """Explicit step. Where a bin would go negative, all rates of that
        cell are scaled down together, so that mass is still conserved."""
        gain, loss = self.rates(num, temp, pres, rho)
        scale = np.ones_like(temp)
        for n_bin, loss_bin in zip(num, loss):
            big = dt * loss_bin > n_bin
            scale[big] = np.minimum(scale[big], n_bin[big] / (dt * loss_bin[big]))
        return np.maximum(num + dt * scale * (gain - loss), 0.0)


class Optics:
    """Per-particle wet cross sections on a (bin, RH, band) table."""

    def __init__(self, bins, opts, n_sub=3):
        with netCDF4.Dataset(opts["physprops"]) as ds:
            def index(kind, band):
                z = np.squeeze(np.array(ds[f"refindex_real_{kind}_{band}"][:]))
                y = np.squeeze(np.array(ds[f"refindex_im_{kind}_{band}"][:]))
                return z + 1j * np.abs(y)
            # physprops files use the RRTMG SW order (820-2600 1/cm LAST);
            # RRTMGP and the SPA fields have it FIRST.
            sw = {k: np.roll(index(k, "sw"), 1) for k in ("aer", "water")}
            lw = {k: index(k, "lw") for k in ("aer", "water")}
        self.rh = np.concatenate([[0.0], np.linspace(0.3, 0.8, 11),
                                  np.linspace(0.82, 0.96, 8),
                                  [0.97, 0.98, 0.985, 0.99]])
        # sub-radii inside each bin average out Mie ripples
        le = np.log(bins.edges)
        frac = (np.arange(n_sub) + 0.5) / n_sub
        rdry = np.exp(le[:-1, None] + np.diff(le)[:, None] * frac)
        kelvin = 2 * 0.072 / (RV * 998.0 * 285.0)   # [m], T fixed at 285 K
        wet, ratio = subsaturated_growth(
            rdry[:, :, None], self.rh, opts["kappa"], kelvin)

        def band_tables(bands, idx):
            ext, sca, asy = [], [], []
            for b, (lo, hi) in enumerate(bands):
                wn = lo + (hi - lo) * frac                     # [1/cm]
                m = hydrate_index(idx["aer"][b], idx["water"][b], ratio)
                eff = get_mie_efficiencies(wet[..., None], 1.0e-2 / wn,
                                           m[..., None])
                cs = get_cross_sections(eff, wet[..., None])
                ext.append(cs.extinction.mean(axis=(1, 3)))
                sca.append(cs.scattering.mean(axis=(1, 3)))
                asy.append((cs.scattering * eff.asymmetry).mean(axis=(1, 3)))
            return [np.stack(x, -1) for x in (ext, sca, asy)]

        self.sw = band_tables(SW_BANDS, sw)          # ext, sca, sca*g
        ext, sca, _ = band_tables(LW_BANDS, lw)
        self.lw_abs = ext - sca

    def layer(self, column_number, rh):
        """Layer optics from number per m2 (bin, cell) and RH (cell,)."""
        rh = np.clip(rh, 0.0, self.rh[-1])
        i = np.clip(np.searchsorted(self.rh, rh, side="right") - 1,
                    0, len(self.rh) - 2)
        f = ((rh - self.rh[i]) / (self.rh[i + 1] - self.rh[i]))[None, :, None]

        def total(table):
            sigma = (1 - f) * table[:, i] + f * table[:, i + 1]
            return ordered_sum(column_number[:, :, None] * sigma)

        tau, sca, scag = (total(t) for t in self.sw)
        ssa = np.where(tau > 0, sca / np.maximum(tau, 1e-300), 0.0)
        g = np.where(sca > 0, scag / np.maximum(sca, 1e-300), 0.0)
        return tau, np.clip(ssa, 0, 1), np.clip(g, 0, 1), total(self.lw_abs)


def critical_radius(kappa, supersaturation, temp):
    """Smallest dry radius [m] that activates (Particula kappa-Koehler)."""
    kelvin_diameter = 4 * 0.072 / (RV * 998.0 * temp)
    return 0.5 * get_kappa_kohler_critical_dry_diameter(
        kappa, 1.0 + supersaturation, kelvin_diameter)


class UpdraftActivation:
    """Peak supersaturation of an adiabatic updraft, for number per bin.

    At the peak, cooling makes vapor available as fast as the activated
    droplets take it up: alpha w = gamma dql/dt. Droplet sizes at the peak come
    from r dr/dt = G S with Twomey's (1959) bound on the integral of S, as in
    Nenes and Seinfeld (2003, JGR), starting from the equilibrium size at 100%
    relative humidity. The peak is found by bisection. The active fraction is a mean
    over `n_w` equally likely updrafts of the positive half of a normal
    distribution of w. A fixed supersaturation cannot respond to the aerosol;
    here fewer particles give a higher peak, which activates smaller ones.

    Against a parcel model that grows every droplet (18 cases, w of 0.06 to 1 m/s,
    accumulation mode of 6 to 98 per cm3, 24 bins), the peak is within 18% and the
    activated number within 15% as long as the peak is below 0.8%. Above that, when
    few large particles are left and w is high, the number is 5 to 84% too high.
    """
    S_MIN, S_MAX = 1.0e-5, 0.05

    def __init__(self, bins, kappa, n_w=4, accommodation=1.0):
        self.bins, self.kappa, self.acc = bins, kappa, accommodation
        self.w = ndtri(0.5 + 0.5 * (np.arange(n_w) + 0.5) / n_w)

    def coefficients(self, temp, pres):
        """alpha [1/m], gamma [1], growth coefficient G [m2/s], Kelvin a [m]"""
        lv, cp, rho_w = 2.501e6 - 2370.0 * (temp - 273.15), 1004.64, 998.0
        tc = temp - 273.15
        es = 611.21 * np.exp((18.678 - tc / 234.5) * (tc / (257.14 + tc)))
        alpha = GRAV * lv / (cp * RV * temp**2) - GRAV / (RD * temp)
        gamma = pres * RV / (RD * es) + lv**2 / (cp * RV * temp**2)
        diff = 2.11e-5 * (temp / 273.15)**1.94 * (101325.0 / pres)
        # Non-continuum correction averaged over droplets of 0.2 to 5 um
        b = 2 * diff / self.acc * np.sqrt(2 * np.pi / (RV * temp))
        diff = diff * (1 - b / 4.8e-6 * np.log((5e-6 + b) / (0.2e-6 + b)))
        cond = 1e-3 * (4.39 + 0.071 * temp)
        growth = 1 / (rho_w * RV * temp / (es * diff)
                      + rho_w * lv / (cond * temp) * (lv / (RV * temp) - 1))
        return alpha, gamma, growth, 2 * 0.072 / (RV * rho_w * temp)

    def peak(self, num, w, temp, pres):
        """Peak supersaturation for number num (bin, cell) [#/kg] and w (cell)."""
        alpha, gamma, growth, a = self.coefficients(temp, pres)
        r3 = self.bins.radius[:, None]**3
        s_bin2 = 4 * a**3 / (27 * self.kappa * r3)   # critical S of each bin
        start2 = self.kappa * r3 / a                 # r^2 at 100% RH
        need = alpha * w / (gamma * 4 * np.pi * 998.0 * growth)
        lo = np.full(temp.shape, np.log(self.S_MIN))
        hi = np.full(temp.shape, np.log(self.S_MAX))
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            s = np.exp(mid)
            r_crit = np.cbrt(4 * a**3 / (27 * self.kappa * s**2))
            r_drop = np.sqrt(start2 + growth / (alpha * w)
                             * np.maximum(s**2 - s_bin2, 0.0))
            uptake = s * ordered_sum(
                num * self.bins.fraction_above(r_crit) * r_drop)
            lo, hi = (np.where(uptake < need, mid, lo),
                      np.where(uptake < need, hi, mid))
        return np.exp(0.5 * (lo + hi))

    def active(self, num, sigma_w, temp, pres):
        """Active fraction (bin, cell) and mean peak supersaturation (cell)."""
        frac, peak = np.zeros_like(num), np.zeros_like(temp)
        for x in self.w:
            s = self.peak(num, x * sigma_w, temp, pres)
            frac += self.bins.fraction_above(
                critical_radius(self.kappa, s, temp)) / self.w.size
            peak += s / self.w.size
        return frac, peak


def relative_humidity(temp, pres, qv):
    """RH over liquid water at all temperatures (Buck 1996, liquid branch).
    Particula's Buck function switches to ice below 273.15 K."""
    vapor = qv * pres / (RD / RV + (1 - RD / RV) * qv)
    tc = np.maximum(temp, 180.0) - 273.15
    return vapor / (611.21 * np.exp((18.678 - tc / 234.5)
                                    * (tc / (257.14 + tc))))


class Provider:
    def __init__(self, context, options):
        self.opts = parse_options(options)
        self.rank = context.get("rank", 0)
        self.bins = None

    def _setup(self, names):
        o = self.opts
        self.names = names
        self.bins = Bins(len(names), o["r_min"], o["r_max"], o["dry_density"])
        self.coag = Coagulation(self.bins) if o["coagulation"] else None
        self.optics = Optics(self.bins, o) if o["radiation"] else None
        if o["activation"] not in ("fixed", "updraft"):
            raise ValueError("activation must be 'fixed' or 'updraft'")
        self.updraft = (UpdraftActivation(self.bins, o["kappa"])
                        if o["activation"] == "updraft" else None)
        if self.rank == 0:
            print(f"[particula_sectional] {len(names)} bins, dry radius "
                  f"{o['r_min']:.2e}-{o['r_max']:.2e} m, options {o}",
                  flush=True)

    def rain_rate(self, fields, nccn, rho, cf):
        """Rate [1/s] at which P3 will turn the cloud water of the cloudy part
        of each cell into rain (KK2000), with P3's own conventions: dry mixing
        ratios, nc = max(nc, nccn * cf), and the rain fraction of the case."""
        o = self.opts
        sp = fields["transported_species"]
        dry = (np.asarray(fields["pseudo_density"])
               / np.asarray(fields["pseudo_density_dry"])).ravel()
        qc, nc, qr = (np.maximum(np.asarray(sp[k][0]), 0).ravel() * dry
                      for k in ("qc", "nc", "qr"))
        c = np.maximum(cf, 1.0e-4)
        cloudy = qc / c >= 1.0e-8
        qci = np.where(cloudy, qc / c, 1.0)
        qri = qr if o["rain_fraction_one"] else qr / c
        ncm3 = np.maximum(np.maximum(nc / c, nccn) * rho / dry * 1e-6, 1e-3)
        auto = o["auto_pref"] * qci**o["auto_qc_exp"] * ncm3**-o["auto_nc_exp"]
        accr = np.where(qri >= 1.0e-14, o["accr_pref"] * qci**o["accr_qc_exp"]
                        * qri**o["accr_qr_exp"], 0.0)
        return np.where(cloudy, (auto + accr) / qci, 0.0)

    def cloud_updraft(self, fields, shape):
        """Standard deviation of w [m/s] per cell: SHOC's w variance (2/3 tke)
        averaged over the cloudy layers of the column, as droplets form at
        cloud base and are carried through the layer."""
        tke = np.asarray(fields["transported_species"]["tke"][0]).reshape(shape)
        wgt = (np.clip(np.asarray(fields["cldfrac_liq"]), 0, 1)
               * np.asarray(fields["pseudo_density"]))
        # cumsum, not sum: the result must not depend on the array shape
        mean = (np.cumsum(wgt * np.maximum(tke, 0), axis=1)[:, -1:]
                / np.maximum(np.cumsum(wgt, axis=1)[:, -1:], 1e-30))
        sigma = np.maximum(np.sqrt(2.0 / 3.0 * mean), self.opts["updraft_min"])
        return np.broadcast_to(sigma, shape).ravel()

    def step(self, timestamp, dt, fields):
        o = self.opts
        if self.bins is None:
            # digits only: diagnostics such as aer_num share the prefix
            pattern = re.compile(re.escape(o["tracer_prefix"]) + r"\d+")
            self._setup(sorted(
                (k for k in fields if pattern.fullmatch(k)),
                key=lambda k: int(k[len(o["tracer_prefix"]):])))
        # The host enables floating point traps; numpy masks need them quiet.
        with np.errstate(all="ignore"):
            self._step(dt, fields)

    def _step(self, dt, fields):
        o, bins = self.opts, self.bins
        shape = fields["T_mid"].shape
        temp, pres, dp, qv = (np.asarray(fields[k]).ravel() for k in
                              ("T_mid", "p_mid", "pseudo_density", "qv"))
        rho = pres / (RD * temp * (1 + (RV / RD - 1) * qv))
        num = np.stack([np.asarray(fields[k]).ravel() for k in self.names])
        num = np.maximum(num, 0.0)

        before = ordered_sum(num)
        if self.coag is not None:
            num = self.coag.step(num, temp, pres, rho, dt)
        after_coag = ordered_sum(num)

        active = bins.fraction_above(
            critical_radius(o["kappa"], o["supersaturation"], temp))
        smax = np.full(temp.shape, o["supersaturation"])
        if self.updraft is not None:
            c = np.asarray(fields["cldfrac_liq"]).ravel() > 1.0e-4
            if c.any():
                sigma = self.cloud_updraft(fields, shape)
                active[:, c], smax[c] = self.updraft.active(
                    num[:, c], sigma[c], temp[c], pres[c])
        nccn = ordered_sum(active * num)
        if o["scavenging"]:
            cf = np.clip(np.asarray(fields["cldfrac_liq"]).ravel(), 0, 1)
            rate = self.rain_rate(fields, nccn, rho, cf)
            # P3 takes one explicit step and cannot remove more than the cloud
            # holds; only the aerosol of the cloudy part of the cell is lost.
            lost = np.minimum(rate * dt * o["scavenging_efficiency"], 1.0)
            num = num * (1 - active * cf * lost)
            nccn = ordered_sum(active * num)
        after_scav = ordered_sum(num)

        for name, values in zip(self.names, num):
            fields[name][...] = values.reshape(shape)
        fields["nccn"][...] = nccn.reshape(shape)

        sw = ("aero_tau_sw", "aero_ssa_sw", "aero_g_sw")
        if self.optics is None:
            for key in sw + ("aero_tau_lw",):
                fields[key][...] = 0.0
        else:
            rh = np.minimum(relative_humidity(temp, pres, qv), o["rh_max"])
            result = self.optics.layer(num * dp / GRAV, rh)
            for key, val in zip(sw + ("aero_tau_lw",), result):
                fields[key][...] = np.moveaxis(
                    val.reshape(shape + (-1,)), -1, 1)

        # optional diagnostics: number change of this step, by process [#/kg]
        for key, val in (("aer_num", after_scav),
                         ("aer_smax", smax),
                         ("aer_dn_coag", after_coag - before),
                         ("aer_dn_scav", after_scav - after_coag),
                         ("aer_mass", ordered_sum(bins.mass[:, None] * num))):
            if key in fields:
                fields[key][...] = val.reshape(shape)


def create_provider(context, options):
    return Provider(context, options)


def main(argv=None):
    """Print the atmchange commands for an n-bin, RF02-like initial aerosol."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--bins", type=int, default=12)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply the number of both modes")
    ap.add_argument("--rho", type=float, default=1.2,
                    help="air density used to convert 1/cm3 to 1/kg")
    args = ap.parse_args(argv)
    bins = Bins(args.bins, DEFAULTS["r_min"], DEFAULTS["r_max"],
                DEFAULTS["dry_density"])
    number = args.scale * bins.lognormal(RF02_MODES) * 1e6 / args.rho
    names = [f"{DEFAULTS['tracer_prefix']}{i + 1:02d}"
             for i in range(args.bins)]
    print("./atmchange external_aerosol::number_tracers=" + ",".join(names))
    for name, val in zip(names, number):
        print(f"./atmchange --add initial_conditions::constant_fields::"
              f"overrides::{name}={val:.8e}")


if __name__ == "__main__":
    sys.exit(main())
