"""Offline checks of particula_sectional.py (needs particula, netCDF4, pytest).

Run with:  python -m pytest test_particula_sectional.py
"""

import os

import numpy as np
import pytest

import particula_sectional as ps

DENS = ps.DEFAULTS["dry_density"]
HAVE_OPTICS = os.path.exists(ps.DEFAULTS["physprops"])


def make_bins(n=12):
    return ps.Bins(n, ps.DEFAULTS["r_min"], ps.DEFAULTS["r_max"], DENS)


def fake_fields(ncol=3, nlev=8, nbin=12, qc=0.0, scale=1.0):
    bins = make_bins(nbin)
    f = {"T_mid": np.full((ncol, nlev), 285.0),
         "p_mid": np.tile(np.linspace(6e4, 1e5, nlev), (ncol, 1)),
         "pseudo_density": np.full((ncol, nlev), 1000.0),
         "pseudo_density_dry": np.full((ncol, nlev), 1000.0 * (1 - 5e-3)),
         "qv": np.full((ncol, nlev), 5e-3),
         "cldfrac_liq": np.full((ncol, nlev), 1.0 if qc else 0.0),
         "nccn": np.full((ncol, nlev), np.nan),
         "aer_num": np.full((ncol, nlev), np.nan),
         "aer_mass": np.full((ncol, nlev), np.nan),
         "aer_dn_coag": np.full((ncol, nlev), np.nan),
         "aer_dn_scav": np.full((ncol, nlev), np.nan)}
    for k in ("aero_tau_sw", "aero_ssa_sw", "aero_g_sw"):
        f[k] = np.full((ncol, 14, nlev), np.nan)
    f["aero_tau_lw"] = np.full((ncol, 16, nlev), np.nan)
    num = scale * bins.lognormal(ps.RF02_MODES) * 1e6 / 1.2
    for i, v in enumerate(num):
        f[f"aer_n{i + 1:02d}"] = np.full((ncol, nlev), v)
    z = np.full((ncol, nlev), qc)
    f["transported_species"] = {
        "qc": (z, "", "", ""), "nc": (np.full_like(z, 5e7), "", "", ""),
        "qr": (z * 0.05, "", "", "")}
    return f


def total(f, weight=None):
    keys = sorted(k for k in f if k.startswith("aer_n") and k[5:].isdigit())
    w = np.ones(len(keys)) if weight is None else weight
    return sum(f[k] * wi for k, wi in zip(keys, w))


def test_lognormal_number_is_captured():
    b = make_bins()
    assert b.lognormal(ps.RF02_MODES).sum() == pytest.approx(190.0, rel=2e-3)


# At 1% the critical radius falls inside the narrow (sigma_g=1.2) Aitken mode
# and 12 bins are 19% high; 24 bins resolve it.
@pytest.mark.parametrize("s,n", [(0.001, 12), (0.003, 12), (0.01, 24)])
def test_ccn_matches_analytic_lognormal(s, n):
    """Binned CCN against the exact integral of the two lognormal modes."""
    from scipy.special import erfc
    b = make_bins(n)
    rc = ps.critical_radius(0.61, s, np.array([285.0]))
    exact = sum(0.5 * num * erfc(np.log(rc / rg) / (np.sqrt(2) * np.log(sg)))
                for num, rg, sg in ps.RF02_MODES)
    got = (b.fraction_above(rc) * b.lognormal(ps.RF02_MODES)[:, None]).sum(0)
    assert got == pytest.approx(exact, rel=0.05)


def test_coagulation_conserves_mass_and_loses_number():
    b = make_bins()
    c = ps.Coagulation(b)
    num = b.lognormal(ps.RF02_MODES)[:, None] * 1e6 / 1.2
    d = c.tendency(num, np.array([285.0]), np.array([9e4]), np.array([1.1]))
    assert abs(b.mass @ d)[0] < 1e-12 * (b.mass @ np.abs(d))[0]
    # number loss = half the total collision rate (to the tiny overflow of the
    # last bin, where mass is conserved at the expense of number)
    k = c.kernel(np.array([285.0]), np.array([9e4]))[..., 0]
    n = num[:, 0]
    assert d.sum() == pytest.approx(-0.5 * 1.1 * n @ k @ n, rel=1e-8)


def test_kernel_table_matches_particula():
    from particula.dynamics.coagulation.brownian_kernel import (
        get_brownian_kernel_via_system_state as direct)
    b = make_bins()
    c = ps.Coagulation(b)
    for t, p in ((218.3, 2.1e4), (271.7, 6.6e4), (289.1, 9.7e4)):
        k = c.kernel(np.array([t]), np.array([p]))[..., 0]
        assert np.allclose(k, direct(b.radius, b.mass, t, p), rtol=0.01)


def test_options_from_strings_and_unknown_key():
    o = ps.parse_options({"coagulation": "false", "supersaturation": "0.001"})
    assert o["coagulation"] is False and o["supersaturation"] == 0.001
    with pytest.raises(KeyError):
        ps.parse_options({"superstauration": 0.1})


def test_clear_air_passive_step_leaves_tracers_untouched():
    f = fake_fields()
    before = {k: v.copy() for k, v in f.items() if k.startswith("aer_n")}
    ps.create_provider({}, {"coagulation": "false", "radiation": "false"}
                       ).step("t", 100.0, f)
    for k in before:
        if k[5:].isdigit():
            assert np.array_equal(before[k], f[k])
    assert (f["aero_tau_sw"] == 0).all() and np.isfinite(f["nccn"]).all()


def test_scavenging_budget_and_size_selectivity():
    f = fake_fields(qc=5e-4)
    n0 = total(f).copy()
    small, large = f["aer_n01"].copy(), f["aer_n11"].copy()
    ps.create_provider({}, {"radiation": "false"}).step("t", 100.0, f)
    assert np.allclose(n0 + f["aer_dn_coag"] + f["aer_dn_scav"], total(f),
                       rtol=1e-12)
    assert (f["aer_dn_scav"] < 0).all()
    # only activated sizes are rained out; coagulation alone touches bin 1
    assert (f["aer_n11"] < large).all()
    assert np.allclose(f["aer_n01"], small, rtol=0.05)


@pytest.mark.skipif(not HAVE_OPTICS, reason="physprops file not available")
def test_optics_bounds_band_order_and_direct_mie():
    import netCDF4
    from particula.optics import get_cross_sections, get_mie_efficiencies
    f = fake_fields()
    prov = ps.create_provider({}, {})
    prov.step("t", 100.0, f)
    for k in ("aero_ssa_sw", "aero_g_sw"):
        assert ((f[k] >= 0) & (f[k] <= 1)).all()
    assert (f["aero_tau_sw"] > 0).all() and (f["aero_tau_lw"] > 0).all()
    # sulfate: absorbing only in the thermal-infrared band, which is FIRST
    ssa = f["aero_ssa_sw"][0, :, -1]
    assert ssa[0] < 0.5 and (ssa[9:] > 0.99).all()
    # dry 550 nm-band value against a direct fine-grained Mie integration
    b, op = prov.bins, prov.optics
    with netCDF4.Dataset(ps.DEFAULTS["physprops"]) as ds:
        m = (np.squeeze(ds["refindex_real_aer_sw"][:])[9]
             + 1j * abs(np.squeeze(ds["refindex_im_aer_sw"][:])[9]))
    i = 7
    r = np.geomspace(b.edges[i], b.edges[i + 1], 201)
    wl = 1e-2 / np.linspace(16000, 22650, 41)
    eff = get_mie_efficiencies(r[:, None], wl, m)
    ref = get_cross_sections(eff, r[:, None]).extinction.mean()
    assert op.sw[0][i, 0, 10] == pytest.approx(ref, rel=0.05)


@pytest.mark.skipif(not HAVE_OPTICS, reason="physprops file not available")
def test_humidity_increases_extinction():
    f, g = fake_fields(), fake_fields()
    g["qv"][:] = 9.0e-3
    for x in (f, g):
        ps.create_provider({}, {"coagulation": "false"}).step("t", 100.0, x)
    assert (g["aero_tau_sw"][:, 10] > f["aero_tau_sw"][:, 10]).all()


def p3_droplet_loss(qc, qr, nc, nccn, cf, rho, dry, dt, cfr):
    """Fraction of the cell's droplets P3 removes in one step, written from
    p3_autoconversion_impl.hpp, p3_cloud_rain_acc_impl.hpp and
    p3_back_to_cell_average_impl.hpp (scalar, cell-mean, dry basis)."""
    qc, qr, nc = qc * dry, qr * dry, nc * dry
    nc = max(nc, nccn * cf)
    qci, nci, qri = qc / cf, nc / cf, qr / cfr
    auto = 1350 * qci**2.47 * (nci * 1e-6 * rho / dry)**-1.79
    accr = 67 * qci**1.15 * qri**1.15
    return min((auto * cf + accr * min(cf, cfr)) / qc * dt, 1.0)


@pytest.mark.parametrize("cf", [0.05, 0.2, 0.6, 1.0])
@pytest.mark.parametrize("one", [True, False])
def test_scavenging_equals_p3_droplet_loss(cf, one):
    """Activated aerosol is lost at the rate P3 turns cloud water into rain,
    for any cloud fraction: lost share = cf * (share of the droplets lost)."""
    f = fake_fields(qc=3e-4 * cf)
    f["cldfrac_liq"][:] = cf
    sp = f["transported_species"]
    sp["nc"][0][:] = 1e7 * cf               # below nccn: P3 raises it to nccn
    sp["qr"][0][:] = 2e-5
    opts = {"coagulation": "false", "radiation": "false",
            "rain_fraction_one": str(one).lower()}
    prov = ps.create_provider({}, opts)
    dry = f["pseudo_density"][0, 0] / f["pseudo_density_dry"][0, 0]
    big = f["aer_n10"].copy()               # fully activated bin
    prov.step("t", 100.0, f)
    act = prov.bins.fraction_above(
        ps.critical_radius(0.61, 0.003, np.array([285.0])))[:, 0]
    n0 = prov.bins.lognormal(ps.RF02_MODES) * 1e6 / 1.2
    for lev in range(8):
        p = f["p_mid"][0, lev]
        rho = p / (ps.RD * 285.0 * (1 + (ps.RV / ps.RD - 1) * 5e-3))
        share = p3_droplet_loss(3e-4 * cf, 2e-5, 1e7 * cf, act @ n0, cf,
                                rho, dry, 100.0, 1.0 if one else cf)
        assert 0.005 < share < 1.0
        assert 1 - f["aer_n10"][0, lev] / big[0, lev] == pytest.approx(
            cf * share, rel=1e-9)


def test_scavenging_efficiency_scales_the_number_removed():
    lost = {}
    for eff in (None, 1.0, 0.25, 1.3):
        f = fake_fields(qc=3e-4)
        f["cldfrac_liq"][:] = 0.6
        qc = f["transported_species"]["qc"][0].copy()
        opts = {"coagulation": "false", "radiation": "false"}
        if eff is not None:
            opts["scavenging_efficiency"] = str(eff)
        ps.create_provider({}, opts).step("t", 100.0, f)
        lost[eff] = f["aer_dn_scav"].copy()
        assert np.array_equal(qc, f["transported_species"]["qc"][0])
    assert np.array_equal(lost[None], lost[1.0]) and (lost[1.0] < 0).all()
    assert np.allclose(lost[0.25], 0.25 * lost[1.0], rtol=1e-9)
    assert np.allclose(lost[1.3], 1.3 * lost[1.0], rtol=1e-9)


def test_scavenging_never_removes_more_than_the_cloudy_part():
    f = fake_fields(qc=2e-3)
    f["cldfrac_liq"][:] = 0.3
    f["transported_species"]["qr"][0][:] = 5e-3
    big = f["aer_n12"].copy()
    ps.create_provider({}, {"coagulation": "false", "radiation": "false"}
                       ).step("t", 1800.0, f)
    assert np.allclose(f["aer_n12"], 0.7 * big, rtol=1e-12)


@pytest.mark.parametrize("n", [12, 24])
def test_coagulation_against_smoluchowski(n):
    """Constant kernel K: N(t) = N0 / (1 + K N0 t / 2), at the model time step."""
    b = make_bins(n)
    c = ps.Coagulation(b)
    c.kernel = lambda t, p: np.full((n, n, np.size(t)), 1e-14)
    num = b.lognormal(ps.RF02_MODES)[:, None] * 1e6
    n0, m0 = num.sum(), (b.mass @ num)[0]
    steps = int(round(1.0 / (1e-14 * n0) / 100.0))
    t, p, rho = np.array([285.0]), np.array([9e4]), np.array([1.0])
    for _ in range(steps):
        num = c.step(num, t, p, rho, 100.0)
    exact = 1 / (1 + 1e-14 * n0 * steps * 100.0 / 2)
    assert num.sum() / n0 == pytest.approx(exact, rel=1e-3)
    assert (b.mass @ num)[0] == pytest.approx(m0, rel=1e-10)


def test_long_coagulation_step_conserves_mass():
    b = make_bins()
    num = np.zeros((12, 1))
    num[0] = 1e13
    out = ps.Coagulation(b).step(num, np.array([285.0]), np.array([9e4]),
                                 np.array([1.1]), 300.0)
    assert (out >= 0).all() and out.sum() < num.sum()
    assert (b.mass @ out)[0] == pytest.approx((b.mass @ num)[0], rel=1e-12)


def test_bins_are_ordered_by_number_not_by_name():
    f = fake_fields()
    g = {re_name(k): v.copy() if hasattr(v, "copy") else v
         for k, v in fake_fields().items()}
    for x in (f, g):
        ps.create_provider({}, {"coagulation": "false", "radiation": "false"}
                           ).step("t", 100.0, x)
    assert np.array_equal(f["nccn"], g["nccn"])


def re_name(key):
    return f"aer_n{int(key[5:])}" if key[:5] == "aer_n" and key[5:].isdigit() \
        else key


def test_humidity_is_relative_to_liquid_below_freezing():
    es = 125.4   # over liquid at -20 C (WMO tables: 1.254 hPa); ice: 1.032
    w = 100.0
    p = 7e4
    q = (ps.RD / ps.RV) * w / (p - (1 - ps.RD / ps.RV) * w)
    rh = ps.relative_humidity(np.array([253.15]), np.array([p]), np.array([q]))
    assert rh[0] == pytest.approx(w / es, rel=5e-3)


@pytest.mark.skipif(not HAVE_OPTICS, reason="physprops file not available")
def test_result_does_not_depend_on_columns_per_rank():
    rng = np.random.default_rng(0)
    big = fake_fields(ncol=40, nlev=73, qc=3e-4)
    for k, v in big.items():
        if k.startswith("aer_n") and k[5:].isdigit():
            v *= rng.uniform(0.2, 3, v.shape)
    big["T_mid"] += rng.uniform(-30, 10, big["T_mid"].shape)
    big["cldfrac_liq"][:] = rng.uniform(0, 1, big["T_mid"].shape)
    parts = []
    for i in range(0, 40, 7):
        sub = {k: v[i:i + 7].copy() for k, v in big.items()
               if k != "transported_species"}
        sub["transported_species"] = {
            k: (v[0][i:i + 7].copy(),) + v[1:]
            for k, v in big["transported_species"].items()}
        parts.append(sub)
    for x in [big] + parts:
        ps.create_provider({}, {}).step("t", 100.0, x)
    for k in big:
        if k != "transported_species":
            assert np.array_equal(big[k], np.concatenate([q[k] for q in parts])), k


def parcel_peak(modes, w, temp=284.0, pres=95000.0, n=80):
    """Peak supersaturation of a rising parcel, integrating T, p and the radius
    of every droplet class (number per cm3 of air in modes). Shares no growth or
    cooling formula with UpdraftActivation."""
    from scipy.integrate import solve_ivp
    kappa, rv, rd_air, cp, lv = 0.61, 461.5, 287.04, 1004.64, 2.475e6
    e = np.geomspace(8e-9, 1.0e-6, n + 1)
    rd = np.sqrt(e[1:] * e[:-1])
    num = np.zeros(n)
    for c, rg, sg in modes:
        num += c * np.diff(0.5 * (1 + ps.erf(np.log(e / rg) / (np.sqrt(2) * np.log(sg)))))
    num *= 1e6 / (pres / (rd_air * temp))           # per kg of air
    esat = lambda t: 610.94 * np.exp(17.625 * (t - 273.15) / (t - 30.11))
    koehler = lambda r, t: (2 * 0.072 / (rv * 998.0 * t) / r
                            - kappa * rd**3 / np.maximum(r**3 - rd**3, 1e-30))
    lo, hi = rd * 1.0001, rd * 30                   # equilibrium radius at 99% RH
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        low = koehler(mid, temp) < -0.01
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    r0 = 0.5 * (lo + hi)
    liquid = lambda r: 4 / 3 * np.pi * 998.0 * np.sum(num * r**3)
    qv0, ql0 = 0.99 * 0.622 * esat(temp) / (pres - 0.378 * 0.99 * esat(temp)), liquid(r0)

    def excess(y):
        t, p, qv = y[0], y[1], qv0 + ql0 - liquid(y[2:])
        return qv * p / (0.622 + 0.378 * qv) / esat(t) - 1.0

    def rhs(_, y):
        t, p, r = y[0], y[1], np.maximum(y[2:], rd)
        d = 2.11e-5 * (t / 273.15)**1.94 * 101325.0 / p
        d = d / (1 + d / r * np.sqrt(2 * np.pi / (rv * t)))
        k = 1e-3 * (4.39 + 0.071 * t)
        k = k / (1 + k / (0.96 * r * 1.2 * cp) * np.sqrt(2 * np.pi / (rd_air * t)))
        f = 998.0 * rv * t / (esat(t) * d) + 998.0 * lv / (k * t) * (lv / (rv * t) - 1)
        dr = (excess(y) - koehler(r, t)) / f / r
        dql = 4 * np.pi * 998.0 * np.sum(num * r**2 * dr)
        return np.concatenate([[-ps.GRAV * w / cp + lv / cp * dql,
                                -p * ps.GRAV / (rd_air * t) * w], dr])

    sol = solve_ivp(rhs, (0, 250.0 / w), np.concatenate([[temp, pres], r0]), method="BDF",
                    rtol=1e-6, atol=np.concatenate([[1e-6, 1e-2], np.full(n, 1e-12)]),
                    max_step=1.0 / w)
    s = np.array([excess(y) for y in sol.y.T])
    assert sol.success and 0 < s.argmax() < s.size - 1
    rc = ps.critical_radius(kappa, s.max(), temp)
    active = sum(c * 0.5 * (1 - ps.erf(np.log(rc / rg) / (np.sqrt(2) * np.log(sg))))
                 for c, rg, sg in modes)
    return s.max(), active


@pytest.mark.parametrize("w", [0.1, 0.3, 1.0])
@pytest.mark.parametrize("scale", [1.0, 0.3, 0.1])
def test_updraft_activation_against_parcel_model(w, scale):
    modes = [(125.0, 0.011e-6, 1.2), (65.0 * scale, 0.06e-6, 1.7)]
    s_ref, n_ref = parcel_peak(modes, w)
    b = make_bins(24)
    t, p = np.array([284.0]), np.array([95000.0])
    num = b.lognormal(modes)[:, None] * 1e6 / (p / (287.04 * t))
    s = ps.UpdraftActivation(b, 0.61).peak(num, w, t, p)
    n = (b.fraction_above(ps.critical_radius(0.61, s, t)) * b.lognormal(modes)[:, None]).sum()
    print(f"w {w} scale {scale}: S {100 * s[0]:.3f}% ref {100 * s_ref:.3f}%, N {n:.1f} ref {n_ref:.1f}")
    assert s[0] == pytest.approx(s_ref, rel=0.2)
    if s_ref < 0.008:
        assert n == pytest.approx(n_ref, rel=0.15)
    else:
        # The peak reaches the steep edge of the narrow Aitken mode: number is too
        # high, so the scheme overstates how much small particles make up for a loss
        assert 0.95 * n_ref < n < 1.5 * n_ref


def test_updraft_activation_in_the_provider():
    fixed, few = ps.create_provider({}, {}), []
    up = ps.create_provider({}, {"activation": "updraft", "radiation": "false",
                                 "coagulation": "false", "scavenging": "false"})
    for scale in (1.0, 0.1):
        f = fake_fields(nbin=24, qc=3e-4, scale=scale)
        f["transported_species"]["tke"] = (np.full((3, 8), 0.2), "", "", "")
        f["cldfrac_liq"][0] = 0.0
        f["aer_smax"] = np.full((3, 8), np.nan)
        up.step("t", 100.0, f)
        few.append(f)
    # clear columns keep the fixed supersaturation, cloudy ones respond to the aerosol
    assert np.all(few[0]["aer_smax"][0] == 0.003)
    assert np.all(few[1]["aer_smax"][1:] > 1.2 * few[0]["aer_smax"][1:])
    assert np.all(few[1]["nccn"][1:] > 0.1 * few[0]["nccn"][1:])
    with pytest.raises(ValueError):
        ps.create_provider({}, {"activation": "maybe"}).step("t", 1.0, fake_fields())
    assert fixed.opts["activation"] == "fixed"
