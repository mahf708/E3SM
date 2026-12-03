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
