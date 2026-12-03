"""Tests of the Particula provider without EAMxx.

Run with pytest. The decomposition test needs more than one rank:
mpirun -n 3 python -m pytest -k decomposition test_particula_aerosol.py
"""

import numpy as np
import pytest
from mpi4py import MPI

import particula_aerosol as pa
from particula.optics.humidity import hydrate_index, subsaturated_growth
from particula.optics.mie import get_mie_efficiencies

NX, NY, NLEV, DX = 4, 4, 20, 5000.0


@pytest.fixture(scope="session")
def cache(tmp_path_factory):
    return str(tmp_path_factory.mktemp("optics") / "optics")


def make(cache, **options):
    x, y = np.meshgrid((np.arange(NX) + 0.5) * DX, (np.arange(NY) + 0.5) * DX)
    context = dict(gids=np.arange(NX * NY)[::-1].copy(), lon=x.ravel()[::-1].copy(),
                   lat=y.ravel()[::-1].copy(), rank=0, communicator=MPI.COMM_SELF.py2f(),
                   latent_heat=2.501e6, cp=1004.64, cell_area_m2=DX * DX)
    return pa.create_provider(context, dict(optics_cache=cache, budget_file="", **options))


def host(rh=0.8, u=0.0, v=0.0, omega=0.0, kh=0.0, t=290.0):
    nc = NX * NY
    p_int = np.tile(np.linspace(60000.0, 100000.0, NLEV + 1), (nc, 1))
    p_mid = 0.5 * (p_int[:, 1:] + p_int[:, :-1])
    e = rh * pa.saturation_pressure_liquid(t)
    qv = pa.EPS * e / (p_mid - (1 - pa.EPS) * e)
    dp = np.diff(p_int, axis=1)
    t = np.full((nc, NLEV), t)
    rho = p_mid / (pa.RDRY * t * (1 + (1 / pa.EPS - 1) * qv))
    f = dict(p_int=p_int, p_mid=p_mid, pseudo_density=dp, pseudo_density_dry=dp * (1 - qv),
             T_mid=t, qv=qv, omega=np.full((nc, NLEV), omega),
             horiz_winds=np.stack([np.full((nc, NLEV), u), np.full((nc, NLEV), v)], 1),
             eddy_diff_heat=np.broadcast_to(kh, (nc, NLEV)).copy(),
             shoc_mix_dz=dp / (rho * pa.GRAV))
    for name, nb in (("aero_tau_sw", 14), ("aero_ssa_sw", 14), ("aero_g_sw", 14),
                     ("aero_tau_lw", 16)):
        f[name] = np.zeros((nc, nb, NLEV))
    f["nccn"] = np.zeros((nc, NLEV))
    return f


def test_optics_table_matches_converged_mie_band_mean(cache):
    table = make(cache).optics
    rng = np.random.default_rng(0)
    r, f = np.exp(rng.uniform(np.log(3e-8), np.log(1e-6), 60)), rng.uniform(0, 0.95, 60)
    got = table(r, f)[10]
    water = np.loadtxt(pa.Path(pa.__file__).parent / "data/water_index_segelstein.csv",
                       delimiter=",")
    lo, hi = pa.SW_BANDS[10]
    nu = lo + (np.arange(64) + 0.5) * (hi - lo) / 64  # converged band mean
    w = nu**3 / np.expm1(1.438777 * nu / 5778.0)
    ext = np.zeros(60)
    for wt, lam in zip(w / w.sum(), 1e-2 / nu):
        mw = complex(np.interp(lam * 1e6, water[:, 0], water[:, 1]),
                     np.interp(lam * 1e6, water[:, 0], water[:, 2]))
        ext += wt * get_mie_efficiencies(r, lam, hydrate_index(1.53 + 0j, mw, f / (1 - f))).extinction
    np.testing.assert_allclose(got[:, 0], ext * np.pi * r**2, rtol=0.03)
    # Scattering never exceeds extinction, absorption is the difference
    assert np.all(got[:, 1] <= got[:, 0] * (1 + 1e-12))


def test_growth_and_ccn_threshold_follow_particula(cache):
    prov = make(cache, seed_gsd=1.6, turbulent_mixing=False)
    f = host(rh=0.9)
    prov.step("t0", 100.0, f)
    vd = prov.dry()[0]
    wet, _ = subsaturated_growth(pa.sphere_radius(vd), 0.9, 0.6, prov.kelvin_t / 290.0)
    np.testing.assert_allclose(prov.wet_radius()[0], wet, rtol=1e-6)
    crit = pa.get_kappa_kohler_critical_dry_diameter(0.6, 1.001, 2 * prov.kelvin_t / 290.0)
    expected = prov.particles["n"][2 * pa.sphere_radius(vd) >= crit].sum()
    total = np.sum(f["nccn"] * f["pseudo_density_dry"]) * DX * DX / pa.GRAV
    assert 0 < expected < prov.particles["n"].sum()
    assert total == pytest.approx(expected, rel=1e-12)


def test_water_is_exchanged_once_and_evaporates(cache):
    prov = make(cache, turbulent_mixing=False)
    dm, heat = prov.step("t0", 100.0, host(rh=0.9))
    held = prov.particles["n"] @ prov.particles["w"]
    assert held > 0 and dm.sum() == pytest.approx(held, rel=1e-12)
    np.testing.assert_allclose(heat, dm * 2.501e6)
    dm, _ = prov.step("t1", 100.0, host(rh=0.3))
    assert dm.sum() < 0
    assert dm.sum() == pytest.approx(prov.particles["n"] @ prov.particles["w"] - held, rel=1e-9)


def test_uniform_wind_moves_particles_exactly(cache):
    prov = make(cache, turbulent_mixing=False, water=False)
    prov.step("t0", 100.0, host(u=7.0, v=-3.0))
    x, y = prov.particles["x"].copy(), prov.particles["y"].copy()
    prov.step("t1", 100.0, host(u=7.0, v=-3.0))
    gx, gy = prov.grid.wrap(x + 700.0, y - 300.0)
    np.testing.assert_allclose(prov.particles["x"], gx, atol=1e-6)
    np.testing.assert_allclose(prov.particles["y"], gy, atol=1e-6)


def test_mixing_keeps_a_well_mixed_tracer_well_mixed(cache):
    prov = make(cache, release_p_top=0.0, particles_per_cell=60, water=False)
    kh = 60.0 * np.sin(np.linspace(0, np.pi, NLEV)) ** 2
    for i in range(20):
        f = host(kh=kh)
        prov.step(f"t{i}", 100.0, f)
    counts = np.histogram(prov.particles["p"], bins=f["p_int"][0])[0]
    expected = counts.mean()  # equal air mass in every layer
    # 5 sigma of counting noise for independent particles
    assert np.abs(counts - expected).max() < 5 * np.sqrt(expected)


def test_gas_uptake_closes_and_matches_first_order_loss(cache):
    k = 2e-4
    prov = make(cache, turbulent_mixing=False, water=False, gas_a="a", gas_b="b",
                initial_gas_a=5e-9, rate_a_to_b=k, number_per_kg=1e9, release_p_top=0.0)
    f = host()
    f["a"], f["b"] = np.zeros((2, NX * NY, NLEV))
    prov.step("t0", 100.0, f)
    air = f["pseudo_density"] * DX * DX / pa.GRAV
    total = np.sum((f["a"] + f["b"]) * air)
    h = prov.host_state(f)
    cond = prov.uptake_conductance(h)
    prov.step("t1", 100.0, f)
    P = prov.particles
    assert np.sum((f["a"] + f["b"]) * air) + P["n"] @ P["b"] == pytest.approx(total, rel=1e-12)
    assert f["a"][0, 0] == pytest.approx(5e-9 * np.exp(-k * 100), rel=1e-12)
    # Particles do not move, so each cell is a box with a constant loss rate
    col = prov.grid.column(P["x"], P["y"])
    lev = pa.find_level(f["p_int"], col, P["p"])
    g = np.bincount(lev, P["n"] * cond[lev, np.arange(P["n"].size)], NLEV) / (NX * NY)
    loss = 1 - np.exp(-g * 100 * h["rho"].mean(0) / air.mean(0))
    made = 5e-9 * -np.expm1(-k * 100)
    np.testing.assert_allclose(1 - f["b"].mean(0) / made, loss, rtol=1e-6)


def test_restart_continues_identically(cache, tmp_path):
    opts = dict(checkpoint_prefix=str(tmp_path / "s"), checkpoint_every=1)
    f = lambda: host(u=5.0, omega=0.1, kh=20.0)
    a = make(cache, **opts)
    a.step("t0", 100.0, f())
    a.step("t1", 100.0, f())
    b = make(cache, checkpoint_prefix=str(tmp_path / "s"))
    b.restore("t1")
    fa, fb = f(), f()
    a.step("t2", 100.0, fa)
    b.step("t2", 100.0, fb)
    for k in a.particles:
        np.testing.assert_array_equal(a.particles[k], b.particles[k])
    np.testing.assert_array_equal(fa["aero_tau_sw"], fb["aero_tau_sw"])


def test_unknown_option_is_an_error(cache):
    with pytest.raises(ValueError, match="Unknown provider_options"):
        make(cache, nubmer_per_kg=1e8)


@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs more than one rank")
def test_results_do_not_depend_on_the_decomposition(tmp_path_factory):
    """Same host fields, columns dealt out to the ranks or all on one rank."""
    comm = MPI.COMM_WORLD
    gids = np.arange(NX * NY)
    x, y = np.meshgrid((np.arange(NX) + 0.5) * DX, (np.arange(NY) + 0.5) * DX)

    def run(c, mine):
        context = dict(gids=gids[mine], lon=x.ravel()[mine], lat=y.ravel()[mine], rank=c.rank,
                       communicator=c.py2f(), latent_heat=2.501e6, cp=1004.64)
        prov = pa.create_provider(context, dict(
            optics_cache="", budget_file="", gas_a="a", gas_b="b", initial_gas_a=5e-9,
            rate_a_to_b=2e-4, release_p_top=0.0))
        state = None
        for i in range(4):
            f = host(u=6.0, v=2.0, omega=0.05, kh=30.0)
            f["horiz_winds"] = f["horiz_winds"] + np.sin(gids)[:, None, None]
            f = {k: v[mine].copy() for k, v in f.items()}
            f["a"], f["b"] = state if state else np.zeros((2, len(mine), NLEV))
            dm, _ = prov.step(f"t{i}", 100.0, f)
            state = (f["a"], f["b"])
        return prov, f, dm

    mine = gids[comm.rank::comm.size]
    one, f1, dm1 = run(MPI.COMM_SELF, gids)
    many, f2, dm2 = run(comm, mine)
    for k in one.particles:
        np.testing.assert_array_equal(one.particles[k], many.particles[k])
    for k in ("nccn", "aero_tau_sw", "aero_tau_lw", "a", "b"):
        np.testing.assert_array_equal(f1[k][mine], f2[k])
    np.testing.assert_array_equal(dm1[mine], dm2)


def test_options_given_as_strings_by_cime(cache):
    prov = make(cache, water="false", publish_optics="False", particles_per_cell="4",
                number_per_kg="5.0e7")
    assert prov.o["water"] is False and prov.o["publish_optics"] is False
    assert prov.o["turbulent_mixing"] is True
    assert prov.o["particles_per_cell"] == 4 and prov.o["number_per_kg"] == 5.0e7
    with pytest.raises(ValueError):
        make(cache, water="no thanks")


def test_mixing_keeps_a_uniform_tracer_uniform_where_k_jumps(cache):
    # K as at a stratocumulus top: none in the upper half, strong below
    kh = np.where(np.arange(NLEV) < NLEV // 2, 1.0e-3, 30.0)
    prov = make(cache, release_p_top=0.0, particles_per_cell=200, substep_seconds=50.0, water=False)
    f = host(kh=kh)
    for _ in range(100):
        prov.step("t", 100.0, f)
    P = prov.particles
    k = pa.find_level(f["p_int"], np.zeros(P["p"].size, int), P["p"])
    q = np.bincount(k, minlength=NLEV) / (NX * NY * 200)  # levels have equal mass
    assert np.abs(q - 1).max() < 5 / np.sqrt(NX * NY * 200)


def test_level_jumps_match_implicit_diffusion():
    p_int = np.array([[100.0, 300.0, 400.0, 900.0, 1000.0]])
    ki = np.array([[0.0, 50.0, 2.0, 400.0, 0.0]])
    dp, dt, n = np.diff(p_int[0]), 30.0, 4
    cdf = pa.level_jumps(p_int, ki, dt).reshape(n, n) - np.arange(n)[:, None]
    prob = np.diff(cdf, axis=1, prepend=0.0)
    np.testing.assert_allclose(prob.sum(1), 1.0)
    np.testing.assert_allclose(dp @ prob, dp)  # uniform stays uniform
    q0 = np.array([1.0, 0.0, 2.0, 5.0])
    q1 = (q0 * dp) @ prob / dp
    fl = np.zeros(n + 1)
    fl[1:-1] = ki[0, 1:-1] * np.diff(q1) / (0.5 * (dp[1:] + dp[:-1]))
    np.testing.assert_allclose(q1 - q0, dt * np.diff(fl) / dp, atol=1e-12)
