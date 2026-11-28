#include "physics/p3/eamxx_p3_process_interface.hpp"
#include "share/util/eamxx_timing.hpp"
#include "share/util/eamxx_universal_constants.hpp"
#include "share/physics/physics_functions.hpp"
#include "share/physics/physics_saturation_impl.hpp"

#ifdef EAMXX_HAS_INFERENCE
#include "named_hook.hpp"
#endif

#include <ekat_assert.hpp>

#include <array>
#include <cstdlib>
#include <string>

/*
 * Named hook p3.warm_rain (RFC 0001, contract in hooks/warm_rain.yaml): a
 * package computes the rates of the four warm-rain collision processes
 * (autoconversion, accretion, droplet and rain self-collection).
 *
 * The hook runs before p3_main, outside any kernel, on the state P3's own
 * warm-rain rates are computed from: the state at the start of the step, with
 * the adjustments of p3_main_part1 (see run_warm_rain_emulator). Then:
 *   shadow : its raw rates go to the p3_hook_* history fields only; P3 is
 *            bit-for-bit P3.
 *   replace: its rates are inputs of p3_main as well: part2 merges them into
 *            P3's where its masks say so (warm_rain_emulator_merge), and they
 *            go through P3's conservation checks.
 *
 * p3 parameters, sublist hooks: warm_rain: (RFC 0001 §4.4 keys, then the site's own)
 *   mode                     off | shadow | replace                 (off)
 *   package                  directory with package.yaml
 *   on_error                 abort | native | auto                  (auto: abort in
 *                            replace, native in shadow)
 *   max_fallbacks            abort after this many fallbacks in replace mode (-1: no limit)
 *   autoconv_fallback_scale  factor on P3's autoconversion where use_cloud = 0 (1)
 *   cloud_self_collection    use the hook's droplet self-collection   (true)
 *   version                  1 or 2 (contract version; @2 adds cld_frac_l, cld_frac_r,
 *                            inv_qc_relvar)                         (1)
 *   skip_native              P3 computes no warm-rain rates, and uses the hook's
 *                            everywhere, whatever its masks say      (false)
 */

namespace scream
{

#ifdef EAMXX_HAS_INFERENCE

namespace {
constexpr int num_inputs  = 8;   // p3.warm_rain@1 uses the first 5; @2 all 8
constexpr int num_outputs = 9;
const std::array<const char*, num_inputs> input_names = {"qc", "nc", "qr", "nr", "rho",
                                                         "cld_frac_l", "cld_frac_r", "inv_qc_relvar"};
const std::array<const char*, num_outputs> output_names = {
  "qc2qr_autoconv_tend", "qc2qr_accret_tend", "ncautr", "nc2nr_autoconv_tend", "nc_accret_tend",
  "nc_selfcollect_tend", "nr_selfcollect_tend", "use_cloud", "use_rain"};
} // anonymous namespace

// The hook, and the (ncol, nlev) arrays of doubles it reads and writes: array
// n of the inputs is in(n,:,:), and likewise for the outputs. (One view each,
// not a std::array of views: Cuda kernels cannot read those.) The hook copies
// their host mirrors into its own buffers (v1 of the RFC: host memory).
struct P3Microphysics::WarmRainEmulator {
  using buffer_t = Kokkos::View<double***, Kokkos::LayoutRight, DefaultDevice>;

  e3sm::hooks::NamedHook hook;
  int n_in = 5;      // inputs of the contract version in use (@1: 5, @2: 8)
  buffer_t in, out;
  buffer_t::host_mirror_type in_h, out_h;
};
#endif

// =========================================================================================
void P3Microphysics::init_warm_rain_emulator ()
{
  if (runtime_options.warm_rain_hook_mode == 0) return; // off: nothing loaded

#ifndef EAMXX_HAS_INFERENCE
  EKAT_ERROR_MSG ("[P3Microphysics] Error! p3 hooks.warm_rain.mode != off requires EAMXX_ENABLE_INFERENCE=ON.\n");
#else
  const auto& p = m_params.sublist("hooks").sublist("warm_rain");
  e3sm::hooks::HookOptions opts;
  opts.mode     = p.get<std::string>("mode");
  auto get = [&](const char* k, const char* dflt) {
    return p.isParameter(k) ? p.get<std::string>(k) : std::string(dflt);
  };
  opts.package  = get("package", "");
  opts.on_error = get("on_error", "auto");
  if (p.isParameter("max_fallbacks")) opts.max_fallbacks = p.get<int>("max_fallbacks");
  // This code implements p3.warm_rain@1 and @2 (@2 adds cloud/rain fractions)
  const int version = p.isParameter("version") ? p.get<int>("version") : 1;
  EKAT_REQUIRE_MSG (version == 1 || version == 2, "[P3Microphysics] Error! hooks.warm_rain.version must be 1 or 2.\n");
  opts.expect   = "p3.warm_rain@" + std::to_string(version);
  EKAT_REQUIRE_MSG (not runtime_options.warm_rain_emulator_replaces_p3 or opts.on_error != "native",
      "[P3Microphysics] Error! hooks.warm_rain.skip_native needs on_error: abort (there is no native to fall back to).\n");
  // The python is the one EAMxx was configured with. Embedded, it needs to be told
  // where its standard library is (unless the environment says so already), and
  // where its packages are.
  setenv("PYTHONHOME", EAMXX_INFERENCE_PYTHON_HOME, 0);
  opts.python_path = EAMXX_INFERENCE_PYTHON_PACKAGES;

  auto emu = std::make_shared<WarmRainEmulator>();
  try {
    emu->hook = e3sm::hooks::NamedHook(std::string(P3_HOOKS_DIR) +
                                       (version == 1 ? "/warm_rain.yaml" : "/warm_rain_v2.yaml"), opts);
    emu->n_in = version == 1 ? 5 : 8;
  } catch (const std::exception& e) {
    EKAT_ERROR_MSG ("[P3Microphysics] Error! p3.warm_rain hook: " + std::string(e.what()) + "\n");
  }

  emu->in    = WarmRainEmulator::buffer_t("p3_warm_rain_hook_in",  num_inputs,  m_num_cols, m_num_levs);
  emu->out   = WarmRainEmulator::buffer_t("p3_warm_rain_hook_out", num_outputs, m_num_cols, m_num_levs);
  emu->in_h  = Kokkos::create_mirror_view(emu->in);
  emu->out_h = Kokkos::create_mirror_view(emu->out);
  m_warm_rain_emulator = emu;

  // What part2 reads (padding stays zero, and is not used)
  const int nk_pack = ekat::npack<Pack>(m_num_levs);
  auto& rates = m_emulated_warm_rain;
  rates.qc2qr_autoconv_tend = view_2d("p3_emu_qc2qr_autoconv_tend", m_num_cols, nk_pack);
  rates.qc2qr_accret_tend   = view_2d("p3_emu_qc2qr_accret_tend",   m_num_cols, nk_pack);
  rates.ncautr              = view_2d("p3_emu_ncautr",              m_num_cols, nk_pack);
  rates.nc2nr_autoconv_tend = view_2d("p3_emu_nc2nr_autoconv_tend", m_num_cols, nk_pack);
  rates.nc_accret_tend      = view_2d("p3_emu_nc_accret_tend",      m_num_cols, nk_pack);
  rates.nc_selfcollect_tend = view_2d("p3_emu_nc_selfcollect_tend", m_num_cols, nk_pack);
  rates.nr_selfcollect_tend = view_2d("p3_emu_nr_selfcollect_tend", m_num_cols, nk_pack);
  rates.use_cloud           = view_2d("p3_emu_use_cloud",           m_num_cols, nk_pack);
  rates.use_rain            = view_2d("p3_emu_use_rain",            m_num_cols, nk_pack);

  m_atm_logger->info("[P3Microphysics] Named hook: " + emu->hook.provenance());

  // Provenance on history: every p3_hook_* field carries the hook's identity
  // (site@version, mode, package and its sha256, backend) and the site options.
  {
    const std::string prov = emu->hook.provenance() +
        " autoconv_fallback_scale=" + std::to_string(runtime_options.warm_rain_emulator_autoconv_fallback_scale) +
        " cloud_self_collection=" + (runtime_options.warm_rain_emulator_cloud_self_collection ? "true" : "false") +
        " skip_native=" + (runtime_options.warm_rain_emulator_replaces_p3 ? "true" : "false") +
        " on_error=" + opts.on_error;
    using stratts_t = std::map<std::string, std::string>;
    for (int n=0; n<num_outputs; ++n) {
      auto& atts = get_field_out(std::string("p3_hook_") + output_names[n])
                       .get_header().get_extra_data<stratts_t>("io: string attributes");
      atts["named_hook"] = prov;
    }
  }
  m_atm_logger->info("[P3Microphysics]   autoconversion fallback scale: " +
                     std::to_string(runtime_options.warm_rain_emulator_autoconv_fallback_scale) +
                     ", hook droplet self-collection: " +
                     (runtime_options.warm_rain_emulator_cloud_self_collection ? "on" : "off") +
                     (runtime_options.warm_rain_emulator_replaces_p3 ? ", skip_native" : ""));
#endif
}

#ifdef EAMXX_HAS_INFERENCE
// =========================================================================================
void P3Microphysics::run_warm_rain_emulator ()
{
  using policy_t = Kokkos::MDRangePolicy<KT::ExeSpace, Kokkos::Rank<2>>;
  constexpr int N = Pack::n;

  start_timer("EAMxx::P3::warm_rain_emulator");

  auto& emu = *m_warm_rain_emulator;
  const int ncol = m_num_cols;
  const int nlev = m_num_levs;

  // 1. The inputs, as (ncol, nlev) arrays of doubles: the state P3's process rates
  //    are computed from, i.e., with what p3_main_part1 does to it first (dry
  //    density, clipping of trace cloud and rain, activation or prescription of
  //    nc, melting of trace ice into rain). KEEP IN SYNC with p3_main_part1.
  {
    using PhysF = physics::Functions<Real, DefaultDevice>;
    constexpr Real qsmall     = P3F::C::QSMALL;
    constexpr Real nccnst     = P3F::C::NCCNST;
    constexpr Real g          = P3F::C::gravit.value;
    constexpr Real T_zerodegc = P3F::C::T_zerodegc.value;
    const auto qc  = prog_state.qc;
    const auto nc  = prog_state.nc;
    const auto qr  = prog_state.qr;
    const auto nr  = prog_state.nr;
    const auto qi  = prog_state.qi;
    const auto qv  = prog_state.qv;
    const auto th  = prog_state.th;
    const auto pres           = diag_inputs.pres;
    const auto inv_exner      = diag_inputs.inv_exner;
    const auto dpres          = diag_inputs.dpres;
    const auto dz             = diag_inputs.dz;
    const auto cld_frac_l     = diag_inputs.cld_frac_l;
    const auto nccn           = diag_inputs.nccn;
    const auto nc_nuceat_tend = diag_inputs.nc_nuceat_tend;
    const auto cld_frac_r     = diag_inputs.cld_frac_r;
    const auto inv_qc_relvar  = diag_inputs.inv_qc_relvar;
    const bool predict_nc     = infrastructure.predictNc;
    const bool prescribed_ccn = infrastructure.prescribedCCN;
    const Real dt             = infrastructure.dt;
    const Real ccn_factor     = runtime_options.spa_ccn_to_nc_factor;
    const Real ccn_exponent   = runtime_options.spa_ccn_to_nc_exponent;
    const auto in  = emu.in;
    const int nk_pack = ekat::npack<Pack>(nlev);
    Kokkos::parallel_for("p3_warm_rain_emulator_inputs", policy_t({0, 0}, {ncol, nk_pack}),
                         KOKKOS_LAMBDA (const int i, const int p) {
      const auto range_mask = ekat::range<IntPack>(p*N) < nlev;
      const Pack rho     = dpres(i,p) / dz(i,p) / g;
      const Pack inv_rho = 1 / rho;
      Pack qc_p = qc(i,p), nc_p = nc(i,p), qr_p = qr(i,p), nr_p = nr(i,p);

      // Trace cloud evaporates; otherwise droplets are activated or prescribed
      const auto dry_c = qc_p < qsmall;
      const auto wet_c = !dry_c && range_mask;
      qc_p.set(dry_c, 0);
      nc_p.set(dry_c, 0);
      if (prescribed_ccn) {
        const Pack inv_cld_frac_l = 1 / cld_frac_l(i,p);
        Pack nccn_scaled = nccn(i,p) / inv_cld_frac_l;
        nccn_scaled = pow(nccn_scaled, ccn_exponent);
        nc_p.set(wet_c, max(nc_p, ccn_factor * nccn_scaled));
      } else if (predict_nc) {
        nc_p.set(wet_c, max(nc_p + nc_nuceat_tend(i,p) * dt, 0.0));
      } else {
        nc_p.set(wet_c, nccnst * inv_rho);
      }

      // Trace rain evaporates
      const auto dry_r = qr_p < qsmall;
      qr_p.set(dry_r, 0);
      nr_p.set(dry_r, 0);

      // Trace ice above freezing melts into rain, unless it sublimates first
      const Pack exner = 1 / inv_exner(i,p);
      const Pack T_atm = th(i,p) * exner;
      const Pack qv_sat_i = PhysF::qv_sat_dry(T_atm, pres(i,p), true, range_mask, PhysF::MurphyKoop,
                                              "p3 warm-rain emulator inputs");
      const Pack qv_supersat_i = qv(i,p) / qv_sat_i - 1;
      const Pack qi_p = qi(i,p);
      const auto sublimates = qi_p < qsmall || (qi_p < 1.e-8 && qv_supersat_i < -0.1);
      const auto melts = !sublimates && qi_p >= qsmall && qi_p < 1.e-8 && T_atm >= T_zerodegc;
      qr_p.set(melts, qr_p + qi_p);

      for (int s=0; s<N; ++s) {
        const int k = p*N + s;
        if (k < nlev) {
          in(0,i,k) = qc_p[s];
          in(1,i,k) = nc_p[s];
          in(2,i,k) = qr_p[s];
          in(3,i,k) = nr_p[s];
          in(4,i,k) = rho[s];
          in(5,i,k) = cld_frac_l(i,p)[s];      // (@2 only)
          in(6,i,k) = cld_frac_r(i,p)[s];
          in(7,i,k) = inv_qc_relvar(i,p)[s];
        }
      }
    });
    Kokkos::fence();
  }

  // 2. The hook, on the host (flattened (ncol, nlev), level fastest)
  Kokkos::deep_copy(emu.in_h, emu.in);
  const std::int64_t npts = static_cast<std::int64_t>(ncol) * nlev;
  bool usable = true;
  try {
    for (int n=0; n<emu.n_in; ++n) {
      auto buf = emu.hook.input(input_names[n], npts);
      std::copy(emu.in_h.data() + n*npts, emu.in_h.data() + (n+1)*npts, buf.begin());
    }
    emu.hook.set_param("dt", infrastructure.dt);
    usable = emu.hook.run(npts);   // outputs checked: finite, masks 0/1
    for (int n=0; n<num_outputs; ++n) {
      const auto out = emu.hook.output(output_names[n]);
      std::copy(out.begin(), out.end(), emu.out_h.data() + n*npts);
    }
  } catch (const std::exception& e) {
    EKAT_ERROR_MSG ("[P3Microphysics] Error! p3.warm_rain hook (rank " + std::to_string(get_comm().rank()) +
                    "): " + std::string(e.what()) + "\n");
  }
  m_warm_rain_usable = usable;
  if (not usable) {
    // on_error: native. Nothing is merged this step, so P3 commits its own rates; never silent.
    m_atm_logger->warn("[P3Microphysics] p3.warm_rain hook output rejected; P3's rates used this step (fallbacks so far: " +
                       std::to_string(emu.hook.stats().fallbacks) + ")");
  }
  Kokkos::deep_copy(emu.out, emu.out_h);

  // 3. Its rates, as packs: for part2 (replace), and raw on history (p3_hook_*)
  {
    const auto out   = emu.out;
    const auto rates = m_emulated_warm_rain;
    using view_t = decltype(rates.use_cloud);
    std::array<view_t, num_outputs> diag;
    for (int n=0; n<num_outputs; ++n)
      diag[n] = get_field_out(std::string("p3_hook_") + output_names[n]).get_view<Pack**>();
    const auto d0 = diag[0], d1 = diag[1], d2 = diag[2], d3 = diag[3], d4 = diag[4],
               d5 = diag[5], d6 = diag[6], d7 = diag[7], d8 = diag[8];
    Kokkos::parallel_for("p3_warm_rain_hook_outputs", policy_t({0, 0}, {ncol, nlev}),
                         KOKKOS_LAMBDA (const int i, const int k) {
      const int p = k / N, s = k % N;
      rates.qc2qr_autoconv_tend(i,p)[s] = d0(i,p)[s] = out(0,i,k);
      rates.qc2qr_accret_tend(i,p)[s]   = d1(i,p)[s] = out(1,i,k);
      rates.ncautr(i,p)[s]              = d2(i,p)[s] = out(2,i,k);
      rates.nc2nr_autoconv_tend(i,p)[s] = d3(i,p)[s] = out(3,i,k);
      rates.nc_accret_tend(i,p)[s]      = d4(i,p)[s] = out(4,i,k);
      rates.nc_selfcollect_tend(i,p)[s] = d5(i,p)[s] = out(5,i,k);
      rates.nr_selfcollect_tend(i,p)[s] = d6(i,p)[s] = out(6,i,k);
      rates.use_cloud(i,p)[s]           = d7(i,p)[s] = out(7,i,k);
      rates.use_rain(i,p)[s]            = d8(i,p)[s] = out(8,i,k);
    });
    Kokkos::fence();
    // A rejected batch is not data: its history fields get the fill value, not zeros
    if (not usable) {
      for (int n=0; n<num_outputs; ++n)
        get_field_out(std::string("p3_hook_") + output_names[n]).deep_copy(constants::fill_value<Real>);
    }
  }

  stop_timer("EAMxx::P3::warm_rain_emulator");
}
#else
// =========================================================================================
void P3Microphysics::run_warm_rain_emulator ()
{
  EKAT_ERROR_MSG ("[P3Microphysics] Error! p3 hooks.warm_rain requires EAMXX_ENABLE_INFERENCE=ON.\n");
}
#endif

} // namespace scream
