#include "aerocom_cld.hpp"

#include "aerocom_cld_util.hpp"
#include "share/physics/eamxx_common_physics_functions.hpp"

#include <string>

namespace scream {

AeroComCld::
AeroComCld(const ekat::Comm &comm,
           const ekat::ParameterList &params,
           const std::shared_ptr<const AbstractGrid>& grid)
 : AbstractDiagnostic(comm, params, grid)
{
  EKAT_REQUIRE_MSG(params.isParameter("aero_com_cld_kind"),
                   "Error! AeroComCld requires 'aero_com_cld_kind' in its "
                   "input parameters.\n");

  m_topbot = m_params.get<std::string>("aero_com_cld_kind");
  // check if m_topbot is "Bot" or "Top", else error out
  EKAT_REQUIRE_MSG(m_topbot == "Bot" || m_topbot == "Top",
                   "Error! AeroComCld requires 'aero_com_cld_kind' "
                   "to be 'Bot' or 'Top' in its input parameters.\n");

  // The fields required for this diagnostic to be computed
  m_field_in_names = {
   "T_mid"          ,
   "pseudo_density" ,
   "p_mid"          ,
   "qv"             ,
   "qc"             ,
   "qi"             ,
   "eff_radius_qc"  ,
   "eff_radius_qi"  ,
   "cldfrac_tot"    ,
   "nc"             ,
   "ni"             ,
  };

  // Construct and allocate one output per quantity. There is no mask: clear
  // columns get 0 in every output, and are those where cldfrac_tot is 0.
  using stratt_t = std::map<std::string, std::string>;
  const std::string where = m_topbot=="Top" ? "cloud top" : "cloud bottom";
  for (const auto& q : aerocom_cld_quantities()) {
    FieldIdentifier fid(aerocom_cld_output_name(m_topbot, q.name),
                        m_grid->get_2d_scalar_layout(), q.units, m_grid->name());
    Field f(fid);
    f.allocate_view();

    // Self-document what the output holds, since most are weighted sums
    auto& io_atts = f.get_header().get_extra_data<stratt_t>("io: string attributes");
    auto& long_name = io_atts["long_name"];
    long_name = q.description + " at " + where;
    if (not q.weight.empty()) {
      long_name += ", weighted by cloud fraction (divide by " +
                   aerocom_cld_output_name(m_topbot, q.weight) +
                   " for the in-cloud value)";
    }

    add_output(f);
    m_out[q.name] = f;
  }
}

void AeroComCld::compute_impl()
{
  /* The goal of this routine/impl is to calculate properties at cloud top
   * based on the AeroCom recommendation. See reference for routine
   * get_subcolumn_mask in rrtmpg, where equation 14 is used for the
   * maximum-random overlap assumption for subcolumn generation. We use
   * equation 13, the column counterpart. The order is reversed to calculate
   * cloud-bottom properties as well.
   */
  using KT          = KokkosTypes<DefaultDevice>;
  using RangePolicy = Kokkos::RangePolicy<typename KT::ExeSpace>;

  using PF = scream::PhysicsFunctions<DefaultDevice>;

  // Get the input fields
  const auto tmid = m_fields_in.at("T_mid").get_view<const Real **>();
  const auto pden = m_fields_in.at("pseudo_density").get_view<const Real **>();
  const auto pmid = m_fields_in.at("p_mid").get_view<const Real **>();
  const auto qv   = m_fields_in.at("qv").get_view<const Real **>();
  const auto qc   = m_fields_in.at("qc").get_view<const Real **>();
  const auto qi   = m_fields_in.at("qi").get_view<const Real **>();
  const auto rel  = m_fields_in.at("eff_radius_qc").get_view<const Real **>();
  const auto rei  = m_fields_in.at("eff_radius_qi").get_view<const Real **>();
  const auto cld  = m_fields_in.at("cldfrac_tot").get_view<const Real **>();
  const auto nc   = m_fields_in.at("nc").get_view<const Real **>();
  const auto ni   = m_fields_in.at("ni").get_view<const Real **>();

  // Get gravity acceleration constant from constants
  using physconst = scream::physics::Constants<Real>;

  // Set two potentially tunable parameters
  auto q_threshold           = q_thresh_set();
  auto cldfrac_tot_threshold = cldfrac_tot_thresh_set();

  const int ncols = m_grid->get_num_local_dofs();
  const int nlevs = m_grid->get_num_vertical_levels();

  bool is_top     = (m_topbot == "Top");

  // The output for each quantity
  const auto o_tmid          = m_out.at("T_mid").get_view<Real *>();
  const auto o_pmid          = m_out.at("p_mid").get_view<Real *>();
  const auto o_cldfrac_ice   = m_out.at("cldfrac_ice").get_view<Real *>();
  const auto o_cldfrac_liq   = m_out.at("cldfrac_liq").get_view<Real *>();
  const auto o_cdnc          = m_out.at("cdnc").get_view<Real *>();
  const auto o_eff_radius_qc = m_out.at("eff_radius_qc").get_view<Real *>();
  const auto o_eff_radius_qi = m_out.at("eff_radius_qi").get_view<Real *>();
  const auto o_nc            = m_out.at("nc").get_view<Real *>();
  const auto o_ni            = m_out.at("ni").get_view<Real *>();
  const auto o_cldfrac_tot   = m_out.at("cldfrac_tot").get_view<Real *>();

  // One thread per column, as in RRTMGP's compute_aerocom_cloudtop: the loop over
  // levels is serial, and its sums must be done once per column, not once per thread
  Kokkos::parallel_for(
      "Compute " + name() + m_topbot, RangePolicy(0, ncols),
      KOKKOS_LAMBDA(const int icol) {
        // Subview the inputs at icol
        auto tmid_icol = ekat::subview(tmid, icol);
        auto pden_icol = ekat::subview(pden, icol);
        auto pmid_icol = ekat::subview(pmid, icol);
        auto qv_icol   = ekat::subview(qv, icol);
        auto qc_icol   = ekat::subview(qc, icol);
        auto qi_icol   = ekat::subview(qi, icol);
        auto rel_icol  = ekat::subview(rel, icol);
        auto rei_icol  = ekat::subview(rei, icol);
        auto cld_icol  = ekat::subview(cld, icol);
        auto nc_icol   = ekat::subview(nc, icol);
        auto ni_icol   = ekat::subview(ni, icol);

        // Initialize the 1D "clear fraction" as 1 (totally clear)
        auto clr_icol = 1.0;

        // The sums for this column, written to the output after the loop
        Real s_tmid = 0, s_pmid = 0, s_cldfrac_ice = 0, s_cldfrac_liq = 0,
             s_cdnc = 0, s_nc = 0, s_ni = 0, s_eff_radius_qc = 0,
             s_eff_radius_qi = 0;

        // Loop over all layers in serial (due to accumulative
        // product), starting at 2 (second highest) layer because the
        // highest is assumed to hav no clouds for cldtop, but starting
        // at m_nlevs-1 for cldbot

        auto topbot_calcs = [&](int ilay) {
          // Only do the calculation if certain conditions are met
          if((qc_icol(ilay) + qi_icol(ilay)) > q_threshold &&
             (cld_icol(ilay) > cldfrac_tot_threshold)) {
            /* PART I: Probabilistically determining cloud top/bot */
            // Populate clr_tmp as the clear-sky fraction
            // probability of this level, where clr_icol is that of
            // the previous level
            auto clr_tmp =
                clr_icol *
                (1.0 - ekat::impl::max(cld_icol(ilay - 1), cld_icol(ilay))) /
                (1.0 - ekat::impl::min(cld_icol(ilay - 1),
                                       Real(1.0 - cldfrac_tot_threshold)));
            // Temporary variable for probability "weights"
            auto wts = clr_icol - clr_tmp;
            // Temporary variable for liquid "phase"
            auto phi = qc_icol(ilay) / (qc_icol(ilay) + qi_icol(ilay));
            /* PART II: The inferred properties */
            /* In general, converting a 3D property X to a 2D cloud-top
             * counterpart x follows: x(i) += X(i,k) * weights * Phase
             * but X and Phase are not always needed */
            s_tmid += tmid_icol(ilay) * wts;
            s_pmid += pmid_icol(ilay) * wts;
            s_cldfrac_ice += (1.0 - phi) * wts;
            s_cldfrac_liq += phi * wts;
            // cdnc
            /* We need to convert nc from 1/mass to 1/volume first, and
             * from grid-mean to in-cloud, but after that, the
             * calculation follows the general logic */
            auto dz = PF::calculate_dz(pden_icol(ilay), pmid_icol(ilay),
                                       tmid_icol(ilay), qv_icol(ilay));
            auto cdnc = nc_icol(ilay) * pden_icol(ilay) / dz /
                        physconst::gravit.value / cld_icol(ilay);
            s_cdnc += cdnc * phi * wts;
            s_nc += nc_icol(ilay) * phi * wts;
            s_ni += ni_icol(ilay) * (1.0 - phi) * wts;
            s_eff_radius_qc += rel_icol(ilay) * phi * wts;
            s_eff_radius_qi += rei_icol(ilay) * (1.0 - phi) * wts;
            // Reset clr_icol to clr_tmp to accumulate
            clr_icol = clr_tmp;
          }
        };

        if(is_top) {
          for(int ilay = 1; ilay < nlevs; ++ilay) {
            topbot_calcs(ilay);
          }
        } else {
          for(int ilay = nlevs - 1; ilay > 0; --ilay) {
            topbot_calcs(ilay);
          }
        }

        o_tmid(icol)          = s_tmid;
        o_pmid(icol)          = s_pmid;
        o_cldfrac_ice(icol)   = s_cldfrac_ice;
        o_cldfrac_liq(icol)   = s_cldfrac_liq;
        o_cdnc(icol)          = s_cdnc;
        o_nc(icol)            = s_nc;
        o_ni(icol)            = s_ni;
        o_eff_radius_qc(icol) = s_eff_radius_qc;
        o_eff_radius_qi(icol) = s_eff_radius_qi;

        // After the serial loop over levels, the cloudy fraction is
        // defined as (1 - clr_icol). This is true because
        // clr_icol is the result of accumulative probabilities
        // (their products)
        o_cldfrac_tot(icol) = 1.0 - clr_icol;
      });
}

}  // namespace scream
