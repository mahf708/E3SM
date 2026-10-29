#include <catch2/catch.hpp>

#include "share/diagnostics/aerocom_cld_util.hpp"
#include "share/diagnostics/register_diagnostics.hpp"
#include "share/field/field_utils.hpp"
#include "share/grid/point_grid.hpp"
#include "share/physics/eamxx_common_physics_functions.hpp"
#include "share/physics/physics_constants.hpp"
#include "share/core/eamxx_setup_random_test.hpp"

#include <cmath>
#include <iostream>
#include <limits>

namespace scream {

namespace {

using HostOutput = Kokkos::View<Real**,Kokkos::HostSpace>;

// A host, serial reference of the AeroComCld algorithm: the arithmetic of the kernel,
// in the same order, one column at a time. Like the kernel, the overlap at layer k is
// computed against layer k-1 for both kinds. Outputs are indexed in the order of
// aerocom_cld_quantities().
HostOutput aerocom_reference (const std::string& topbot,
                              const std::map<std::string,Field>& fields)
{
  using PF = PhysicsFunctions<HostDevice>;
  using physconst = physics::Constants<Real>;

  for (const auto& it : fields) {
    it.second.sync_to_host();
  }
  const auto tmid = fields.at("T_mid").get_view<const Real**,Host>();
  const auto pden = fields.at("pseudo_density").get_view<const Real**,Host>();
  const auto pmid = fields.at("p_mid").get_view<const Real**,Host>();
  const auto qv   = fields.at("qv").get_view<const Real**,Host>();
  const auto qc   = fields.at("qc").get_view<const Real**,Host>();
  const auto qi   = fields.at("qi").get_view<const Real**,Host>();
  const auto rel  = fields.at("eff_radius_qc").get_view<const Real**,Host>();
  const auto rei  = fields.at("eff_radius_qi").get_view<const Real**,Host>();
  const auto cld  = fields.at("cldfrac_tot").get_view<const Real**,Host>();
  const auto nc   = fields.at("nc").get_view<const Real**,Host>();
  const auto ni   = fields.at("ni").get_view<const Real**,Host>();

  const int ncols = tmid.extent(0);
  const int nlevs = tmid.extent(1);

  const auto quantities = aerocom_cld_quantities();
  std::map<std::string,int> idx;
  for (int i=0; i<static_cast<int>(quantities.size()); ++i) {
    idx[quantities[i].name] = i;
  }
  HostOutput out("aerocom_ref",ncols,quantities.size());

  const auto q_threshold           = q_thresh_set();
  const auto cldfrac_tot_threshold = cldfrac_tot_thresh_set();

  for (int icol=0; icol<ncols; ++icol) {
    auto o = [&](const std::string& q) -> Real& { return out(icol,idx.at(q)); };
    auto clr = 1.0;
    auto calcs = [&](const int k) {
      if ((qc(icol,k) + qi(icol,k)) > q_threshold &&
          (cld(icol,k) > cldfrac_tot_threshold)) {
        auto clr_tmp = clr *
            (1.0 - std::max(cld(icol,k-1), cld(icol,k))) /
            (1.0 - std::min(cld(icol,k-1), Real(1.0 - cldfrac_tot_threshold)));
        auto wts = clr - clr_tmp;
        auto phi = qc(icol,k) / (qc(icol,k) + qi(icol,k));
        auto dz = PF::calculate_dz(pden(icol,k),pmid(icol,k),tmid(icol,k),qv(icol,k));
        auto cdnc = nc(icol,k) * pden(icol,k) / dz /
                    physconst::gravit.value / cld(icol,k);
        o("T_mid")         += tmid(icol,k) * wts;
        o("p_mid")         += pmid(icol,k) * wts;
        o("cldfrac_ice")   += (1.0 - phi) * wts;
        o("cldfrac_liq")   += phi * wts;
        o("cdnc")          += cdnc * phi * wts;
        o("nc")            += nc(icol,k) * phi * wts;
        o("ni")            += ni(icol,k) * (1.0 - phi) * wts;
        o("eff_radius_qc") += rel(icol,k) * phi * wts;
        o("eff_radius_qi") += rei(icol,k) * (1.0 - phi) * wts;
        clr = clr_tmp;
      }
    };
    if (topbot=="Top") {
      for (int k=1; k<nlevs; ++k) calcs(k);
    } else {
      for (int k=nlevs-1; k>0; --k) calcs(k);
    }
    o("cldfrac_tot") = 1.0 - clr;
  }
  return out;
}

// The output of an AeroComCld diag for quantity q, synced to host
Field get_output (const std::shared_ptr<AbstractDiagnostic>& diag, const std::string& q)
{
  const auto& kind = diag->get_params().get<std::string>("aero_com_cld_kind");
  auto f = diag->get(aerocom_cld_output_name(kind,q));
  f.sync_to_host();
  return f;
}

// The value of the output of an AeroComCld diag for quantity q at column icol
Real value (const std::shared_ptr<AbstractDiagnostic>& diag, const std::string& q,
            const int icol = 0)
{
  return get_output(diag,q).get_view<const Real*,Host>()(icol);
}

// Check that every output of the diag is finite and matches the serial reference.
// Prints the first few mismatches, so that a failure says what kind of wrong it is.
void check_against_reference (const std::shared_ptr<AbstractDiagnostic>& diag,
                              const std::map<std::string,Field>& fields,
                              const std::string& topbot,
                              const std::string& label)
{
  const auto ref = aerocom_reference(topbot,fields);

  // The reference runs on host and the diag maybe on device, where the compiler
  // may contract to fma: compare with a tolerance
  const Real tol = std::sqrt(std::numeric_limits<Real>::epsilon());

  const auto quantities = aerocom_cld_quantities();
  int nbad = 0, nonfinite = 0;
  for (int iq=0; iq<static_cast<int>(quantities.size()); ++iq) {
    const auto& q = quantities[iq].name;
    const auto diag_v = get_output(diag,q).get_view<const Real*,Host>();
    for (int icol=0; icol<static_cast<int>(diag_v.extent(0)); ++icol) {
      const Real v = diag_v(icol);
      const Real r = ref(icol,iq);
      const bool ok = std::isfinite(v) and v==Approx(r).epsilon(tol);
      if (not ok) {
        if (nbad<5) {
          std::cout << " AeroComCld" << topbot << " mismatch (" << label << ")"
                    << " - col: " << icol << " - output: " << q
                    << " - diag: " << v << " - reference: " << r
                    << " - ratio: " << v/r << "\n";
        }
        ++nbad;
        nonfinite += not std::isfinite(v);
      }
    }
  }
  INFO ("AeroComCld" + topbot + ", " + label + ": " + std::to_string(nbad) + " wrong values, " +
        std::to_string(nonfinite) + " of them not finite");
  REQUIRE (nbad==0);
}

// Set inputs that look like an atmosphere: pressure growing downward, and clear,
// liquid-only, ice-only and fully cloudy layers mixed in every column.
void set_realistic_inputs (const std::map<std::string,Field>& fields, int& seed)
{
  auto set = [&](const std::string& n, const Real lb, const Real ub) {
    randomize_uniform(fields.at(n),seed++,lb,ub);
    fields.at(n).sync_to_host();
  };
  const auto pden = fields.at("pseudo_density").get_view<const Real**,Host>();
  const int nlevs = pden.extent(1);
  set("T_mid",200,300);
  set("pseudo_density",0.5e5/nlevs,1.5e5/nlevs);
  set("qv",0,0.02);
  set("qc",-5e-4,1e-3);
  set("qi",-5e-4,1e-3);
  set("eff_radius_qc",5,20);
  set("eff_radius_qi",10,50);
  set("cldfrac_tot",-0.3,1.2);
  set("nc",1e7,1e9);
  set("ni",1e3,1e6);

  auto pmid = fields.at("p_mid").get_view<Real**,Host>();
  auto qc   = fields.at("qc").get_view<Real**,Host>();
  auto qi   = fields.at("qi").get_view<Real**,Host>();
  auto cld  = fields.at("cldfrac_tot").get_view<Real**,Host>();
  for (int icol=0; icol<static_cast<int>(pmid.extent(0)); ++icol) {
    Real p_int = 100;
    for (int k=0; k<nlevs; ++k) {
      pmid(icol,k) = p_int + pden(icol,k)/2;
      p_int += pden(icol,k);
      qc(icol,k)  = std::max(qc(icol,k),Real(0));
      qi(icol,k)  = std::max(qi(icol,k),Real(0));
      cld(icol,k) = std::min(std::max(cld(icol,k),Real(0)),Real(1));
    }
  }
  for (const std::string n : {"p_mid","qc","qi","cldfrac_tot"}) {
    fields.at(n).sync_to_dev();
  }
}

std::map<std::string,Field>
create_inputs (const std::shared_ptr<const AbstractGrid>& grid,
               const util::TimeStamp& t0)
{
  using namespace ShortFieldTagsNames;
  using namespace ekat::units;

  const auto micron = m / 1000000;
  const auto layout = grid->get_3d_scalar_layout(LEV);
  const std::vector<std::pair<std::string,ekat::units::Units>> inputs = {
    {"T_mid", K}, {"pseudo_density", Pa}, {"p_mid", Pa}, {"qv", kg/kg},
    {"qc", kg/kg}, {"qi", kg/kg}, {"eff_radius_qc", micron},
    {"eff_radius_qi", micron}, {"cldfrac_tot", none}, {"nc", 1/kg}, {"ni", 1/kg}
  };
  std::map<std::string,Field> fields;
  for (const auto& [n,u] : inputs) {
    Field f(FieldIdentifier(n,layout,u,grid->name()));
    f.allocate_view();
    f.get_header().get_tracking().update_time_stamp(t0);
    fields.emplace(n,f);
  }
  return fields;
}

std::shared_ptr<AbstractDiagnostic>
create_diag (const std::string& topbot,
             const std::map<std::string,Field>& fields,
             const std::shared_ptr<const AbstractGrid>& grid)
{
  ekat::Comm comm(MPI_COMM_WORLD);
  ekat::ParameterList params;
  params.set<std::string>("aero_com_cld_kind",topbot);
  auto diag = DiagnosticFactory::instance().create("AeroComCld",comm,params,grid);
  for (const auto& it : fields) {
    diag->set_input_field(it.second);
  }
  diag->initialize();
  return diag;
}

void hand_cases (const int nlevs) {
  using namespace ShortFieldTagsNames;
  using namespace ekat::units;

  // A world comm
  ekat::Comm comm(MPI_COMM_WORLD);

  // A time stamp
  util::TimeStamp t0({2024, 1, 1}, {0, 0, 0});

  const auto micron = m / 1000000;

  // Create a grids manager - single column for these tests
  const int ncols = 1;

  auto grid = create_point_grid("physics", ncols*comm.size(), nlevs, comm);

  // Input
  FieldLayout scalar2d_layout = grid->get_3d_scalar_layout(LEV);

  // Create fields
  FieldIdentifier tm_fid("T_mid", scalar2d_layout, K, grid->name());
  FieldIdentifier pd_fid("pseudo_density", scalar2d_layout, Pa, grid->name());
  FieldIdentifier pm_fid("p_mid", scalar2d_layout, Pa, grid->name());
  FieldIdentifier qv_fid("qv", scalar2d_layout, kg / kg, grid->name());
  FieldIdentifier qc_fid("qc", scalar2d_layout, kg / kg, grid->name());
  FieldIdentifier qi_fid("qi", scalar2d_layout, kg / kg, grid->name());
  FieldIdentifier ec_fid("eff_radius_qc", scalar2d_layout, micron,
                         grid->name());
  FieldIdentifier ei_fid("eff_radius_qi", scalar2d_layout, micron,
                         grid->name());
  FieldIdentifier cd_fid("cldfrac_tot", scalar2d_layout, none, grid->name());
  FieldIdentifier nc_fid("nc", scalar2d_layout, 1 / kg, grid->name());
  FieldIdentifier ni_fid("ni", scalar2d_layout, 1 / kg, grid->name());

  Field tm(tm_fid);
  tm.allocate_view();
  tm.get_header().get_tracking().update_time_stamp(t0);
  Field pd(pd_fid);
  pd.allocate_view();
  pd.get_header().get_tracking().update_time_stamp(t0);
  Field pm(pm_fid);
  pm.allocate_view();
  pm.get_header().get_tracking().update_time_stamp(t0);
  Field qv(qv_fid);
  qv.allocate_view();
  qv.get_header().get_tracking().update_time_stamp(t0);
  Field qc(qc_fid);
  qc.allocate_view();
  qc.get_header().get_tracking().update_time_stamp(t0);
  Field qi(qi_fid);
  qi.allocate_view();
  qi.get_header().get_tracking().update_time_stamp(t0);
  Field ec(ec_fid);
  ec.allocate_view();
  ec.get_header().get_tracking().update_time_stamp(t0);
  Field ei(ei_fid);
  ei.allocate_view();
  ei.get_header().get_tracking().update_time_stamp(t0);
  Field cd(cd_fid);
  cd.allocate_view();
  cd.get_header().get_tracking().update_time_stamp(t0);
  Field nc(nc_fid);
  nc.allocate_view();
  nc.get_header().get_tracking().update_time_stamp(t0);
  Field ni(ni_fid);
  ni.allocate_view();
  ni.get_header().get_tracking().update_time_stamp(t0);

  const std::map<std::string,Field> fields = {
    {"T_mid",tm}, {"pseudo_density",pd}, {"p_mid",pm}, {"qv",qv}, {"qc",qc},
    {"qi",qi}, {"eff_radius_qc",ec}, {"eff_radius_qi",ei}, {"cldfrac_tot",cd},
    {"nc",nc}, {"ni",ni}
  };
  const std::string nl = "nlevs=" + std::to_string(nlevs);

  // Random number generator seed
  int seed = get_random_test_seed();

  // Construct the Diagnostics
  auto &diag_factory = DiagnosticFactory::instance();
  register_diagnostics();

  ekat::ParameterList params;

  REQUIRE_THROWS(
      diag_factory.create("AeroComCld", comm, params, grid));  // No 'aero_com_cld_kind'
  params.set<std::string>("aero_com_cld_kind", "Foo");
  REQUIRE_THROWS(diag_factory.create("AeroComCld", comm,
                                     params, grid));  // Invalid 'aero_com_cld_kind'

  constexpr int ntests = 3;
  for(int itest = 0; itest < ntests; ++itest) {
    // Randomize everything to add ensure resiliency
    randomize_uniform(tm, seed++, 0, 0.05);
    randomize_uniform(pd, seed++, 0, 0.05);
    randomize_uniform(pm, seed++, 0, 0.05);
    randomize_uniform(qv, seed++, 0, 0.05);
    randomize_uniform(qc, seed++, 0, 0.05);
    randomize_uniform(qi, seed++, 0, 0.05);
    randomize_uniform(ec, seed++, 0, 0.05);
    randomize_uniform(ei, seed++, 0, 0.05);
    randomize_uniform(cd, seed++, 0, 0.05);
    randomize_uniform(nc, seed++, 0, 0.05);
    randomize_uniform(ni, seed++, 0, 0.05);

    // Create and set up the diagnostic
    params.set<std::string>("aero_com_cld_kind", "Top");
    auto diag = diag_factory.create("AeroComCld", comm, params, grid);

    diag->set_input_field(tm);
    diag->set_input_field(pd);
    diag->set_input_field(pm);
    diag->set_input_field(qv);
    diag->set_input_field(qc);
    diag->set_input_field(qi);
    diag->set_input_field(ec);
    diag->set_input_field(ei);
    diag->set_input_field(cd);
    diag->set_input_field(nc);
    diag->set_input_field(ni);

    diag->initialize();

    // Case 1: if the cloud fraction is zero, everything is zero
    cd.deep_copy(0.0);
    diag->compute(t0);
    for(const auto& q : aerocom_cld_quantities()) {
      REQUIRE(value(diag, q.name) == Real(0.0));
    }

    // Case 2: if the cloud fraction is one, everything takes 1 * its value
    // Take a moment to set "sensible" for other things...
    cd.deep_copy(1.0);
    tm.deep_copy(300.0);
    pd.deep_copy(10.0);
    pm.deep_copy(100.0);
    qv.deep_copy(1.0);
    qc.deep_copy(1.0);
    qi.deep_copy(1.0);
    ec.deep_copy(10.0);
    ei.deep_copy(10.0);
    nc.deep_copy(5.0);
    ni.deep_copy(1.0);
    // Change one input timestamp, to prevent early return and trigger diag recalculation
    t0 += 1;
    cd.get_header().get_tracking().update_time_stamp(t0);
    diag->compute(t0);
    for(int icol = 0; icol < grid->get_num_local_dofs(); ++icol) {
      REQUIRE(value(diag, "T_mid", icol) == Real(300.0));
      REQUIRE(value(diag, "p_mid", icol) == Real(100.0));
      REQUIRE(value(diag, "cldfrac_ice", icol) == Real(0.5));
      REQUIRE(value(diag, "cldfrac_liq", icol) == Real(0.5));
      REQUIRE(value(diag, "cdnc", icol) > Real(0.0));
      REQUIRE(value(diag, "eff_radius_qc", icol) > Real(0.0));
      REQUIRE(value(diag, "eff_radius_qi", icol) > Real(0.0));
      REQUIRE(value(diag, "cldfrac_tot", icol) == Real(1.0));
      REQUIRE(value(diag, "nc", icol) == Real(2.5));
      REQUIRE(value(diag, "ni", icol) == Real(0.5));
    }
    check_against_reference(diag,fields,"Top","case 2, " + nl);

    // Case 3: test the max overlap (if contiguous cloudy layers, then max)
    auto cd_v  = cd.get_view<Real **, Host>();
    Kokkos::deep_copy(cd_v,0);
    cd_v(0, 1) = 0.5;
    cd_v(0, 2) = 0.7;  // ------> max!
    cd_v(0, 3) = 0.3;
    cd_v(0, 4) = 0.2;
    cd.sync_to_dev();
    // Change one input timestamp, to prevent early return and trigger diag recalculation
    t0 += 1;
    cd.get_header().get_tracking().update_time_stamp(t0);
    diag->compute(t0);
    REQUIRE(value(diag, "cldfrac_tot") == Real(0.7));
    check_against_reference(diag,fields,"Top","case 3, " + nl);

    // Case 3xtra: test max overlap again
    // This case should produce >0.7 due to slight enhancement in the presence
    // of a local minimum (0.1 is the local minimum between 0.2 and 0.4)
    cd_v(0, 5) = 0.1;
    cd_v(0, 6) = 0.4;
    cd_v(0, 7) = 0.2;
    cd.sync_to_dev();
    // Change one input timestamp, to prevent early return and trigger diag recalculation
    t0 += 1;
    cd.get_header().get_tracking().update_time_stamp(t0);
    diag->compute(t0);
    REQUIRE(value(diag, "cldfrac_tot") > Real(0.7));
    check_against_reference(diag,fields,"Top","case 3xtra, " + nl);

    // Case 4: test random overlap
    // If non-contiguous cloudy layers, then random
    cd_v(0, 6) = 0.0;
    cd_v(0, 7) = 0.1;
    cd.sync_to_dev();
    // Change one input timestamp, to prevent early return and trigger diag recalculation
    t0 += 1;
    cd.get_header().get_tracking().update_time_stamp(t0);
    diag->compute(t0);
    REQUIRE(value(diag, "cldfrac_tot") > Real(0.7));  // must be larger than the max!
    check_against_reference(diag,fields,"Top","case 4, " + nl);

    // Case 5a: test independence of ice and liq fractions
    cd_v(0, 3) = 1.0;
    cd_v(0, 7) = 1.0;
    cd_v(0, 8) = 0.2;
    qc.deep_copy(1.0);
    qi.deep_copy(0.0);  // zero ice!
    cd.sync_to_dev();
    // Change one input timestamp, to prevent early return and trigger diag recalculation
    t0 += 1;
    cd.get_header().get_tracking().update_time_stamp(t0);
    diag->compute(t0);
    REQUIRE(value(diag, "cldfrac_tot") == Real(1.0));
    REQUIRE(value(diag, "cldfrac_liq") == Real(1.0));
    REQUIRE(value(diag, "cldfrac_ice") == Real(0.0));  // zero ice!
    REQUIRE(value(diag, "ni") == Real(0.0));  // zero ice!
    check_against_reference(diag,fields,"Top","case 5a, " + nl);

    // Case 5b: test independence of ice and liq fractions
    qc.deep_copy(0.0);  // zero liq!
    qi.deep_copy(1.0);
    // Change one input timestamp, to prevent early return and trigger diag recalculation
    t0 += 1;
    cd.get_header().get_tracking().update_time_stamp(t0);
    diag->compute(t0);
    REQUIRE(value(diag, "cldfrac_tot") == Real(1.0));
    REQUIRE(value(diag, "cldfrac_liq") == Real(0.0));  // zero liq!
    REQUIRE(value(diag, "cldfrac_ice") == Real(1.0));
    REQUIRE(value(diag, "cdnc") == Real(0.0));  // zero liq!
    REQUIRE(value(diag, "nc") == Real(0.0));  // zero liq!
    check_against_reference(diag,fields,"Top","case 5b, " + nl);

    // Case 6: test independence of ice and liquid fractions
    // There is NOT complete independence...
    // Essentially, higher ice clouds mask lower liquid clouds
    // This can be problematic if the ice clouds are thin...
    // We will revisit and validate this assumption later
    auto qc_v = qc.get_view<Real **, Host>();
    auto qi_v = qi.get_view<Real **, Host>();
    Kokkos::deep_copy(cd_v,0);
    cd_v(0, 1) = 0.5;  // ice
    cd_v(0, 2) = 0.7;  // ice ------> max!
    cd_v(0, 3) = 0.3;  // ice
    // note cd_v(0, 4) is 0.0
    cd_v(0, 5) = 0.2;  // liq
    cd_v(0, 6) = 0.5;  // liq ------> not max!
    cd_v(0, 7) = 0.1;  // liq
    // note cd_v(0, 8) is 0.0
    Kokkos::deep_copy(qi_v,0);
    qi_v(0, 1) = 100;
    qi_v(0, 2) = 200;
    qi_v(0, 3) = 50;
    // note qi_v(0, 4) = 0.0
    Kokkos::deep_copy(qc_v,0);
    // note qc_v(0, 4) = 0.0
    qc_v(0, 5) = 20;
    qc_v(0, 6) = 50;
    qc_v(0, 7) = 10;
    cd.sync_to_dev();
    qi.sync_to_dev();
    qc.sync_to_dev();
    // Change one input timestamp, to prevent early return and trigger diag recalculation
    t0 += 1;
    cd.get_header().get_tracking().update_time_stamp(t0);
    diag->compute(t0);
    REQUIRE(value(diag, "cldfrac_tot") > Real(0.7));   // unaffected (see test case 4)
    REQUIRE(value(diag, "cldfrac_liq") < Real(0.5));   // not max!
    REQUIRE(value(diag, "cldfrac_ice") == Real(0.7));  // max!
    check_against_reference(diag,fields,"Top","case 6, " + nl);

    // Case 7: a single cloudy layer is both the cloud top and the cloud bottom
    params.set<std::string>("aero_com_cld_kind", "Bot");
    auto diag_bot = diag_factory.create("AeroComCld", comm, params, grid);
    for (const auto& it : fields) {
      diag_bot->set_input_field(it.second);
    }
    diag_bot->initialize();
    Kokkos::deep_copy(cd_v,0);
    cd_v(0, nlevs/2) = 0.5;
    cd.sync_to_dev();
    qc.deep_copy(1.0);
    qi.deep_copy(3.0);
    // Change one input timestamp, to prevent early return and trigger diag recalculation
    t0 += 1;
    cd.get_header().get_tracking().update_time_stamp(t0);
    diag->compute(t0);
    diag_bot->compute(t0);
    REQUIRE(value(diag, "T_mid") == Real(150.0));
    REQUIRE(value(diag, "cldfrac_liq") == Real(0.125));
    REQUIRE(value(diag, "cldfrac_tot") == Real(0.5));
    for(const auto& q : aerocom_cld_quantities()) {
      REQUIRE(value(diag_bot, q.name) == value(diag, q.name));
    }
    // An output with a weight is a sum weighted by the cloud fraction of one
    // phase, or of both: dividing by that cloud fraction gives the in-cloud
    // value back. Here the liquid is 1/4 of the cloud, so dividing by the wrong
    // cloud fraction gives a different result.
    {
      using PF = PhysicsFunctions<HostDevice>;
      using physconst = physics::Constants<Real>;
      const Real dz = PF::calculate_dz(Real(10.0), Real(100.0), Real(300.0), Real(1.0));
      const std::map<std::string,Real> in_cloud = {
        {"T_mid", 300.0}, {"p_mid", 100.0}, {"eff_radius_qc", 10.0},
        {"eff_radius_qi", 10.0}, {"nc", 5.0}, {"ni", 1.0},
        {"cdnc", 5.0 * 10.0 / dz / physconst::gravit.value / 0.5}
      };
      for(const auto& q : aerocom_cld_quantities()) {
        if(q.weight.empty()) {
          continue;
        }
        INFO("output: " << q.name << ", weight: " << q.weight);
        REQUIRE(value(diag, q.name) / value(diag, q.weight) ==
                Approx(in_cloud.at(q.name)));
      }
    }
    check_against_reference(diag,fields,"Top","case 7, " + nl);
    check_against_reference(diag_bot,fields,"Bot","case 7, " + nl);
  }
}

} // anonymous namespace

TEST_CASE("aerocom_cld_outputs") {
  using namespace ekat::units;
  using namespace ekat::prefixes;

  ekat::Comm comm(MPI_COMM_WORLD);
  register_diagnostics();

  auto grid = create_point_grid("physics", 2*comm.size(), 9, comm);

  // The units of each output, written out here rather than taken from
  // aerocom_cld_quantities(), so that a change there is caught
  const std::vector<std::pair<std::string,Units>> expected = {
    {"T_mid", K}, {"p_mid", Pa}, {"cldfrac_ice", none}, {"cldfrac_liq", none},
    {"cdnc", 1/(m*m*m)}, {"eff_radius_qc", micro*m}, {"eff_radius_qi", micro*m},
    {"cldfrac_tot", none}, {"nc", 1/kg}, {"ni", 1/kg}
  };

  for (const std::string topbot : {"Top","Bot"}) {
    ekat::ParameterList params;
    params.set<std::string>("aero_com_cld_kind", topbot);
    auto diag = DiagnosticFactory::instance().create("AeroComCld", comm, params, grid);

    // All outputs are known right after construction, in order
    const auto& outs = diag->get_outputs();
    REQUIRE (outs.size()==expected.size());
    for (size_t i=0; i<expected.size(); ++i) {
      const auto& fid = outs[i].get_header().get_identifier();
      REQUIRE (fid.name()=="AeroComCld" + topbot + "_" + expected[i].first);
      REQUIRE (fid.get_units()==expected[i].second);
      REQUIRE (fid.get_layout()==grid->get_2d_scalar_layout());
    }

    // A diag with several outputs has no single output
    REQUIRE_THROWS (diag->get());

    // The long_name of a weighted output names the output to divide by, which
    // must be an output of the same diag
    using stratt_t = std::map<std::string,std::string>;
    for (const auto& q : aerocom_cld_quantities()) {
      if (q.weight.empty()) {
        continue;
      }
      const auto f = diag->get(aerocom_cld_output_name(topbot,q.name));
      const auto& atts = f.get_header().get_extra_data<stratt_t>("io: string attributes");
      const auto weight = aerocom_cld_output_name(topbot,q.weight);
      REQUIRE_NOTHROW (diag->get(weight));
      REQUIRE (atts.at("long_name").find(weight)!=std::string::npos);
    }
  }
}

TEST_CASE("aerocom_cld") {
  // One level count below a GPU warp, and two above it, so that on GPU the team
  // working on a column spans several warps
  for (const int nlevs : {9, 72, 128}) {
    hand_cases(nlevs);
  }
}

TEST_CASE("aerocom_cld_realistic") {
  ekat::Comm comm(MPI_COMM_WORLD);
  util::TimeStamp t0({2024, 1, 1}, {0, 0, 0});

  register_diagnostics();

  int seed = get_random_test_seed();

  // Enough columns to fill a GPU: with only a few, the threads working on one
  // column run in near lockstep, and a race between them can go unseen
  const int ncols = 4096;
  for (const int nlevs : {9, 72, 128}) {
    const std::string nl = "nlevs=" + std::to_string(nlevs);
    auto grid = create_point_grid("physics", ncols*comm.size(), nlevs, comm);
    auto fields = create_inputs(grid,t0);
    for (const std::string topbot : {"Top","Bot"}) {
      // A new diag, so that this is its first compute
      set_realistic_inputs(fields,seed);
      auto diag = create_diag(topbot,fields,grid);
      auto t = t0 + 1;
      diag->compute(t);
      check_against_reference(diag,fields,topbot,"first compute, " + nl);

      // Same inputs, new time stamp: not a single bit may change
      std::vector<Field> first;
      for (const auto& f : diag->get_outputs()) {
        first.push_back(f.clone(CloneFlags::CopyData));
        first.back().sync_to_host();
      }
      t += 1;
      diag->compute(t);
      int ndiff = 0;
      for (size_t i=0; i<first.size(); ++i) {
        auto second = diag->get_outputs()[i];
        second.sync_to_host();
        const auto v1 = first[i].get_view<const Real*,Host>();
        const auto v2 = second.get_view<const Real*,Host>();
        for (int icol=0; icol<static_cast<int>(v1.extent(0)); ++icol) {
          ndiff += v1(icol)!=v2(icol);
        }
      }
      INFO ("AeroComCld" + topbot + ", " + nl + ": " + std::to_string(ndiff) +
            " values changed between two computes on the same inputs");
      REQUIRE (ndiff==0);

      // New inputs, same diag
      set_realistic_inputs(fields,seed);
      for (auto& it : fields) {
        it.second.get_header().get_tracking().update_time_stamp(t);
      }
      t += 1;
      diag->compute(t);
      check_against_reference(diag,fields,topbot,"new inputs, " + nl);
    }
  }
}

}  // namespace scream
