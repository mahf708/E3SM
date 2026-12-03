#include "external_aerosol_process.hpp"
#include <pybind11/stl.h>
#include <set>
#include "share/physics/physics_constants.hpp"
#include "share/atm_process/atmosphere_process_pyhelpers.hpp"
#include "share/field/field_pyutils.hpp"
#include <ekat_fpe.hpp>
#include "share/property_checks/field_within_interval_check.hpp"

namespace scream
{

namespace {
// Python libraries raise floating point flags in normal operation, so debug
// builds must not trap while the provider runs (as PySession::safe_import does)
struct NoFpeTraps {
  NoFpeTraps () : saved(ekat::get_enabled_fpes()) { ekat::disable_all_fpes(); }
  ~NoFpeTraps () { ekat::enable_fpes(saved); }
  const int saved;
};
} // namespace

void
ExternalAerosolProcess::create_requests()
{
  using namespace ekat::units;
  using namespace ShortFieldTagsNames;
  const auto grid   = m_grids_manager->get_grid("physics");
  const auto &gn    = grid->name();
  const auto scalar = grid->get_3d_scalar_layout(LEV);
  const auto sw     = grid->get_3d_vector_layout(LEV, 14, "swband");
  const auto lw     = grid->get_3d_vector_layout(LEV, 16, "lwband");
  constexpr int ps  = SCREAM_PACK_SIZE;
  auto feedback     = [&](const std::string &field, const FieldLayout &layout, const Units &unit) {
    if (m_params.get<bool>("observe_feedback",false))
      add_field<Required>(field, layout, unit, gn, ps);
    else
      add_field<Computed>(field, layout, unit, gn, ps);
  };
  feedback("nccn", scalar, 1 / kg);
  feedback("aero_tau_sw", sw, none);
  feedback("aero_ssa_sw", sw, none);
  feedback("aero_g_sw", sw, none);
  feedback("aero_tau_lw", lw, none);
  const bool water = m_params.get<bool>("water_heat_exchange",false);
  const bool device = m_params.get<bool>("device_views",false);
  EKAT_REQUIRE_MSG(!device || (!water && !m_params.get<bool>("read_tracers",false)),
                   "Tracer catalog and water/heat exchange require host views.");
  if (m_params.get<bool>("winds",false))
    add_field<Required>("horiz_winds", grid->get_3d_vector_layout(LEV,2), m/s, gn, ps);
  if (water || m_params.get<bool>("thermodynamics",false)) {
    for (const auto p : {"p_mid","pseudo_density","pseudo_density_dry"})
      add_field<Required>(p,scalar,Pa,gn,ps);
    if (water) {
      add_field<Updated>("T_mid",scalar,K,gn,ps);
      add_field<Updated>("qv",scalar,kg/kg,gn,ps);
    } else {
      add_field<Required>("T_mid",scalar,K,gn,ps);
      add_field<Required>("qv",scalar,kg/kg,gn,ps);
    }
  }
  if (m_params.get<bool>("pressure_motion",false)) {
    add_field<Required>("p_int",grid->get_3d_scalar_layout(ILEV),Pa,gn,ps);
    add_field<Required>("omega",scalar,Pa/s,gn,ps);
  }
  if (m_params.get<bool>("vertical_mixing",false)) {
    add_field<Required>("eddy_diff_heat",scalar,pow(m,2)/s,gn,ps);
    add_field<Required>("shoc_mix_dz",scalar,m,gn,ps);
  }
  // In-cloud processes in the provider need the liquid cloud fraction from SHOC
  if (m_params.get<bool>("cloud_fraction",false))
    add_field<Required>("cldfrac_liq",scalar,none,gn,ps);
  if (m_params.get<bool>("read_tracers",false))
    add_group<Required>("tracers",gn);
  using Names = std::vector<std::string>;
  const auto mixing = m_params.get<bool>("turbulent_carriers",true)
                      ? TracerAdvection::DynamicsAndTurbulence : TracerAdvection::DynamicsOnly;
  std::set<std::string> names;
  for (const std::string role : {"number_tracers","mass_tracers","number_diagnostics","mass_diagnostics"}) {
    const auto unit = role.find("number") == 0 ? 1/kg : kg/kg;
    for (const auto& field : m_params.get<Names>(role,{})) {
      EKAT_REQUIRE_MSG(field != "qv" && field != "T_mid" && names.insert(field).second,
                       "Duplicate or reserved external aerosol field: " + field);
      if (role == "number_tracers" || role == "mass_tracers")
        add_tracer<Updated>(field,grid,unit,ps,mixing);
      else
        add_field<Computed>(field,scalar,unit,gn,ps);
    }
  }
}

void ExternalAerosolProcess::initialize_impl(RunType run_type) {
  NoFpeTraps no_traps;
  using PC = physics::Constants<Real>;
  EKAT_REQUIRE_MSG(has_py_module(), "external_aerosol requires py_module_name");
  const auto grid = m_grids_manager->get_grid("physics");
  pybind11::dict context, options;
  auto gids = grid->get_dofs_gids();
  gids.sync_to_host();
  context["gids"] = create_py_field<Host>(gids);
  for (const char* key : {"lon","lat"}) {
    auto coord = grid->get_geometry_data(key);
    coord.sync_to_host();
    context[key] = create_py_field<Host>(coord);
  }
  context["rank"] = m_comm.rank();
  context["communicator"] = MPI_Comm_c2f(m_comm.mpi_comm());
  context["latent_heat"] = PC::LatVap.value;
  context["cp"] = PC::Cpair.value;
  if (m_params.get<bool>("water_heat_exchange",false))
    context["cell_area_m2"] = m_params.get<double>("plane_cell_area_m2");
  if (m_params.get<bool>("device_views",false)) {
#ifdef KOKKOS_ENABLE_CUDA
    context["device"] = Kokkos::Cuda().cuda_device();
#else
    EKAT_ERROR_MSG("Device views require the CUDA backend.");
#endif
  }
  const auto& settings = m_params.sublist("provider_options");
  for (const auto& key : settings.param_names()) {
    const auto k = pybind11::str(key);
    if (settings.isType<std::string>(key)) options[k] = settings.get<std::string>(key);
    else if (settings.isType<int>(key)) options[k] = settings.get<int>(key);
    else if (settings.isType<double>(key)) options[k] = settings.get<double>(key);
    else if (settings.isType<bool>(key)) options[k] = settings.get<bool>(key);
    else EKAT_ERROR_MSG("Expected a scalar provider option: " + key);
  }
  EKAT_REQUIRE_MSG(settings.sublist_names().empty(), "Expected flat provider options.");
  const auto& module = std::any_cast<const pybind11::module_&>(m_py_module);
  exchange = module.attr("create_provider")(context,options);

  // Same checks SPA does on the fields read by P3 and RRTMGP
  if (not m_params.get<bool>("observe_feedback",false)) {
    using FWI = FieldWithinIntervalCheck;
    add_postcondition_check<FWI>(get_field_out("nccn"),grid,0.0,1e11,false);
    add_postcondition_check<FWI>(get_field_out("aero_g_sw"),grid,0.0,1.0,false);
    add_postcondition_check<FWI>(get_field_out("aero_ssa_sw"),grid,0.0,1.0,false);
    add_postcondition_check<FWI>(get_field_out("aero_tau_sw"),grid,0.0,10.0,false);
    add_postcondition_check<FWI>(get_field_out("aero_tau_lw"),grid,0.0,10.0,false);
  }

  if (run_type == RunType::Restart && m_params.get<bool>("restore_state",false))
    std::any_cast<const pybind11::object&>(exchange).attr("restore")(start_of_step_ts().to_string());
}

void ExternalAerosolProcess::run_impl(double dt) {
  NoFpeTraps no_traps;
  pybind11::dict fields;
  if (m_params.get<bool>("device_views",false)) {
    Kokkos::fence();
    for (const auto& field : get_fields_in())
      fields[pybind11::str(field.name())] = get_py_field_dev(field.name());
    for (const auto& field : get_fields_out())
      fields[pybind11::str(field.name())] = get_py_field_dev(field.name());
    std::any_cast<const pybind11::object&>(exchange).attr("step")(end_of_step_ts().to_string(),dt,fields);
    return;
  }
  for (const auto& field : get_fields_in()) {
    field.sync_to_host();
    auto view = get_py_field_host(field.name()).attr("view")();
    view.attr("setflags")(false);
    fields[pybind11::str(field.name())] = view;
  }
  for (const auto& field : get_fields_out())
    fields[pybind11::str(field.name())] = get_py_field_host(field.name());
  if (m_params.get<bool>("read_tracers",false)) {
    // Group members can be strided subfields. Expose read-only local views.
    pybind11::dict catalog;
    for (const auto& entry : get_group_in("tracers").individual_fields()) {
      const auto& f = entry.second;
      const auto& fid = f.get_header().get_identifier();
      f.sync_to_host();
      auto values = create_py_field<Host>(f);
      values.attr("setflags")(false);
      catalog[pybind11::str(entry.first)] = pybind11::make_tuple(values,
          fid.get_units().to_string(), fid.get_grid_name(),
          f.get_header().get_tracking().get_time_stamp().to_string());
    }
    fields["transported_species"] = catalog;
  }
  const bool water = m_params.get<bool>("water_heat_exchange",false);
  if (water) {
    for (const char* key : {"qv","T_mid"}) {
      auto view = fields[key].attr("view")();
      view.attr("setflags")(false);
      fields[key] = view;
    }
  }
  auto result = std::any_cast<const pybind11::object&>(exchange).attr("step")(end_of_step_ts().to_string(),dt,fields);
  if (water) {
    using PC = physics::Constants<Real>;
    const auto transfer = result.cast<pybind11::tuple>();
    const auto mass = transfer[0].cast<pybind11::array_t<Real>>();
    const auto heat = transfer[1].cast<pybind11::array_t<Real>>();
    auto q = get_field_out("qv").get_view<Real**,Host>();
    auto t = get_field_out("T_mid").get_view<Real**,Host>();
    const auto dp = get_field_in("pseudo_density").get_view<const Real**,Host>();
    const auto area = m_params.get<double>("plane_cell_area_m2");
    const int nlev = m_grids_manager->get_grid("physics")->get_num_vertical_levels();
    for (const auto& a : {mass,heat})
      EKAT_REQUIRE_MSG(a.ndim()==2 && a.shape(0)==static_cast<int>(q.extent(0)) &&
                       a.shape(1)==nlev, "Wrong cell transfer shape");
    auto dm = mass.unchecked<2>();
    auto dh = heat.unchecked<2>();
    // Check both updates everywhere before applying either locally.
    for (size_t i=0; i<q.extent(0); ++i) for (int k=0; k<nlev; ++k) {
      const Real air = dp(i,k) * area / PC::gravit.value;
      const Real qnew = q(i,k) - dm(i,k)/air;
      const Real tnew = t(i,k) + dh(i,k)/(air*PC::Cpair.value);
      EKAT_REQUIRE_MSG(air>0 && std::isfinite(qnew) && qnew>=0 && qnew<=1 &&
                       std::isfinite(tnew) && tnew>0, "Invalid atmospheric water/heat transfer");
    }
    for (size_t i=0; i<q.extent(0); ++i) for (int k=0; k<nlev; ++k) {
      const Real air = dp(i,k) * area / PC::gravit.value;
      q(i,k) -= dm(i,k)/air;
      t(i,k) += dh(i,k)/(air*PC::Cpair.value);
    }
  }
  for (const auto& field : get_fields_out()) field.sync_to_dev();
}

} // namespace scream
