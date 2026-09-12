/**
 * @file ocn.cpp
 * @brief Implementation of EmulatorOcn.
 */

#include "ocn.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "channel_registry.hpp"
#include "create_inference_backend.hpp"
#include "inference_context.hpp"
#include "samudra_channels.hpp"
#ifdef EMULATOR_ENABLE_NETCDF
#include "netcdf_state_source.hpp"
#endif

namespace emulator {

// ------------------------------------------------------------- config ------

namespace {

std::string strip(const std::string &s) {
  const auto b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) {
    return "";
  }
  const auto e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

std::string unquote(const std::string &s) {
  if (s.size() >= 2 && (s.front() == '\'' || s.front() == '"') &&
      s.back() == s.front()) {
    return s.substr(1, s.size() - 2);
  }
  return s;
}

bool to_bool(const std::string &v, const std::string &key) {
  const std::string s = v;
  if (s == "true" || s == ".true." || s == "1" || s == "T" || s == "yes") {
    return true;
  }
  if (s == "false" || s == ".false." || s == "0" || s == "F" || s == "no") {
    return false;
  }
  throw std::runtime_error("OceanConfig: '" + key + "' is not a boolean: '" +
                           v + "'");
}

} // namespace

OceanConfig OceanConfig::from_file(const std::string &path) {
  OceanConfig cfg;
  std::ifstream in(path);
  if (!in) {
    // A missing file is defaults, which is what a unit test and a first run
    // both want.  A file that exists and is malformed is an error.
    return cfg;
  }
  std::string line;
  while (std::getline(in, line)) {
    const auto cut = line.find_first_of("#!");
    if (cut != std::string::npos) {
      line = line.substr(0, cut);
    }
    const auto sep = line.find(':');
    if (sep == std::string::npos) {
      continue;
    }
    const std::string key = strip(line.substr(0, sep));
    const std::string value = unquote(strip(line.substr(sep + 1)));
    if (key.empty() || value.empty()) {
      continue;
    }

    if (key == "emulator") {
      cfg.emulator = value;
    } else if (key == "forcing_source") {
      cfg.forcing_source = value;
    } else if (key == "precip_scale") {
      cfg.precip_scale = std::stod(value);
    } else if (key == "interpolate_state") {
      cfg.interpolate_state = to_bool(value, key);
    } else if (key == "ic_file") {
      cfg.ic_file = value;
    } else if (key == "verbose") {
      cfg.verbose = to_bool(value, key);
    } else if (key == "compare_forcing_paths") {
      cfg.compare_forcing_paths = to_bool(value, key);
    }
    // Anything else -- notably every inference.* key -- belongs to somebody
    // else's parser and is deliberately ignored here.
  }
  cfg.validate();
  return cfg;
}

void OceanConfig::validate() const {
  if (forcing_source != "coupler" && forcing_source != "atm_raw") {
    // Validated here rather than where the value is first used, which is on
    // an emulator-step boundary: a typo would otherwise survive
    // initialization, the grid setup and a several-hundred-megabyte model
    // load, and abort five simulated days in.
    throw std::runtime_error("OceanConfig: forcing_source must be 'coupler' "
                             "or 'atm_raw', got '" + forcing_source + "'");
  }
  if (!(precip_scale > 0.0)) {
    throw std::runtime_error("OceanConfig: precip_scale must be positive");
  }
}

// ------------------------------------------------------------ lifecycle ----

EmulatorOcn::EmulatorOcn() : Emulator(EmulatorType::OCN, MPI_COMM_NULL) {
  // Pull in the translation unit that registers the checkpoint tables; a
  // static library would otherwise drop it for want of a referenced symbol.
  ocn::link_samudra_channels();
}

void EmulatorOcn::create_instance(int comm, int comp_id,
                                  const std::string &input_file,
                                  const std::string &log_file, int run_type,
                                  int start_ymd, int start_tod) {
  m_comm = comm;
  m_component_id = comp_id;
  m_input_file = input_file;
  m_log_file = log_file;
  m_run_type = run_type;
  m_ymd = start_ymd;
  m_tod = start_tod;
  m_name = "ocn";

  m_config = OceanConfig::from_file(input_file);
  m_inference_config =
      inference::InferenceConfig::from_file(input_file, "inference.");
  m_inference_config.verbose = m_inference_config.verbose || m_config.verbose;
}

void EmulatorOcn::set_grid_data(const EmulatorGridDesc &grid) {
  m_nx = grid.nx;
  m_ny = grid.ny;
  m_num_local_cols = grid.num_local_cols;
  m_num_global_cols = grid.num_global_cols;

  m_col_gids.assign(grid.col_gids, grid.col_gids + m_num_local_cols);
  m_lat.assign(grid.lat, grid.lat + m_num_local_cols);
  m_lon.assign(grid.lon, grid.lon + m_num_local_cols);
  if (grid.area) {
    m_area.assign(grid.area, grid.area + m_num_local_cols);
  } else {
    m_area.assign(m_num_local_cols, 0.0);
  }

  // The SSH slope needs a latitude per row, not per column.  On the
  // structured grid these emulators use, the columns are laid out
  // longitude-fastest, so row j starts at column j*nx.
  m_row_lat.assign(m_ny, 0.0);
  for (int j = 0; j < m_ny; ++j) {
    const std::size_t k = static_cast<std::size_t>(j) * m_nx;
    if (k < m_lat.size()) {
      m_row_lat[j] = m_lat[k];
    }
  }
}

void EmulatorOcn::init_coupling_indices(
    const std::vector<std::string> &export_fields,
    const std::vector<std::string> &import_fields) {
  m_num_exports = static_cast<int>(export_fields.size());
  m_num_imports = static_cast<int>(import_fields.size());
}

void EmulatorOcn::setup_coupling(const CouplingDesc &cpl) {
  m_import_data = cpl.import_data;
  m_export_data = cpl.export_data;
}

void EmulatorOcn::set_state_source(std::shared_ptr<ocn::OceanStateSource> source) {
  m_state_source = std::move(source);
}

void EmulatorOcn::set_inference_backend(
    std::shared_ptr<inference::InferenceBackend> backend) {
  m_backend = std::move(backend);
}

void EmulatorOcn::get_local_col_gids(int *gids) const {
  std::copy(m_col_gids.begin(), m_col_gids.end(), gids);
}

void EmulatorOcn::get_cols_latlon(double *lat, double *lon) const {
  std::copy(m_lat.begin(), m_lat.end(), lat);
  std::copy(m_lon.begin(), m_lon.end(), lon);
}

void EmulatorOcn::get_cols_area(double *area) const {
  std::copy(m_area.begin(), m_area.end(), area);
}

void EmulatorOcn::init_impl() {
  if (m_nx <= 0 || m_ny <= 0) {
    throw std::runtime_error("EmulatorOcn: set_grid_data() must come before "
                             "initialize()");
  }
  m_config.validate();

  m_table = ChannelRegistry::instance().get(m_config.emulator, "ocn");
  m_clock = EmulatorClock(m_table.model_dt());
  m_state = StateInterpolator(m_table.n_outputs(), npts());
  m_state.set_interpolate(m_config.interpolate_state);
  m_masks = MaskSet(npts());

  m_inputs.assign(static_cast<std::size_t>(m_table.n_tensor_inputs()) * npts(),
                  0.0);
  m_outputs.assign(static_cast<std::size_t>(m_table.n_outputs()) * npts(), 0.0);
  m_blended.assign(m_outputs.size(), 0.0);
  m_forcing.assign(static_cast<std::size_t>(ocn::FORCING_COUNT) * npts(), 0.0);

  m_coupler_forcing = std::make_unique<ocn::CouplerForcingSource>(
      npts(), m_config.precip_scale);
  m_raw_forcing = std::make_unique<ocn::RawAtmForcingSource>(npts());

  load_initial_state();

  m_export = std::make_unique<ocn::OceanSurfaceExport>(m_table, m_nx, m_ny,
                                                       m_row_lat);
  m_surface.resize(npts());

  // The atmosphere's channel is only read, so it is found rather than
  // created: creating it here would let a consumer-only run look like a
  // producer that has published nothing, which is a different thing.
  m_atm_flux = SideChannelRegistry::instance().find(
      side_channels::ATM_OCN_FLUX());
  m_ocn_ice = &SideChannelRegistry::instance().get(
      side_channels::OCN_ATM_ICE(), 2, m_nx, m_ny);
  m_ice_publish.assign(2 * npts(), 0.0);

  // Build the backend last: it is the expensive step, and everything above
  // can fail on a configuration mistake that is cheaper to discover first.
  if (!m_backend) {
    inference::InferenceContext ctx = inference::make_context(m_comm);
    ctx.set_grid(m_nx, m_ny, m_num_global_cols, m_col_gids.data(),
                 m_lat.data(), m_lon.data(), m_num_local_cols);
    m_backend = inference::create_backend(m_inference_config, ctx);
  } else if (!m_backend->is_initialized()) {
    m_backend->initialize();
  }

  // Seed the coupler with the initial state rather than zeros: the driver
  // reads the ocean's export before the first run() call.
  m_state.blend(0.0, m_blended.data());
  m_export->extract(m_blended.data(), m_masks, m_surface);

  if (m_config.verbose) {
    std::cout << "(EmulatorOcn) " << m_table.emulator_name() << ": "
              << m_table.n_inputs() << " input, " << m_table.n_outputs()
              << " output, " << m_table.n_forcing()
              << " next-step forcing channels\n"
              << "(EmulatorOcn) " << m_clock.to_string() << "\n"
              << "(EmulatorOcn) " << m_masks.to_string() << "\n"
              << "(EmulatorOcn) backend " << m_backend->name()
              << ", forcing source " << m_config.forcing_source << std::endl;
  }
}

void EmulatorOcn::load_initial_state() {
  if (!m_state_source && !m_config.ic_file.empty()) {
    // The production path: open the initial condition named in the namelist.
    // Injection still wins, which is what the tests use.
#ifdef EMULATOR_ENABLE_NETCDF
    m_state_source = std::make_shared<ocn::NetcdfStateSource>(
        m_config.ic_file, m_nx, m_ny);
#else
    throw std::runtime_error(
        "EmulatorOcn: ic_file is '" + m_config.ic_file +
        "' but this build has no netCDF reader.  Reconfigure with "
        "-DEMULATOR_ENABLE_NETCDF=ON, or inject a state source.");
#endif
  }
  if (!m_state_source) {
    throw std::runtime_error("EmulatorOcn: no initial condition -- set "
                             "ic_file in the namelist, or call "
                             "set_state_source() before initialize()");
  }

  std::vector<double> field(npts(), 0.0);

  // --- masks -------------------------------------------------------------
  // The ocean mask says where the emulator's state means anything at all;
  // these checkpoints carry NaN over land in their own initial conditions.
  if (m_state_source->read_field("mask_2d", field.data(), npts())) {
    m_masks.set(ocn::OCEAN_MASK_NAME(), field);
  } else if (m_state_source->read_field("LANDFRAC", field.data(), npts())) {
    // Land fraction is the complement, to within the coastline.
    for (auto &v : field) {
      v = v > 0.5 ? 0.0 : 1.0;
    }
    m_masks.set(ocn::OCEAN_MASK_NAME(), field);
  } else {
    throw std::runtime_error(
        "EmulatorOcn: the initial condition (" + m_state_source->description() +
        ") has neither 'mask_2d' nor 'LANDFRAC'; without an ocean mask the "
        "export cannot tell sea from land");
  }

  // The sea-ice channels are masked far more tightly than the ocean in
  // training.  If the file predates that mask, fall back to the ocean mask
  // -- but say so, because it is the difference between an ice-free tropics
  // and 2,000 frozen tropical cells.
  if (m_state_source->read_field("mask_ocean_sea_ice_fraction", field.data(),
                                 npts())) {
    m_masks.set(ocn::SEA_ICE_MASK_NAME(), field);
  } else {
    m_masks.alias(ocn::SEA_ICE_MASK_NAME(), ocn::OCEAN_MASK_NAME());
    std::cout << "(EmulatorOcn) WARNING: " << m_state_source->description()
              << " has no 'mask_ocean_sea_ice_fraction'; bounding the sea ice "
                 "export by the ocean mask instead, which exports ice where "
                 "the emulator was never trained to predict any"
              << std::endl;
  }

  // --- static inputs -----------------------------------------------------
  for (const auto &name : {"LANDFRAC", "sea_surface_fraction"}) {
    const int k = m_table.input_index(name);
    if (k < 0) {
      continue;
    }
    if (!m_state_source->read_field(name, field.data(), npts())) {
      throw std::runtime_error("EmulatorOcn: the initial condition has no '" +
                               std::string(name) +
                               "', which the checkpoint needs as a static "
                               "input");
    }
    std::copy(field.begin(), field.end(),
              m_inputs.begin() + static_cast<std::size_t>(k) * npts());
  }

  // --- the prognostic state ---------------------------------------------
  std::vector<double> state(m_outputs.size(), 0.0);
  std::vector<std::string> missing;
  for (int c = 0; c < m_table.n_outputs(); ++c) {
    const std::string &name = m_table.outputs()[c];
    if (m_state_source->read_field(
            name, state.data() + static_cast<std::size_t>(c) * npts(),
            npts())) {
      continue;
    }
    missing.push_back(name);
  }
  if (!missing.empty()) {
    std::ostringstream os;
    os << "EmulatorOcn: the initial condition (" << m_state_source->description()
       << ") is missing " << missing.size() << " of " << m_table.n_outputs()
       << " prognostic channels, starting with '" << missing.front()
       << "'.  A zero-filled channel is not a cold start, it is an ocean the "
          "network has never seen.";
    throw std::runtime_error(os.str());
  }

  // Both brackets from the initial condition: there is no previous
  // prediction to blend from, so holding it flat for the first interval is
  // the only honest choice.
  m_state.set_both(state.data());
}

void EmulatorOcn::accumulate_coupler_forcing(
    const double *taux, const double *tauy, const double *prec,
    const double *snow, const double *flus, const double *fsus,
    const double *flds, const double *fsds, const double *lhflx,
    const double *shflx) {
  if (!m_coupler_forcing) {
    throw std::runtime_error("EmulatorOcn: forcing accumulated before "
                             "initialize()");
  }
  m_coupler_forcing->accumulate(taux, tauy, prec, snow, flus, fsus, flds, fsds,
                                lhflx, shflx);
}

void EmulatorOcn::accumulate_raw_forcing(const double *channels) {
  if (!m_raw_forcing) {
    throw std::runtime_error("EmulatorOcn: forcing accumulated before "
                             "initialize()");
  }
  m_raw_forcing->accumulate(channels);
}

void EmulatorOcn::set_model_time(int ymd, int tod) {
  m_ymd = ymd;
  m_tod = tod;
}

ocn::ForcingSource &EmulatorOcn::select_forcing_source() {
  const bool want_raw = m_config.forcing_source == "atm_raw";
  if (want_raw && m_raw_forcing->available()) {
    return *m_raw_forcing;
  }
  if (want_raw && !m_warned_no_raw) {
    // Not an error: this is the ordinary answer whenever the atmosphere is
    // EAM or EAMxx rather than an emulator.  Said once, and loudly, because
    // it changes the science and the namelist still says 'atm_raw'.
    std::cout << "(EmulatorOcn) no emulator atmosphere is publishing raw "
                 "forcing channels; forcing this ocean from the coupler's "
                 "merged fields for the rest of the run"
              << std::endl;
    m_warned_no_raw = true;
  }
  return *m_coupler_forcing;
}

void EmulatorOcn::report_forcing_paths() {
  if (!m_config.compare_forcing_paths) {
    return;
  }
  const auto rows =
      ocn::compare_paths(*m_raw_forcing, *m_coupler_forcing, npts());
  if (rows.empty()) {
    return;
  }
  // The only place in a run where the cost of the coupler's flux
  // reconstruction is visible.
  std::cout << "(EmulatorOcn) forcing path comparison (grid mean, emulator "
               "sign convention):\n"
            << "    channel                        atm_raw      coupler"
               "         diff\n";
  for (const auto &r : rows) {
    std::cout << "    " << r.channel
              << std::string(r.channel.size() < 28 ? 28 - r.channel.size() : 1,
                             ' ')
              << r.raw << "  " << r.coupler << "  " << r.diff() << "\n";
  }
  std::cout << std::flush;
}

void EmulatorOcn::assemble_inputs() {
  const std::size_t n = npts();

  // 1. The forcing block, from whichever source is driving this interval.
  ocn::ForcingSource &source = select_forcing_source();
  m_active_source = source.name();
  source.interval_mean(m_forcing.data());

  const auto &forcing_names = ocn::forcing_channel_names();
  for (int c = 0; c < ocn::FORCING_COUNT; ++c) {
    const int k = m_table.input_index(forcing_names[c]);
    if (k < 0) {
      continue;
    }
    std::copy(m_forcing.begin() + static_cast<std::size_t>(c) * n,
              m_forcing.begin() + static_cast<std::size_t>(c + 1) * n,
              m_inputs.begin() + static_cast<std::size_t>(k) * n);
  }

  // 2. The state block: every input whose name also names an output is
  //    carried forward from the previous prediction.  The table derives that
  //    map from the names, so no block offset is written down anywhere.
  const auto &from = m_table.input_from_output();
  const double *upper = m_state.upper();
  for (int k = 0; k < m_table.n_inputs(); ++k) {
    if (from[k] < 0) {
      continue; // a static input or a flux, already filled
    }
    const double *src = upper + static_cast<std::size_t>(from[k]) * n;
    std::copy(src, src + n, m_inputs.begin() + static_cast<std::size_t>(k) * n);
  }

  // 3. The next-step forcing block, appended after the inputs.  The
  //    checkpoint declares these as the fluxes over the interval it is about
  //    to predict; online that interval has not happened, so it gets the one
  //    that just closed -- a five-day persistence assumption, and the only
  //    causal choice available.
  for (int f = 0; f < m_table.n_forcing(); ++f) {
    const int src_k = m_table.input_index(m_table.forcing()[f]);
    const std::size_t dst =
        static_cast<std::size_t>(m_table.n_inputs() + f) * n;
    const std::size_t src = static_cast<std::size_t>(src_k) * n;
    std::copy(m_inputs.begin() + src, m_inputs.begin() + src + n,
              m_inputs.begin() + dst);
  }
}

void EmulatorOcn::advance_emulator() {
  assemble_inputs();

  inference::TensorMap inputs;
  inputs.wrap(m_inference_config.inputs.empty() ? "input"
                                                : m_inference_config.inputs[0],
              static_cast<const double *>(m_inputs.data()),
              {1, m_table.n_tensor_inputs(), m_ny, m_nx});

  inference::TensorMap outputs;
  outputs.wrap(m_inference_config.outputs.empty()
                   ? "output"
                   : m_inference_config.outputs[0],
               m_outputs.data(), {1, m_table.n_outputs(), m_ny, m_nx});

  if (!m_backend->infer(inputs, outputs)) {
    throw std::runtime_error("EmulatorOcn: inference failed at " +
                             std::to_string(m_ymd) + "/" +
                             std::to_string(m_tod));
  }
  ++m_inference_count;

  report_forcing_paths();

  // Roll the brackets: the old upper becomes the lower, the new prediction
  // becomes the upper.
  m_state.advance(m_outputs.data());

  m_clock.begin_interval();
  m_clock.record_advance(m_ymd, m_tod);
  m_coupler_forcing->reset();
  m_raw_forcing->reset();
}

void EmulatorOcn::save_restart(RestartStore &store) const {
  if (!m_coupler_forcing || !m_raw_forcing) {
    throw std::runtime_error("EmulatorOcn: save_restart() before initialize()");
  }
  save_clock(store, "eocn_", m_clock);
  save_interpolator(store, "eocn_state_", m_state);
  save_accumulator(store, "eocn_acc_", m_coupler_forcing->accumulator());
  save_accumulator(store, "eocn_raw_", m_raw_forcing->accumulator());
}

RestartNotes EmulatorOcn::load_restart(RestartStore &store) {
  if (!m_coupler_forcing || !m_raw_forcing) {
    throw std::runtime_error("EmulatorOcn: load_restart() before initialize()");
  }
  RestartNotes notes;
  load_clock(store, "eocn_", m_clock, notes);
  load_interpolator(store, "eocn_state_", m_state, notes);
  load_accumulator(store, "eocn_acc_", m_coupler_forcing->accumulator(),
                   RestartTolerance::REQUIRED, notes);
  // Optional: a restart written before the raw path existed has no such
  // fields, and an empty accumulator is a self-consistent place to start.
  load_accumulator(store, "eocn_raw_", m_raw_forcing->accumulator(),
                   RestartTolerance::OPTIONAL, notes);

  // A restart lands mid-interval, so the coupler needs the surface that
  // belongs to where the clock now is before the next run() call.
  m_state.blend(m_clock.fraction(), m_blended.data());
  m_export->extract(m_blended.data(), m_masks, m_surface);
  return notes;
}

void EmulatorOcn::poll_side_channels() {
  if (!m_atm_flux) {
    // Look again: the atmosphere may have been constructed after this ocean.
    m_atm_flux = SideChannelRegistry::instance().find(
        side_channels::ATM_OCN_FLUX());
  }
  if (!m_atm_flux ||
      !m_atm_flux->available(ocn::FORCING_COUNT, m_nx, m_ny)) {
    return;
  }
  // Accumulate each publication exactly once.  The driver may call run()
  // more than once at one model time, and counting a publication twice
  // would weight that step double in the interval mean.
  if (m_atm_flux->publish_count() == m_last_raw_publication) {
    return;
  }
  std::vector<double> channels(
      static_cast<std::size_t>(ocn::FORCING_COUNT) * npts(), 0.0);
  if (m_atm_flux->read(channels.data(), ocn::FORCING_COUNT, m_nx, m_ny)) {
    m_raw_forcing->accumulate(channels.data());
    m_last_raw_publication = m_atm_flux->publish_count();
  }
}

void EmulatorOcn::publish_side_channels() {
  if (!m_ocn_ice) {
    return;
  }
  const std::size_t n = npts();
  std::copy(m_surface.ifrac.begin(), m_surface.ifrac.end(),
            m_ice_publish.begin());
  std::copy(m_surface.sst.begin(), m_surface.sst.end(),
            m_ice_publish.begin() + n);
  m_ocn_ice->publish(m_ice_publish.data(), 2, m_nx, m_ny);
}

void EmulatorOcn::run_impl(int dt) {
  poll_side_channels();

  const bool interval_closed = m_clock.tick(dt);

  // The driver may call run() more than once at one model time; an emulator
  // that advances twice there is permanently a step ahead of the coupler.
  if (interval_closed && !m_clock.already_advanced_at(m_ymd, m_tod)) {
    advance_emulator();
  }

  m_state.blend(m_clock.fraction(), m_blended.data());
  m_export->extract(m_blended.data(), m_masks, m_surface);

  publish_side_channels();
}

void EmulatorOcn::final_impl() {
  if (m_backend) {
    m_backend->finalize();
    m_backend.reset();
  }
}

void EmulatorOcn::print_extra_info(std::ostream &os) const {
  os << "  emulator      : " << m_table.emulator_name() << "\n"
     << "  channels      : " << m_table.n_inputs() << " in / "
     << m_table.n_outputs() << " out / " << m_table.n_forcing() << " forcing\n"
     << "  emulator dt   : " << m_clock.model_dt() << " s\n"
     << "  forcing source: " << m_config.forcing_source << " (active: "
     << m_active_source << ")\n"
     << "  inferences    : " << m_inference_count << "\n"
     << "  masks         : " << m_masks.to_string() << "\n";
}

} // namespace emulator
