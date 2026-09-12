/**
 * @file emulator.cpp
 * @brief Implementation of the Emulator base class.
 */

#include "emulator.hpp"
#include "include/emulator.hpp"

//#include <memory_resource>
#include <moab/iMOAB.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <iostream>

namespace emulator {

Emulator::Emulator(EmulatorType type, MPI_Comm comm, int id, const std::string &name)
    : m_type(type), m_comm(comm), m_component_id(id), m_moab_app_id(-1), m_name(name), m_initialized(false),
      m_step_count(0) {}

void Emulator::initialize() {
  if (m_initialized) {
    throw std::runtime_error("Emulator already initialized");
  }
  init_impl();
  // The coupler reads the component's exports before its first run, so the
  // initial state has to be in the buffer when initialization returns.
  push_exports();
  m_initialized = true;
}

void Emulator::run(int dt) { run(dt, coupling::ModelTime{}); }

void Emulator::run(int dt, coupling::ModelTime now) {
  if (!m_initialized) {
    throw std::runtime_error("Emulator::run() called before initialize()");
  }
  m_current_time = now;
  pull_imports();
  run_impl(dt);
  push_exports();
  m_current_time = coupling::ModelTime{};
  m_step_count++;
}

void Emulator::set_domain(grid::Domain domain, int nx, int ny,
                          std::size_t num_global) {
  if (is_coupled()) {
    throw std::logic_error(
        "Emulator '" + m_name +
        "': the grid cannot change after setup_coupling(); the coupler's "
        "attribute vectors were sized from the old one.");
  }
  const auto n = domain.size();
  if (domain.global_ids.size() != n || domain.lon.size() != n ||
      domain.area.size() != n || domain.mask.size() != n ||
      domain.frac.size() != n) {
    throw std::invalid_argument("Emulator '" + m_name +
                                "': a domain whose arrays differ in length.");
  }
  if (n > num_global) {
    throw std::invalid_argument(
        "Emulator '" + m_name + "': " + std::to_string(n) +
        " local cells but only " + std::to_string(num_global) + " global.");
  }
  m_domain = std::move(domain);
  m_masks = fields::MaskSet(n);
  m_nx = nx;
  m_ny = ny;
  m_num_global = num_global;
  m_has_domain = true;
}

void Emulator::set_grid_data(const EmulatorGridDesc &grid) {
  if (grid.num_local_cols < 0 || grid.num_global_cols < 0) {
    throw std::invalid_argument("Emulator '" + m_name +
                                "': negative column count in the grid "
                                "descriptor.");
  }
  const auto n = static_cast<std::size_t>(grid.num_local_cols);
  if (n > 0 && (!grid.col_gids || !grid.lat || !grid.lon || !grid.area)) {
    throw std::invalid_argument("Emulator '" + m_name +
                                "': the grid descriptor has columns but a "
                                "null coordinate array.");
  }
  grid::Domain d;
  if (n > 0) {
    d.global_ids.assign(grid.col_gids, grid.col_gids + n);
    d.lat.assign(grid.lat, grid.lat + n);
    d.lon.assign(grid.lon, grid.lon + n);
    d.area.assign(grid.area, grid.area + n);
  }
  d.mask.assign(n, 1.0);
  d.frac.assign(n, 1.0);
  set_domain(std::move(d), grid.nx, grid.ny,
             static_cast<std::size_t>(grid.num_global_cols));
}

int Emulator::get_num_local_cols() const {
  return static_cast<int>(m_domain.size());
}
int Emulator::get_num_global_cols() const {
  return static_cast<int>(m_num_global);
}
int Emulator::get_nx() const { return m_nx; }
int Emulator::get_ny() const { return m_ny; }

void Emulator::get_local_col_gids(int *gids) const {
  std::copy(m_domain.global_ids.begin(), m_domain.global_ids.end(), gids);
}

void Emulator::get_cols_latlon(double *lat, double *lon) const {
  std::copy(m_domain.lat.begin(), m_domain.lat.end(), lat);
  std::copy(m_domain.lon.begin(), m_domain.lon.end(), lon);
}

void Emulator::get_cols_area(double *area) const {
  std::copy(m_domain.area.begin(), m_domain.area.end(), area);
}

void Emulator::get_cols_mask_frac(double *mask, double *frac) const {
  std::copy(m_domain.mask.begin(), m_domain.mask.end(), mask);
  std::copy(m_domain.frac.begin(), m_domain.frac.end(), frac);
}

void Emulator::set_coupler_field_lists(std::string_view import_fields,
                                       std::string_view export_fields) {
  m_import_list = fields::FieldList::parse(import_fields);
  m_export_list = fields::FieldList::parse(export_fields);
  m_have_field_lists = true;
}

void Emulator::setup_coupling(const CouplingDesc &cpl) {
  if (!m_have_field_lists) {
    throw std::logic_error(
        "Emulator '" + m_name +
        "': setup_coupling() before set_coupler_field_lists(). The field "
        "names are what the buffers are bound by.");
  }
  if (cpl.field_size < 0 || cpl.num_imports < 0 || cpl.num_exports < 0) {
    throw std::invalid_argument("Emulator '" + m_name +
                                "': negative size in the coupling descriptor.");
  }
  if (cpl.field_size != get_num_local_cols()) {
    throw std::invalid_argument(
        "Emulator '" + m_name + "': the coupler's attribute vectors have " +
        std::to_string(cpl.field_size) + " points, but this rank owns " +
        std::to_string(get_num_local_cols()) +
        " columns. The gsMap and the component disagree about the "
        "decomposition.");
  }

  // Check both lists against their vectors before building anything.
  const auto npoints = static_cast<std::size_t>(cpl.field_size);
  fields::AttrVectView(cpl.import_data, m_import_list,
                       static_cast<std::size_t>(cpl.num_imports), npoints);
  fields::AttrVectView(cpl.export_data, m_export_list,
                       static_cast<std::size_t>(cpl.num_exports), npoints);

  const auto wanted = coupling_fields();
  fields::FieldSet imports(npoints);
  fields::FieldSet exports(npoints);
  for (const auto &spec : wanted.imports) {
    imports.add(spec.name);
  }
  for (const auto &spec : wanted.exports) {
    exports.add(spec.name);
  }

  m_cpl = cpl;
  m_imports = std::move(imports);
  m_exports = std::move(exports);
  m_import_binding.emplace(fields::CouplerBinding::Direction::Import,
                           m_imports, wanted.imports, m_import_list);
  m_export_binding.emplace(fields::CouplerBinding::Direction::Export,
                           m_exports, wanted.exports, m_export_list,
                           &m_masks);
}

void Emulator::pull_imports() {
  if (!m_import_binding) {
    return;
  }
  const fields::AttrVectView view(
      m_cpl.import_data, m_import_list,
      static_cast<std::size_t>(m_cpl.num_imports),
      static_cast<std::size_t>(m_cpl.field_size));
  m_import_binding->pull(view);
}

void Emulator::push_exports() {
  if (!m_export_binding) {
    return;
  }
  fields::AttrVectView view(m_cpl.export_data, m_export_list,
                            static_cast<std::size_t>(m_cpl.num_exports),
                            static_cast<std::size_t>(m_cpl.field_size));
  m_export_binding->push(view);
}

void Emulator::finalize() {
  if (!m_initialized) {
    return; // Already finalized or never initialized
  }
  final_impl();
  m_initialized = false;
}


static std::string to_string(EmulatorType t) {
  switch (t) {
  case EmulatorType::ATM: return "ATM";
  case EmulatorType::OCN: return "OCN";
  case EmulatorType::ICE: return "ICE";
  case EmulatorType::LND: return "LND";
  default: return "UNKNOWN";
  }
}

void Emulator::print_info(std::ostream& os) const {
  os << "Emulator '" << m_name << "'\n";
  os << "  type          : " << to_string(m_type) << "\n";
  os << "  id            : " << m_component_id << "\n";
  os << "  initialized   : " << std::boolalpha << m_initialized << "\n";
  os << "  step_count    : " << m_step_count << "\n";

  // Grid summary via virtual getters
  int nx    = get_nx();
  int ny    = get_ny();
  int nloc  = get_num_local_cols();
  int nglob = get_num_global_cols();

  os << "  grid          : nx=" << nx
     << " ny=" << ny
     << " num_local_cols=" << nloc
     << " num_global_cols=" << nglob << "\n";

  // Hook for derived classes to print config / component-specific info
  print_extra_info(os);
}

namespace { // stuff for registering with MOAB

// TODO: replace error checking with e.g. EKAT_REQUIRE (throws exception)

void create_global_id_tag(const Emulator &e) {
  int num_local_cols = e.get_num_local_cols();

  int type = 0; // dense, integer
  int stride = 1;
  int index;

  int app_id = e.moab_app_id();
  ErrCode err = iMOAB_DefineTagStorage(&app_id, "GLOBAL_ID", &type, &stride, &index);
  if (err) {
    fprintf(stderr, "Error: failed to define GLOBAL_ID tag in %s model\n", e.name().c_str());
    MPI_Abort(e.comm(), err);
  }

  std::vector<int> gids(num_local_cols);
  e.get_local_col_gids(gids.data());
  int ent_type = 0; // entity type (vertex)
  err = iMOAB_SetIntTagStorage(&app_id, "GLOBAL_ID", &num_local_cols, &ent_type, gids.data());
  if (err) {
    fprintf(stderr, "Error: failed to create GLOBAL_ID tag in %s model\n", e.name().c_str());
    MPI_Abort(e.comm(), err);
  }

  err = iMOAB_ResolveSharedEntities(&app_id, &num_local_cols, gids.data());
  if (err) {
    fprintf(stderr, "Error: failed to resolve shared entities in %s model\n", e.name().c_str());
    MPI_Abort(e.comm(), err);
  }
  err = iMOAB_UpdateMeshInfo(&app_id);
  if (err) {
    fprintf(stderr, "Error: failed to update mesh info in %s model\n", e.name().c_str());
    MPI_Abort(e.comm(), err);
  }
}

void create_seq_flds_dom_fields_tag(const Emulator &e) {
  /* FIXME: currently, components create tags from seq_flds_dom_fields, which we don't have! :-(
  int type = 1; // dense, double
  int size = 1;
  int app_id = e.moab_app_id();
  err = iMOAB_DefineTagStorage(&app_id, "seq_flds_dom_fields", &type, &size, tag_index);
  if (err) {
    fprintf(stderr, "Error: failed to create tags from seq_flds_dom_fields\n");
    MPI_Abort(e.comm(), err);
  }
  */
}

//----------------------------- pardon the mess! -------------------------------------
template <typename T>
ErrCode set_tag_storage(const Emulator &e, const std::string &name, int ent_type,
                        std::vector<T> &data) { return 1; }
template <>
ErrCode set_tag_storage<int>(const Emulator &e, const std::string &name, int ent_type,
                             std::vector<int> &data) {
  int len = data.size();
  int app_id = e.moab_app_id();
  return iMOAB_SetIntTagStorage(&app_id, name.c_str(), &len, &ent_type, data.data());
}
template <>
ErrCode set_tag_storage<double>(const Emulator &e, const std::string &name, int ent_type,
                                std::vector<double> &data) {
  int len = data.size();
  int app_id = e.moab_app_id();
  return iMOAB_SetDoubleTagStorage(&app_id, name.c_str(), &len, &ent_type, data.data());
}
//----------------------------- //////////////// -------------------------------------

template <typename T>
void create_tag(const Emulator &e, const std::string &name, int type, std::vector<T> &data) {
  ErrCode err = set_tag_storage(e, name, type, data); // ^^^^
  if (err) {
    fprintf(stderr, "Error: failed to create %s tag\n", name.c_str());
    MPI_Abort(e.comm(), err);
  }
}

void create_seq_flds_a2x_fields(const Emulator &e) {
  int type = 1; // dense, double
  int stride = 1;  // one value per vertex / entity
  int index;
  int app_id = e.moab_app_id();
  // FIXME: remove quotes around name when we have this data
  ErrCode err = iMOAB_DefineTagStorage(&app_id, "seq_flds_a2x_fields", &type, &stride, &index);
  if (err) {
    fprintf(stderr, "Error: failed to define seq_flds_a2x_fields\n");
    MPI_Abort(e.comm(), err);
  }

  // make sure this is defined too; it could have the same fields, but in different order, or
  // really different fields; need to make sure we have them
  // FIXME: remove quotes around name when we have this data
  err = iMOAB_DefineTagStorage(&app_id, "seq_flds_x2a_fields", &type, &stride, &index);
  if (err) {
    fprintf(stderr, "Error: failed to define seq_flds_x2a_fields\n");
    MPI_Abort(e.comm(), err);
  }
}

void create_moab_vertices(const Emulator & e,
                          const std::vector<double> &lat,
                          const std::vector<double> &lon) {

  int num_local_cols = e.get_num_local_cols();
  std::vector<double> moab_vertex_coords(3 * num_local_cols);
  for (size_t i = 0; i < num_local_cols; ++i) {
    double lat_v = lat[i] * M_PI/180.0;
    double lon_v = lon[i] * M_PI/180.0;
    moab_vertex_coords[3*i]   = std::cos(lat_v) * std::cos(lon_v);
    moab_vertex_coords[3*i+1] = std::cos(lat_v) * std::sin(lon_v);
    moab_vertex_coords[3*i+2] = std::sin(lat_v);
  }

  int dimension = 3;
  int num_coords = dimension * num_local_cols;
  int app_id = e.moab_app_id();;
  ErrCode err = iMOAB_CreateVertices(&app_id, &num_coords, &dimension,
                                     moab_vertex_coords.data());
  if (err) {
    fprintf(stderr, "Error! Couldn't create MOAB vertices in %s model", e.name().c_str());
    MPI_Abort(e.comm(), err);
  }
}

#ifdef MOABDEBUG
void write_mesh(const Emulator &e) {
  std::string filename = e.name() + ".h5m";
  std::string options = "PARALLEL=WRITE_PART";
  ErrCode err = iMOAB_WriteMesh(e.moab_app_id(), filename.c_str(), options.c_str());
  if (err) {
    fpritnf(stderr, "Error: fail to write mesh file %s\n", filename.c_str());
    MPI_Abort(e.comm(), err);
  }
}
#endif

} // anonymous namespace

void Emulator::register_with_moab() {
  ErrCode err;

  err = iMOAB_RegisterApplication(m_name.c_str(), &m_comm,
                                  &m_component_id, &m_moab_app_id);
  if (err) {
    MPI_Abort(m_comm, err);
  }
  int my_rank;
  MPI_Comm_rank(m_comm, &my_rank);
  if (my_rank == 0) {
    printf("Registered MOAB app %d (component ID %d).\n", m_moab_app_id, m_component_id);
  }

  int num_local_cols = get_num_local_cols();
  std::vector<double> data1(num_local_cols), data2(num_local_cols);

  create_global_id_tag(*this); // "GLOBAL_ID"
  create_seq_flds_dom_fields_tag(*this);

  // fetch and store latitudes (data1) and longitudes (data2)
  get_cols_latlon(data1.data(), data2.data());

  create_tag(*this, "lat", 0, data1);
  create_tag(*this, "lon", 0, data2);

  // pause here to create MOAB's vertices
  create_moab_vertices(*this, data1, data2);

  get_cols_area(data1.data());
  create_tag(*this, "area", 0, data1);

  // Mask and frac are both exactly 1
  fill(data1.begin(), data1.end(), 1.0);
  create_tag(*this, "mask", 0, data1);
  create_tag(*this, "frac", 0, data1);

  //!call mct_gGrid_importRAttr(dom_atm,"mask",data1,lsize)
  //!call mct_gGrid_importRAttr(dom_atm,"frac",data1,lsize)

  // Aream is computed by mct, so give invalid initial value
  fill(data1.begin(), data1.end(), -9999.0);
  create_tag(*this, "aream", 0, data1);

#ifdef MOABDEBUG
  write_mesh(e);
#endif

  // FIXME: uncomment this line when we have this data
  //create_seq_flds_a2x_fields(e);
}

} // namespace emulator
