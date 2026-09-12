/**
 * @file netcdf_state_source.cpp
 * @brief Implementation of NetcdfStateSource.
 *
 * Written against the netCDF-C API rather than the C++ bindings
 * (`netcdf_c++4`) on purpose: the C library is what every netCDF install on a
 * DOE machine has, the C++ one is frequently absent or built against a
 * different stdlib ABI, and the surface used here is six functions wide.  It
 * is deliberately *not* SCORPIO: SCORPIO is how E3SM does parallel,
 * decomposed, restart-capable I/O and it is the right answer for the restart
 * writer, but this reads one small global field at a time on one rank during
 * initialization, and building SCORPIO standalone to do that would make the
 * unit-test loop for this class depend on GPTL, MPI-IO and a PIO
 * decomposition.  When the restart writer lands and needs SCORPIO anyway,
 * this class is a hundred and fifty lines to re-point.
 */

#include "netcdf_state_source.hpp"

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include <netcdf.h>

namespace emulator {
namespace ocn {

namespace {

/// Dimension names these files actually use, most likely first.  The
/// SamudrACE-E3SMv3 initial conditions are dimensioned (lat, lon); the rest
/// are here because CF files and regridder output spell the same axes
/// differently and none of the spellings are ambiguous.
const char *const Y_DIM_NAMES[] = {"lat", "latitude", "y",
                                   "nlat", "nj",      "grid_yt"};
const char *const X_DIM_NAMES[] = {"lon", "longitude", "x",
                                   "nlon", "ni",       "grid_xt"};

/// Dimensions a variable may carry *ahead* of (y, x), and only as singletons.
bool is_leading_dim_name(const std::string &name) {
  return name == "time" || name == "sample" || name == "member" ||
         name == "record" || name == "ensemble";
}

/// @brief Throw with the netCDF library's own message, plus our context.
[[noreturn]] void fail(int status, const std::string &context) {
  throw std::runtime_error("NetcdfStateSource: " + context + ": " +
                           nc_strerror(status));
}

void check(int status, const std::string &context) {
  if (status != NC_NOERR) {
    fail(status, context);
  }
}

std::string dim_name(int ncid, int dimid) {
  char buf[NC_MAX_NAME + 1] = {0};
  check(nc_inq_dimname(ncid, dimid, buf), "reading a dimension name");
  return std::string(buf);
}

std::size_t dim_len(int ncid, int dimid) {
  std::size_t len = 0;
  check(nc_inq_dimlen(ncid, dimid, &len), "reading a dimension length");
  return len;
}

/// @brief The netCDF type name, for an error message a reader can act on.
std::string type_name(nc_type t) {
  switch (t) {
  case NC_BYTE:   return "byte";
  case NC_UBYTE:  return "ubyte";
  case NC_CHAR:   return "char";
  case NC_SHORT:  return "short";
  case NC_USHORT: return "ushort";
  case NC_INT:    return "int";
  case NC_UINT:   return "uint";
  case NC_INT64:  return "int64";
  case NC_UINT64: return "uint64";
  case NC_FLOAT:  return "float";
  case NC_DOUBLE: return "double";
  case NC_STRING: return "string";
  default:        return "type " + std::to_string(static_cast<int>(t));
  }
}

} // namespace

NetcdfStateSource::NetcdfStateSource(std::string path, int nx, int ny)
    : m_path(std::move(path)), m_nx(nx), m_ny(ny) {
  if (m_nx <= 0 || m_ny <= 0) {
    throw std::runtime_error("NetcdfStateSource: asked for a " +
                             std::to_string(m_nx) + "x" + std::to_string(m_ny) +
                             " grid, which is not a grid");
  }

  // Eagerly, so a missing or corrupt file is a configuration error and not a
  // surprise eighty read_field calls later.
  const int status = nc_open(m_path.c_str(), NC_NOWRITE, &m_ncid);
  if (status != NC_NOERR) {
    throw std::runtime_error("NetcdfStateSource: cannot open '" + m_path +
                             "': " + nc_strerror(status));
  }
  m_open = true;

  try {
    resolve_grid();
  } catch (...) {
    // Do not leak the descriptor on a grid mismatch: the caller may well go
    // on to open a different file in the same process.
    close();
    throw;
  }
}

NetcdfStateSource::~NetcdfStateSource() { close(); }

void NetcdfStateSource::close() noexcept {
  if (m_open) {
    nc_close(m_ncid);
    m_open = false;
    m_ncid = -1;
  }
}

void NetcdfStateSource::resolve_grid() {
  int ndims = 0;
  check(nc_inq_ndims(m_ncid, &ndims), "reading the dimension count of '" +
                                          m_path + "'");

  // Ask for the ids rather than assuming they are 0..ndims-1: that holds for a
  // classic file but not for a netCDF-4 file with groups.
  std::vector<int> dimids(static_cast<std::size_t>(ndims > 0 ? ndims : 1), 0);
  check(nc_inq_dimids(m_ncid, &ndims, dimids.data(), /*include_parents=*/0),
        "listing the dimensions of '" + m_path + "'");
  dimids.resize(static_cast<std::size_t>(ndims));

  // The file's dimensions, in file order, so a message can quote all of them.
  std::vector<std::pair<std::string, std::size_t>> dims;
  dims.reserve(dimids.size());
  for (const int id : dimids) {
    dims.emplace_back(dim_name(m_ncid, id), dim_len(m_ncid, id));
  }

  auto find_named = [&](const char *const *candidates,
                        std::size_t n_candidates) {
    for (std::size_t c = 0; c < n_candidates; ++c) {
      for (std::size_t d = 0; d < dims.size(); ++d) {
        if (dims[d].first == candidates[c]) {
          return dimids[d];
        }
      }
    }
    return -1;
  };

  m_ydimid = find_named(Y_DIM_NAMES, sizeof(Y_DIM_NAMES) / sizeof(*Y_DIM_NAMES));
  m_xdimid = find_named(X_DIM_NAMES, sizeof(X_DIM_NAMES) / sizeof(*X_DIM_NAMES));

  if (m_ydimid < 0 || m_xdimid < 0) {
    // Nothing recognisable by name.  Fall back to the trailing two dimensions
    // of the first data variable that has at least two -- which is the
    // convention netCDF row-major order enforces anyway -- and then validate
    // them exactly as if they had been named.  Better than refusing to read a
    // file whose axes are called something nobody has thought of yet, and
    // still not a guess about *which* two axes are horizontal.
    m_ydimid = -1;
    m_xdimid = -1;
    int nvars = 0;
    check(nc_inq_nvars(m_ncid, &nvars), "reading the variable count");
    for (int v = 0; v < nvars && m_xdimid < 0; ++v) {
      int vndims = 0;
      check(nc_inq_varndims(m_ncid, v, &vndims), "reading a variable's rank");
      if (vndims < 2) {
        continue;
      }
      std::vector<int> vdims(static_cast<std::size_t>(vndims), 0);
      check(nc_inq_vardimid(m_ncid, v, vdims.data()),
            "reading a variable's dimensions");
      m_ydimid = vdims[static_cast<std::size_t>(vndims) - 2];
      m_xdimid = vdims[static_cast<std::size_t>(vndims) - 1];
    }
  }

  if (m_ydimid < 0 || m_xdimid < 0) {
    std::ostringstream os;
    os << "NetcdfStateSource: cannot identify the horizontal dimensions of '"
       << m_path << "'.  Its dimensions are";
    if (dims.empty()) {
      os << " (none)";
    }
    for (const auto &d : dims) {
      os << " " << d.first << "=" << d.second;
    }
    os << "; expected something like lat/lon, or at least one variable with "
          "two or more dimensions.";
    throw std::runtime_error(os.str());
  }

  m_ydimname = dim_name(m_ncid, m_ydimid);
  m_xdimname = dim_name(m_ncid, m_xdimid);
  const std::size_t file_ny = dim_len(m_ncid, m_ydimid);
  const std::size_t file_nx = dim_len(m_ncid, m_xdimid);

  if (file_nx != static_cast<std::size_t>(m_nx) ||
      file_ny != static_cast<std::size_t>(m_ny)) {
    // Both shapes, both spelled out, because the usual cause is a transpose
    // and 180x360 against 360x180 is only obvious once you can see both.
    std::ostringstream os;
    os << "NetcdfStateSource: grid mismatch in '" << m_path << "': the file is "
       << m_ydimname << "=" << file_ny << " x " << m_xdimname << "=" << file_nx
       << " (ny x nx = " << file_ny << "x" << file_nx
       << "), the component expects ny x nx = " << m_ny << "x" << m_nx
       << ".  Same cell count in a transposed file, so this is checked here "
          "rather than discovered as a displaced ocean a hundred days in.";
    throw std::runtime_error(os.str());
  }
}

std::string NetcdfStateSource::description() const {
  std::ostringstream os;
  os << "netCDF '" << m_path << "' (" << m_ydimname << "=" << m_ny << " x "
     << m_xdimname << "=" << m_nx << ")";
  return os.str();
}

bool NetcdfStateSource::has_field(const std::string &name) const {
  int varid = -1;
  return nc_inq_varid(m_ncid, name.c_str(), &varid) == NC_NOERR;
}

void NetcdfStateSource::set_nan_fill(double value) {
  m_nan_fill = value;
  m_nan_fill_set = true;
}

void NetcdfStateSource::clear_nan_fill() { m_nan_fill_set = false; }

std::size_t NetcdfStateSource::nonfinite_count(const std::string &name) const {
  const auto it = m_nonfinite.find(name);
  return it == m_nonfinite.end() ? 0 : it->second;
}

std::string NetcdfStateSource::nonfinite_report() const {
  const std::size_t npts = static_cast<std::size_t>(m_nx) *
                           static_cast<std::size_t>(m_ny);
  std::ostringstream os;
  os << std::fixed << std::setprecision(1);
  std::size_t n_fields = 0;
  for (const auto &kv : m_nonfinite) {
    if (kv.second == 0) {
      continue;
    }
    os << (n_fields == 0 ? "" : ", ") << kv.first << " " << kv.second << " ("
       << (100.0 * static_cast<double>(kv.second) /
           static_cast<double>(npts))
       << "%)";
    ++n_fields;
  }
  if (n_fields == 0) {
    return "no non-finite values in the " + std::to_string(m_nonfinite.size()) +
           " field(s) read from " + description();
  }
  return "non-finite values in " + std::to_string(n_fields) + " of " +
         std::to_string(m_nonfinite.size()) + " field(s) read from " +
         description() + (m_nan_fill_set ? ", replaced with " +
                                               std::to_string(m_nan_fill) + ": "
                                         : ", left as read: ") +
         os.str();
}

bool NetcdfStateSource::read_field(const std::string &name, double *out,
                                   std::size_t npts) {
  const std::size_t expect = static_cast<std::size_t>(m_nx) *
                             static_cast<std::size_t>(m_ny);
  if (npts != expect) {
    throw std::runtime_error(
        "NetcdfStateSource: asked for " + std::to_string(npts) +
        " points from a " + std::to_string(m_ny) + "x" + std::to_string(m_nx) +
        " file, which holds " + std::to_string(expect));
  }
  if (out == nullptr) {
    throw std::runtime_error("NetcdfStateSource: null destination for '" +
                             name + "'");
  }

  int varid = -1;
  const int lookup = nc_inq_varid(m_ncid, name.c_str(), &varid);
  if (lookup == NC_ENOTVAR) {
    // The one and only "false": this file genuinely has no such variable, and
    // the caller decides whether that is a fallback or fatal.
    return false;
  }
  check(lookup, "looking up '" + name + "' in '" + m_path + "'");

  nc_type xtype = NC_NAT;
  int vndims = 0;
  check(nc_inq_vartype(m_ncid, varid, &xtype),
        "reading the type of '" + name + "'");
  check(nc_inq_varndims(m_ncid, varid, &vndims),
        "reading the rank of '" + name + "'");

  std::vector<int> vdims(static_cast<std::size_t>(vndims > 0 ? vndims : 1), 0);
  if (vndims > 0) {
    check(nc_inq_vardimid(m_ncid, varid, vdims.data()),
          "reading the dimensions of '" + name + "'");
  }

  // The shape as the file has it, for any message below.
  auto shape_string = [&]() {
    std::ostringstream os;
    if (vndims == 0) {
      os << "(scalar)";
    }
    for (int d = 0; d < vndims; ++d) {
      const int id = vdims[static_cast<std::size_t>(d)];
      os << (d ? " x " : "") << dim_name(m_ncid, id) << "="
         << dim_len(m_ncid, id);
    }
    return os.str();
  };

  auto wrong_shape = [&](const std::string &why) -> std::runtime_error {
    return std::runtime_error(
        "NetcdfStateSource: '" + name + "' in '" + m_path + "' is " +
        shape_string() + ", which this cannot read as a " +
        std::to_string(m_ny) + "x" + std::to_string(m_nx) + " field on (" +
        m_ydimname + ", " + m_xdimname + "): " + why);
  };

  if (vndims < 2) {
    throw wrong_shape("a horizontal field needs at least two dimensions");
  }

  // The trailing two dimensions must be (y, x) in that order.  netCDF varies
  // the last dimension fastest, so this -- and only this -- is the layout that
  // arrives as `j * nx + i`, longitude fastest, which is how EmulatorOcn and
  // OceanSurfaceExport index every field.  A file dimensioned (lon, lat) is
  // rejected here rather than transposed, because a transpose this class
  // performed silently is indistinguishable downstream from one it did not.
  const int y_trailing = vdims[static_cast<std::size_t>(vndims) - 2];
  const int x_trailing = vdims[static_cast<std::size_t>(vndims) - 1];
  if (y_trailing != m_ydimid || x_trailing != m_xdimid) {
    if (y_trailing == m_xdimid && x_trailing == m_ydimid) {
      throw wrong_shape("its last two dimensions are transposed; netCDF "
                        "varies the last dimension fastest, so the component "
                        "needs (" +
                        m_ydimname + ", " + m_xdimname + ") last");
    }
    throw wrong_shape("its last two dimensions are not the file's horizontal "
                      "axes");
  }

  // Anything ahead of (y, x) has to be a singleton -- a `time` or `sample`
  // axis of length one, which is how a single-snapshot initial condition
  // written by xarray comes out.  A file with several time samples is not an
  // initial condition; taking the first would be a guess about which one the
  // run wants, and that guess belongs to whoever wrote the namelist.
  std::vector<std::size_t> start(static_cast<std::size_t>(vndims), 0);
  std::vector<std::size_t> count(static_cast<std::size_t>(vndims), 1);
  for (int d = 0; d < vndims - 2; ++d) {
    const int id = vdims[static_cast<std::size_t>(d)];
    const std::size_t len = dim_len(m_ncid, id);
    if (len != 1) {
      const std::string dname = dim_name(m_ncid, id);
      throw wrong_shape(
          "its leading dimension " + dname + " has extent " +
          std::to_string(len) +
          "; only a singleton leading dimension is accepted, because picking "
          "one of " +
          std::to_string(len) + " " +
          (is_leading_dim_name(dname) ? dname + " samples" : "slices") +
          " is the namelist's decision, not this reader's");
    }
  }
  count[static_cast<std::size_t>(vndims) - 2] = static_cast<std::size_t>(m_ny);
  count[static_cast<std::size_t>(vndims) - 1] = static_cast<std::size_t>(m_nx);

  // Raw values, in the file's own order, no _FillValue interpretation: see the
  // class comment on why the NaN decision is the caller's.
  switch (xtype) {
  case NC_DOUBLE:
    check(nc_get_vara_double(m_ncid, varid, start.data(), count.data(), out),
          "reading '" + name + "' from '" + m_path + "'");
    break;
  case NC_FLOAT: {
    // These files are usually float32.  Read float and widen explicitly
    // rather than letting the library convert, so it is visible in the code
    // that the widening is exact and that a float NaN stays a NaN.
    std::vector<float> buf(npts, 0.0F);
    check(nc_get_vara_float(m_ncid, varid, start.data(), count.data(),
                            buf.data()),
          "reading '" + name + "' from '" + m_path + "'");
    for (std::size_t i = 0; i < npts; ++i) {
      out[i] = static_cast<double>(buf[i]);
    }
    break;
  }
  case NC_BYTE:
  case NC_UBYTE:
  case NC_SHORT:
  case NC_USHORT:
  case NC_INT:
  case NC_UINT:
  case NC_INT64:
  case NC_UINT64:
    // An integer mask is a legitimate way to write one, and netCDF will widen
    // it for us.  No integer can be non-finite, so the fill policy below is a
    // no-op for these -- which is worth knowing if a file marks land with a
    // sentinel integer instead.
    check(nc_get_vara_double(m_ncid, varid, start.data(), count.data(), out),
          "reading '" + name + "' from '" + m_path + "'");
    break;
  default:
    throw std::runtime_error("NetcdfStateSource: '" + name + "' in '" + m_path +
                             "' has type " + type_name(xtype) +
                             ", which is not a number this can convert to "
                             "double");
  }

  // Count first, substitute second, always count.  A field that is 30% NaN is
  // information: it is either the land mask of a checkpoint trained on a
  // masked ocean, or a file and a run that disagree about where the ocean is,
  // and the count is how a caller tells those apart.
  std::size_t n_nonfinite = 0;
  for (std::size_t i = 0; i < npts; ++i) {
    if (!std::isfinite(out[i])) {
      ++n_nonfinite;
      if (m_nan_fill_set) {
        out[i] = m_nan_fill;
      }
    }
  }
  m_last_nonfinite = n_nonfinite;
  m_nonfinite[name] = n_nonfinite;

  return true;
}

} // namespace ocn
} // namespace emulator
