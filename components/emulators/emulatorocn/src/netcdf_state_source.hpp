/**
 * @file netcdf_state_source.hpp
 * @brief An OceanStateSource that reads a netCDF initial condition.
 *
 * The counterpart to MemoryStateSource: same interface, but the numbers come
 * off disk.  Built only when the project is configured with
 * `-DEMULATOR_ENABLE_NETCDF=ON`, the same way the libtorch and embedded-Python
 * backends are opt-in -- everything else in `emulatorocn`, and every one of
 * its unit tests, still builds and passes with no I/O library present, which
 * is the property the injected-source design exists to protect.
 *
 * This header is unconditional, the way `libtorch_inference_backend.hpp` is;
 * it is the *translation unit* that is optional.  A consumer that constructs
 * one therefore guards the construction with `#ifdef EMULATOR_ENABLE_NETCDF`
 * -- the definition is PUBLIC on the `emulatorocn` target -- and says
 * something useful in the `#else`, exactly as `create_inference_backend.cpp`
 * does for the optional backends.  Nothing constructs one yet: wiring a
 * namelist path through `ocn_factory` is the next step and lives there.
 */

#ifndef EMULATOROCN_NETCDF_STATE_SOURCE_HPP
#define EMULATOROCN_NETCDF_STATE_SOURCE_HPP

#include <cstddef>
#include <map>
#include <string>

#include "ocean_state_source.hpp"

namespace emulator {
namespace ocn {

/**
 * @brief Reads named 2-D fields from a netCDF file on the component's grid.
 *
 * ## What is an error and what is an answer
 *
 * `read_field` returning `false` means one thing only: **the file does not
 * contain a variable of that name.**  That is an answer, and the consumer is
 * entitled to act on it -- `EmulatorOcn::load_initial_state()` treats a
 * missing `mask_ocean_sea_ice_fraction` as a documented fallback and a missing
 * prognostic channel as fatal.  Anything else -- a variable with the wrong
 * shape, a type this cannot convert, an I/O failure part way through -- throws
 * `std::runtime_error` naming the variable and the reason.  Folding those into
 * `false` would let a transposed or truncated field be reported as "the
 * checkpoint is missing a channel", which sends the reader to the wrong file.
 *
 * By the same argument the constructor throws: a path that does not exist, or
 * a file that is not netCDF, is discovered when the component is configured
 * rather than one `read_field` at a time.
 *
 * ## The grid is checked on open
 *
 * The file's horizontal dimensions have to match the `nx` and `ny` the
 * component was built with, and a mismatch throws with both shapes in the
 * message.  This is not defensive boilerplate: 180x360 and 360x180 have the
 * same element count, so a transposed or wrong-resolution initial condition
 * reads as a perfectly plausible ocean, produces no NaN and no complaint, and
 * is only visible a hundred simulated days later as an ocean whose Gulf Stream
 * is in the Indian Ocean.
 *
 * Dimension names are matched from a candidate list -- `lat`/`lon` (what the
 * SamudrACE-E3SMv3 initial conditions use), plus `latitude`/`longitude`,
 * `y`/`x`, `nlat`/`nlon` and `nj`/`ni`.  If none of those appear, the trailing
 * two dimensions of the first multi-dimensional data variable are taken as
 * (y, x) and validated the same way.  A leading `time` and/or `sample`
 * dimension is tolerated on a variable provided it is a singleton: a file with
 * ten time samples is not an initial condition, and silently taking the first
 * one is a guess this class will not make.
 *
 * ## Memory order
 *
 * netCDF is row-major with the **last** dimension varying fastest, so a
 * variable dimensioned `(lat, lon)` arrives as `j * nx + i` with longitude
 * fastest -- exactly the order `EmulatorOcn` and `OceanSurfaceExport` index.
 * There is therefore no transpose anywhere in this class, and the requirement
 * that the trailing dimensions be (y, x) *in that order* is what keeps it
 * that way.  A file written (lon, lat) is rejected, not quietly reordered.
 *
 * ## NaN, which is the part that needs a decision
 *
 * These checkpoints are trained on a masked ocean and their own initial
 * conditions carry non-finite values over land -- NaN is how the training data
 * spells "there is no ocean here".  This class reads the **raw** values: no
 * `_FillValue` interpretation, no masking, no silent substitution.  What
 * happens to a non-finite value is the consumer's call, and the two halves of
 * the consumer want different things:
 *
 *  - The masks and the prognostic state are multiplied by an ocean mask before
 *    anything is exported, so a NaN over land is harmless there and replacing
 *    it loses information about the file.
 *  - A NaN that reaches a `forward()` pass poisons the entire field, not just
 *    the cell it sits in -- a convolution spreads it, and after a few
 *    autoregressive steps the whole basin is NaN.  Anything destined for the
 *    input tensor must be finite everywhere, including over land.
 *
 * So: the default is to **leave non-finite values alone**, and a caller that
 * is filling an input tensor calls `set_nan_fill(0.0)` (or the channel mean,
 * which is the better choice in normalized space) first.  Either way the
 * non-finite values are counted per field and the count is kept, because "this
 * field was 30% NaN" is information worth a log line and not noise -- see
 * `nonfinite_count()` and `nonfinite_report()`.
 *
 * A caveat worth knowing: the netCDF C library does not turn `_FillValue` into
 * NaN, so a file that marks land with `9.96921e+36` rather than NaN comes
 * through as that number and no fill policy here will catch it.  That is
 * deliberate -- guessing which large number means "no data" is worse than
 * reading what the file says -- but it means the mask, not the fill value, is
 * what you rely on.
 *
 * @see OceanStateSource for the interface
 * @see MemoryStateSource for the no-I/O implementation the unit tests use
 */
class NetcdfStateSource : public OceanStateSource {
public:
  /**
   * @brief Open a netCDF initial condition and validate its grid.
   * @param path Path to the file; opened read-only, eagerly
   * @param nx   Expected longitude count, the fast index
   * @param ny   Expected latitude count, the slow index
   * @throws std::runtime_error if the file cannot be opened, if its
   *         horizontal dimensions cannot be identified, or if they do not
   *         match @p nx by @p ny
   */
  NetcdfStateSource(std::string path, int nx, int ny);

  ~NetcdfStateSource() override;

  // Holds an open file descriptor, so it is not copyable.  Use it through a
  // pointer -- EmulatorOcn takes its source as a std::shared_ptr anyway.
  NetcdfStateSource(const NetcdfStateSource &) = delete;
  NetcdfStateSource &operator=(const NetcdfStateSource &) = delete;

  /// @brief The path and the grid, for a log line.
  std::string description() const override;

  /**
   * @brief Read one named field into @p out.
   * @param name Variable name, as the channel table spells it
   * @param out  npts doubles, filled in `j * nx + i` order
   * @param npts Must equal nx*ny
   * @return false if and only if the file has no variable of that name
   * @throws std::runtime_error on a wrong shape, an unconvertible type, an
   *         npts that is not this file's grid, or an I/O failure
   */
  bool read_field(const std::string &name, double *out,
                  std::size_t npts) override;

  /// @brief Is there a variable of this name?  No read, no throw.
  bool has_field(const std::string &name) const;

  /**
   * @brief Replace every non-finite value read from here on with @p value.
   *
   * Applies to subsequent `read_field` calls only; it does not revisit what
   * has already been handed out.  See the class comment for why this is the
   * caller's decision and not a default.
   */
  void set_nan_fill(double value);

  /// @brief Go back to leaving non-finite values exactly as the file has them.
  void clear_nan_fill();

  /// @brief Is a fill value in effect?
  bool has_nan_fill() const { return m_nan_fill_set; }

  /// @brief The fill value in effect; meaningless unless has_nan_fill().
  double nan_fill() const { return m_nan_fill; }

  /**
   * @brief How many non-finite values the last read of @p name contained.
   *
   * Counted whether or not a fill is in effect: with one set this is the
   * number of values replaced, without one it is the number handed to the
   * caller as NaN.  Zero for a field that has never been read -- ask
   * `has_field()` if the distinction matters.
   */
  std::size_t nonfinite_count(const std::string &name) const;

  /// @brief The count from the most recent successful read_field.
  std::size_t last_nonfinite_count() const override { return m_last_nonfinite; }

  /// @brief Per-field counts, for every field read so far.
  const std::map<std::string, std::size_t> &nonfinite_counts() const {
    return m_nonfinite;
  }

  /**
   * @brief One line naming the fields that contained non-finite values, with
   *        counts and percentages, or a statement that none did.
   *
   * Meant to be logged once after the initial state is loaded, which is the
   * cheapest possible warning that a file's mask and a run's mask disagree.
   */
  std::string nonfinite_report() const;

  int nx() const { return m_nx; }
  int ny() const { return m_ny; }
  const std::string &path() const { return m_path; }

private:
  /// Resolve and check the horizontal dimensions; called by the constructor.
  void resolve_grid();

  /// Close the file if it is open.  Never throws; used by the destructor.
  void close() noexcept;

  std::string m_path;
  int m_nx = 0;
  int m_ny = 0;

  int m_ncid = -1;
  bool m_open = false;

  /// netCDF dimension ids of the y (slow) and x (fast) axes.
  int m_ydimid = -1;
  int m_xdimid = -1;
  std::string m_ydimname;
  std::string m_xdimname;

  bool m_nan_fill_set = false;
  double m_nan_fill = 0.0;

  std::size_t m_last_nonfinite = 0;
  std::map<std::string, std::size_t> m_nonfinite;
};

} // namespace ocn
} // namespace emulator

#endif // EMULATOROCN_NETCDF_STATE_SOURCE_HPP
