/**
 * @file flux_accumulator.hpp
 * @brief Coupler fluxes summed over an emulator interval and averaged.
 *
 * An emulator's flux channels are *interval means* -- `cell_methods
 * "time: mean"` over its own long timestep in the training stream -- while
 * the coupler recomputes and re-imports its fluxes every coupling step.
 * Reading them once at the emulator boundary hands a five-day mean channel a
 * single half-hour sample.  So they are summed every coupling step and
 * averaged when the emulator advances.
 *
 * The one invariant worth enforcing is that *every* channel got a sample
 * each step.  A channel silently left out of the loop is the exact shape of
 * defect this component has produced before: the sum is short by one step's
 * worth, the mean is wrong by a few per cent, nothing is NaN, and nothing
 * complains.  So end_sample() checks it, and says which channel was missed.
 */

#ifndef E3SM_EMULATOR_FLUX_ACCUMULATOR_HPP
#define E3SM_EMULATOR_FLUX_ACCUMULATOR_HPP

#include <cstddef>
#include <string>
#include <vector>

namespace emulator {

class FluxAccumulator {
public:
  FluxAccumulator() = default;

  /**
   * @brief Allocate zeroed sums for each named channel.
   * @param names Channel names, in whatever order the caller likes
   * @param npts  Points per channel (the local horizontal size)
   */
  FluxAccumulator(std::vector<std::string> names, std::size_t npts);

  std::size_t npts() const { return m_npts; }
  int n_channels() const { return static_cast<int>(m_names.size()); }
  const std::vector<std::string> &names() const { return m_names; }

  /// @brief 0-based channel index, or -1 if there is no such channel.
  int index(const std::string &name) const;

  /// @brief index(), but absence is fatal.
  int require(const std::string &name) const;

  // --- accumulating ------------------------------------------------------

  /// @brief Add one coupling step's values for one channel.
  void add(int channel, const double *values);
  void add(const std::string &name, const double *values) {
    add(require(name), values);
  }

  /**
   * @brief Close one coupling step.
   * @throws std::runtime_error if any channel was not added exactly once
   *         since the previous end_sample()
   */
  void end_sample();

  /// @brief Coupling steps accumulated since the last reset.
  int samples() const { return m_samples; }

  /// @brief Zero the sums and the sample count, ready for a fresh interval.
  void reset();

  // --- reading -----------------------------------------------------------

  /**
   * @brief Interval mean of one channel.
   * @param channel Channel index
   * @param out     Destination, npts() doubles
   * @param scale   Multiplied in -- the place to put a sign flip or a unit
   *                conversion, so the caller does not need a second pass
   * @throws std::runtime_error if no samples have been accumulated; an
   *         interval with no data has no mean, and returning zeros would
   *         quietly hand the model a dead ocean
   */
  void mean(int channel, double *out, double scale = 1.0) const;
  void mean(const std::string &name, double *out, double scale = 1.0) const {
    mean(require(name), out, scale);
  }

  /// @brief Raw access to a channel's running sum, for restart I/O.
  double *sum(int channel);
  const double *sum(int channel) const;
  double *sum(const std::string &name) { return sum(require(name)); }

  /// @brief Restore the sample count from a restart file.
  void set_samples(int n);

private:
  void check_channel(int channel, const char *what) const;

  std::vector<std::string> m_names;
  std::size_t m_npts = 0;
  std::vector<double> m_sums; ///< n_channels * npts, channel-major
  std::vector<bool> m_seen;   ///< added since the last end_sample()
  int m_samples = 0;
};

} // namespace emulator

#endif // E3SM_EMULATOR_FLUX_ACCUMULATOR_HPP
