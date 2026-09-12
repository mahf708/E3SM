/**
 * @file state_interpolator.hpp
 * @brief Two bracketing emulator states, and the blend between them.
 *
 * The emulator advances on its own long timestep; the coupler runs much
 * faster.  Handing the coupler the newest prediction directly makes a
 * five-day step in sea surface temperature arrive at the atmosphere as a
 * discontinuity -- a shock the surface flux scheme turns into a spike.  So
 * the component keeps the two states bracketing the current interval and
 * gives the coupler a linear blend.
 *
 * Both brackets go to the restart file, which is what makes a restart
 * reproduce the interpolation rather than restart it from a single state.
 *
 * Time labels are exact and worth stating: `lower` is valid at the start of
 * the current interval, `upper` one emulator step later, and the coupler
 * sees the inside of that interval.
 */

#ifndef E3SM_EMULATOR_STATE_INTERPOLATOR_HPP
#define E3SM_EMULATOR_STATE_INTERPOLATOR_HPP

#include <cstddef>
#include <vector>

namespace emulator {

class StateInterpolator {
public:
  StateInterpolator() = default;

  /**
   * @brief Allocate both brackets, zero-filled.
   * @param n_channels Channels in an emulator state
   * @param npts       Points per channel
   */
  StateInterpolator(int n_channels, std::size_t npts);

  int n_channels() const { return m_n_channels; }
  std::size_t npts() const { return m_npts; }

  /// @brief Total elements in one bracket.
  std::size_t size() const;

  /**
   * @brief Seed both brackets from one state.
   *
   * The initial condition, where there is no previous prediction to blend
   * from: holding it flat for the first interval is the only honest choice.
   */
  void set_both(const double *state);

  /**
   * @brief Take a new prediction: the old upper bracket becomes the lower
   *        one and the new state becomes the upper.
   */
  void advance(const double *new_upper);

  /**
   * @brief Blend the whole state to a fraction of the way through the
   *        interval.
   * @param f   Weight in [0,1]; 0 gives the lower bracket, 1 the upper
   * @param out Destination, size() doubles
   *
   * With interpolation switched off this is the upper bracket regardless of
   * `f`, which is the ablation the Fortran carried as `eocn_interp_state`:
   * it answers "how much of what we see is the smoothing?".
   */
  void blend(double f, double *out) const;

  /// @brief blend(), for one channel only.
  void blend_channel(double f, int channel, double *out) const;

  /// @brief Whether to interpolate (default) or hold the upper bracket flat.
  bool interpolate() const { return m_interpolate; }
  void set_interpolate(bool on) { m_interpolate = on; }

  /// @brief Raw access to the brackets, for restart I/O.
  double *lower() { return m_lower.data(); }
  double *upper() { return m_upper.data(); }
  const double *lower() const { return m_lower.data(); }
  const double *upper() const { return m_upper.data(); }

  /// @brief One channel of a bracket, for restart I/O and diagnostics.
  const double *lower_channel(int channel) const;
  const double *upper_channel(int channel) const;

private:
  void check_channel(int channel) const;
  void check_allocated(const char *what) const;

  int m_n_channels = 0;
  std::size_t m_npts = 0;
  std::vector<double> m_lower;
  std::vector<double> m_upper;
  bool m_interpolate = true;
};

} // namespace emulator

#endif // E3SM_EMULATOR_STATE_INTERPOLATOR_HPP
