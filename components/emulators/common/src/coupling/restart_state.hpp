/**
 * @file restart_state.hpp
 * @brief What an emulator component has to persist, and the seam it goes
 *        through.
 *
 * An emulator component's restart is not its prognostic state alone.  Three
 * other things are live at any moment, and a restart that drops any of them
 * is not an exact restart:
 *
 *  - **both interpolation brackets.**  Keeping only the newest prediction
 *    restarts the interpolation from a single state, so the coupler sees a
 *    different surface for the rest of the interval.
 *  - **the flux accumulators and their sample count.**  A restart mid-interval
 *    that forgets them drives the next emulator step with a partial interval
 *    mean -- no NaN, a few per cent wrong.
 *  - **the clock**: elapsed seconds, and the model time of the last advance,
 *    which is what keeps the advance idempotent across the restart too.
 *
 * The store is an interface rather than a netCDF call for the same reason
 * OceanStateSource is: it makes the round trip testable in memory, and the
 * round trip is the whole point.
 *
 * These functions do not write the emulator's *masks* or its static input
 * channels.  Those come from the initial condition on every run, cold or
 * warm, and duplicating them in the restart is a way for the two to disagree.
 */

#ifndef E3SM_EMULATOR_RESTART_STATE_HPP
#define E3SM_EMULATOR_RESTART_STATE_HPP

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace emulator {

class EmulatorClock;
class FluxAccumulator;
class StateInterpolator;

/**
 * @brief Somewhere named arrays and integers can be put and got back.
 *
 * Deliberately tiny.  An implementation over netCDF, over SCORPIO, or over a
 * `std::map` for a test, are all a few lines each.
 */
class RestartStore {
public:
  virtual ~RestartStore() = default;

  /// @brief Where this is reading from or writing to, for a log line.
  virtual std::string description() const = 0;

  virtual void write_array(const std::string &name, const double *data,
                           std::size_t n) = 0;
  virtual void write_int(const std::string &name, int value) = 0;

  /**
   * @brief Read an array.
   * @return false if absent, leaving `data` untouched
   * @throws std::runtime_error if present with the wrong length -- a silent
   *         partial read is worse than a missing field
   */
  virtual bool read_array(const std::string &name, double *data,
                          std::size_t n) = 0;

  /// @brief Read an integer; false if absent.
  virtual bool read_int(const std::string &name, int &value) = 0;
};

/**
 * @brief An in-memory store, for tests and for staging.
 */
class MemoryRestartStore : public RestartStore {
public:
  std::string description() const override { return "memory"; }

  void write_array(const std::string &name, const double *data,
                   std::size_t n) override;
  void write_int(const std::string &name, int value) override;
  bool read_array(const std::string &name, double *data,
                  std::size_t n) override;
  bool read_int(const std::string &name, int &value) override;

  bool has(const std::string &name) const;
  std::vector<std::string> names() const;

  /// @brief Drop a field, to test what happens when a restart predates it.
  void erase(const std::string &name);

private:
  std::map<std::string, std::vector<double>> m_arrays;
  std::map<std::string, int> m_ints;
};

/**
 * @brief How strictly to treat a field the restart file does not have.
 */
enum class RestartTolerance {
  /// Absence is fatal.  For anything whose loss changes the answer.
  REQUIRED,
  /**
   * Absence is a zero-fill and a note.  For a field a newer version of the
   * component added: an older restart genuinely does not have it, and
   * refusing to start is worse than starting from an empty accumulator --
   * which is a self-consistent state, because the sample count is absent
   * too and therefore zero.
   */
  OPTIONAL
};

/// @brief Names that were absent and defaulted, for the caller to log.
using RestartNotes = std::vector<std::string>;

// --- the pieces, each round-trippable on its own -------------------------

void save_clock(RestartStore &store, const std::string &prefix,
                const EmulatorClock &clock);
void load_clock(RestartStore &store, const std::string &prefix,
                EmulatorClock &clock, RestartNotes &notes);

void save_interpolator(RestartStore &store, const std::string &prefix,
                       const StateInterpolator &state);
void load_interpolator(RestartStore &store, const std::string &prefix,
                       StateInterpolator &state, RestartNotes &notes);

/**
 * @brief Write an accumulator's running sums and sample count.
 *
 * The sums are written in whatever convention they were accumulated in --
 * which is why FluxAccumulator keeps the sign flips out of `add()` and in
 * `mean()`.  A restart file has to mean one thing.
 */
void save_accumulator(RestartStore &store, const std::string &prefix,
                      const FluxAccumulator &acc);
void load_accumulator(RestartStore &store, const std::string &prefix,
                      FluxAccumulator &acc, RestartTolerance tolerance,
                      RestartNotes &notes);

} // namespace emulator

#endif // E3SM_EMULATOR_RESTART_STATE_HPP
