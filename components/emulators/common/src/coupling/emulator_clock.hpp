/**
 * @file emulator_clock.hpp
 * @brief When an emulator whose timestep is longer than the coupler's should
 *        advance, and where the coupler is inside that interval.
 *
 * Samudra steps five days; the coupler steps half an hour.  Two things go
 * wrong if that cadence is derived from the calendar instead of counted:
 *
 *  - `mod()` on the time of day cannot express a step longer than a day at
 *    all, so the condition is silently never (or always) true;
 *  - the driver may call a component's run method more than once at the same
 *    model time, and an emulator that advances twice there is permanently
 *    one step ahead of the coupler for the rest of the run.
 *
 * So the elapsed seconds are counted, and the advance is made idempotent in
 * model time by recording the time it last happened.  Both pieces of state
 * go to the restart file.
 */

#ifndef E3SM_EMULATOR_CLOCK_HPP
#define E3SM_EMULATOR_CLOCK_HPP

#include <string>

namespace emulator {

class EmulatorClock {
public:
  EmulatorClock() = default;

  /// @param model_dt The emulator's own timestep, in seconds.  Must be > 0.
  explicit EmulatorClock(int model_dt);

  int model_dt() const { return m_model_dt; }

  /**
   * @brief Account for one coupler step.
   * @param coupler_dt Length of the coupler step, in seconds
   * @return true when enough time has accumulated for the emulator to step
   *
   * Does not itself reset anything: the caller decides whether to advance
   * (it may be prevented by already_advanced_at) and calls
   * begin_interval() when it does.
   */
  bool tick(int coupler_dt);

  /**
   * @brief Where the coupler is inside the current emulator interval, in
   *        [0, 1] -- the weight for a linear blend between the bracketing
   *        emulator states.
   */
  double fraction() const;

  /// @brief Start a fresh interval.  Call when the emulator has advanced.
  void begin_interval() { m_elapsed = 0; }

  int elapsed() const { return m_elapsed; }

  /// @brief Restore the counter from a restart file.
  void set_elapsed(int seconds);

  /**
   * @brief Has the emulator already advanced at this model time?
   *
   * Guards the double-call case above.  A fresh clock has advanced at no
   * time at all, so this is false until the first record_advance().
   */
  bool already_advanced_at(int ymd, int tod) const {
    return ymd == m_last_ymd && tod == m_last_tod;
  }

  /// @brief Record that the emulator advanced at this model time.
  void record_advance(int ymd, int tod);

  int last_advance_ymd() const { return m_last_ymd; }
  int last_advance_tod() const { return m_last_tod; }

  /// @brief Restore the guard from a restart file.
  void set_last_advance(int ymd, int tod);

  /// @brief One-line summary, for logs.
  std::string to_string() const;

private:
  int m_model_dt = 0;
  int m_elapsed = 0;
  int m_last_ymd = -1;
  int m_last_tod = -1;
};

} // namespace emulator

#endif // E3SM_EMULATOR_CLOCK_HPP
