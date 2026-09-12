/**
 * @file emulator_clock.cpp
 * @brief Implementation of EmulatorClock.
 */

#include "emulator_clock.hpp"

#include <algorithm>
#include <stdexcept>

namespace emulator {

EmulatorClock::EmulatorClock(int model_dt) : m_model_dt(model_dt) {
  if (model_dt <= 0) {
    throw std::runtime_error("EmulatorClock: model_dt must be positive, got " +
                             std::to_string(model_dt));
  }
}

bool EmulatorClock::tick(int coupler_dt) {
  if (m_model_dt <= 0) {
    throw std::runtime_error("EmulatorClock: tick() on a default-constructed "
                             "clock (no emulator timestep)");
  }
  if (coupler_dt <= 0) {
    throw std::runtime_error("EmulatorClock: coupler_dt must be positive, got " +
                             std::to_string(coupler_dt));
  }
  m_elapsed += coupler_dt;
  return m_elapsed >= m_model_dt;
}

double EmulatorClock::fraction() const {
  if (m_model_dt <= 0) {
    return 0.0;
  }
  // Clamped rather than left to run past 1: a coupler step that does not
  // divide the emulator step exactly would otherwise extrapolate the state
  // beyond the bracket it was computed for.
  const double f = static_cast<double>(m_elapsed) / static_cast<double>(m_model_dt);
  return std::min(std::max(f, 0.0), 1.0);
}

void EmulatorClock::set_elapsed(int seconds) {
  if (seconds < 0) {
    throw std::runtime_error("EmulatorClock: elapsed cannot be negative, got " +
                             std::to_string(seconds));
  }
  m_elapsed = seconds;
}

void EmulatorClock::record_advance(int ymd, int tod) {
  m_last_ymd = ymd;
  m_last_tod = tod;
}

void EmulatorClock::set_last_advance(int ymd, int tod) {
  record_advance(ymd, tod);
}

std::string EmulatorClock::to_string() const {
  return "EmulatorClock(model_dt=" + std::to_string(m_model_dt) +
         "s, elapsed=" + std::to_string(m_elapsed) + "s, last advance " +
         std::to_string(m_last_ymd) + "/" + std::to_string(m_last_tod) + ")";
}

} // namespace emulator
