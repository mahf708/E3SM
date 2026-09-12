/**
 * @file state_interpolator.cpp
 * @brief Implementation of StateInterpolator.
 */

#include "state_interpolator.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace emulator {

StateInterpolator::StateInterpolator(int n_channels, std::size_t npts)
    : m_n_channels(n_channels), m_npts(npts) {
  if (n_channels <= 0) {
    throw std::runtime_error("StateInterpolator: n_channels must be positive, "
                             "got " + std::to_string(n_channels));
  }
  m_lower.assign(size(), 0.0);
  m_upper.assign(size(), 0.0);
}

std::size_t StateInterpolator::size() const {
  return static_cast<std::size_t>(m_n_channels) * m_npts;
}

void StateInterpolator::check_allocated(const char *what) const {
  if (m_n_channels <= 0) {
    throw std::runtime_error(std::string("StateInterpolator::") + what +
                             " on a default-constructed interpolator");
  }
}

void StateInterpolator::check_channel(int channel) const {
  if (channel < 0 || channel >= m_n_channels) {
    throw std::runtime_error("StateInterpolator: channel " +
                             std::to_string(channel) + " out of range [0," +
                             std::to_string(m_n_channels) + ")");
  }
}

void StateInterpolator::set_both(const double *state) {
  check_allocated("set_both");
  std::copy(state, state + size(), m_lower.begin());
  std::copy(state, state + size(), m_upper.begin());
}

void StateInterpolator::advance(const double *new_upper) {
  check_allocated("advance");
  // The old upper bracket is the state at the start of the new interval.
  m_lower = m_upper;
  std::copy(new_upper, new_upper + size(), m_upper.begin());
}

void StateInterpolator::blend(double f, double *out) const {
  check_allocated("blend");
  if (!m_interpolate) {
    std::copy(m_upper.begin(), m_upper.end(), out);
    return;
  }
  const double w = std::min(std::max(f, 0.0), 1.0);
  const std::size_t n = size();
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = (1.0 - w) * m_lower[i] + w * m_upper[i];
  }
}

void StateInterpolator::blend_channel(double f, int channel,
                                      double *out) const {
  check_allocated("blend_channel");
  check_channel(channel);
  const std::size_t off = static_cast<std::size_t>(channel) * m_npts;
  if (!m_interpolate) {
    std::copy(m_upper.begin() + off, m_upper.begin() + off + m_npts, out);
    return;
  }
  const double w = std::min(std::max(f, 0.0), 1.0);
  for (std::size_t i = 0; i < m_npts; ++i) {
    out[i] = (1.0 - w) * m_lower[off + i] + w * m_upper[off + i];
  }
}

const double *StateInterpolator::lower_channel(int channel) const {
  check_allocated("lower_channel");
  check_channel(channel);
  return m_lower.data() + static_cast<std::size_t>(channel) * m_npts;
}

const double *StateInterpolator::upper_channel(int channel) const {
  check_allocated("upper_channel");
  check_channel(channel);
  return m_upper.data() + static_cast<std::size_t>(channel) * m_npts;
}

} // namespace emulator
