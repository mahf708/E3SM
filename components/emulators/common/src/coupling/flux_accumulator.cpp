/**
 * @file flux_accumulator.cpp
 * @brief Implementation of FluxAccumulator.
 */

#include "flux_accumulator.hpp"

#include <algorithm>
#include <stdexcept>

namespace emulator {

FluxAccumulator::FluxAccumulator(std::vector<std::string> names,
                                 std::size_t npts)
    : m_names(std::move(names)), m_npts(npts) {
  for (std::size_t i = 0; i < m_names.size(); ++i) {
    for (std::size_t j = i + 1; j < m_names.size(); ++j) {
      if (m_names[i] == m_names[j]) {
        throw std::runtime_error("FluxAccumulator: duplicate channel '" +
                                 m_names[i] + "'");
      }
    }
  }
  m_sums.assign(m_names.size() * m_npts, 0.0);
  m_seen.assign(m_names.size(), false);
}

int FluxAccumulator::index(const std::string &name) const {
  const auto it = std::find(m_names.begin(), m_names.end(), name);
  return it == m_names.end() ? -1
                             : static_cast<int>(std::distance(m_names.begin(), it));
}

int FluxAccumulator::require(const std::string &name) const {
  const int k = index(name);
  if (k < 0) {
    throw std::runtime_error("FluxAccumulator: no channel '" + name + "'");
  }
  return k;
}

void FluxAccumulator::check_channel(int channel, const char *what) const {
  if (channel < 0 || channel >= n_channels()) {
    throw std::runtime_error(std::string("FluxAccumulator::") + what +
                             ": channel " + std::to_string(channel) +
                             " out of range [0," +
                             std::to_string(n_channels()) + ")");
  }
}

void FluxAccumulator::add(int channel, const double *values) {
  check_channel(channel, "add");
  if (m_seen[channel]) {
    throw std::runtime_error("FluxAccumulator: channel '" + m_names[channel] +
                             "' added twice within one coupling step");
  }
  double *dst = m_sums.data() + static_cast<std::size_t>(channel) * m_npts;
  for (std::size_t i = 0; i < m_npts; ++i) {
    dst[i] += values[i];
  }
  m_seen[channel] = true;
}

void FluxAccumulator::end_sample() {
  for (int c = 0; c < n_channels(); ++c) {
    if (!m_seen[c]) {
      throw std::runtime_error(
          "FluxAccumulator: channel '" + m_names[c] +
          "' was not accumulated this coupling step; the interval mean would "
          "be short by one sample with nothing to show it");
    }
  }
  std::fill(m_seen.begin(), m_seen.end(), false);
  ++m_samples;
}

void FluxAccumulator::reset() {
  std::fill(m_sums.begin(), m_sums.end(), 0.0);
  std::fill(m_seen.begin(), m_seen.end(), false);
  m_samples = 0;
}

void FluxAccumulator::mean(int channel, double *out, double scale) const {
  check_channel(channel, "mean");
  if (m_samples <= 0) {
    throw std::runtime_error("FluxAccumulator: mean of '" + m_names[channel] +
                             "' with no samples accumulated");
  }
  const double w = scale / static_cast<double>(m_samples);
  const double *src = m_sums.data() + static_cast<std::size_t>(channel) * m_npts;
  for (std::size_t i = 0; i < m_npts; ++i) {
    out[i] = src[i] * w;
  }
}

double *FluxAccumulator::sum(int channel) {
  check_channel(channel, "sum");
  return m_sums.data() + static_cast<std::size_t>(channel) * m_npts;
}

const double *FluxAccumulator::sum(int channel) const {
  check_channel(channel, "sum");
  return m_sums.data() + static_cast<std::size_t>(channel) * m_npts;
}

void FluxAccumulator::set_samples(int n) {
  if (n < 0) {
    throw std::runtime_error("FluxAccumulator: samples cannot be negative");
  }
  m_samples = n;
}

} // namespace emulator
