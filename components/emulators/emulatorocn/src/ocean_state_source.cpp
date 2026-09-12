/**
 * @file ocean_state_source.cpp
 * @brief Implementation of MemoryStateSource.
 */

#include "ocean_state_source.hpp"

#include <algorithm>
#include <stdexcept>

namespace emulator {
namespace ocn {

void MemoryStateSource::set(const std::string &name,
                            std::vector<double> values) {
  if (values.size() != m_npts) {
    throw std::runtime_error("MemoryStateSource: field '" + name + "' has " +
                             std::to_string(values.size()) +
                             " points, expected " + std::to_string(m_npts));
  }
  m_fields[name] = std::move(values);
}

void MemoryStateSource::set_constant(const std::string &name, double value) {
  m_fields[name].assign(m_npts, value);
}

bool MemoryStateSource::read_field(const std::string &name, double *out,
                                   std::size_t npts) {
  if (npts != m_npts) {
    throw std::runtime_error("MemoryStateSource: asked for " +
                             std::to_string(npts) + " points, holds " +
                             std::to_string(m_npts));
  }
  const auto it = m_fields.find(name);
  if (it == m_fields.end()) {
    return false;
  }
  std::copy(it->second.begin(), it->second.end(), out);
  return true;
}

} // namespace ocn
} // namespace emulator
