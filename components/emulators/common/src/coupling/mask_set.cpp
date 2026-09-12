/**
 * @file mask_set.cpp
 * @brief Implementation of MaskSet.
 */

#include "mask_set.hpp"

#include <stdexcept>

namespace emulator {

void MaskSet::set(const std::string &name, const double *values) {
  m_masks[name].assign(values, values + m_npts);
}

void MaskSet::set(const std::string &name, const std::vector<double> &values) {
  if (values.size() != m_npts) {
    throw std::runtime_error("MaskSet: mask '" + name + "' has " +
                             std::to_string(values.size()) + " points, expected " +
                             std::to_string(m_npts));
  }
  m_masks[name] = values;
}

bool MaskSet::has(const std::string &name) const {
  return m_masks.find(name) != m_masks.end();
}

const std::vector<double> &MaskSet::get(const std::string &name) const {
  const auto it = m_masks.find(name);
  if (it == m_masks.end()) {
    std::string known;
    for (const auto &[k, _] : m_masks) {
      known += (known.empty() ? "" : ", ") + k;
    }
    throw std::runtime_error("MaskSet: no mask '" + name + "'.  Have: " +
                             (known.empty() ? "(none)" : known));
  }
  return it->second;
}

void MaskSet::alias(const std::string &name, const std::string &existing) {
  m_masks[name] = get(existing);
}

std::size_t MaskSet::count(const std::string &name) const {
  const auto &mask = get(name);
  std::size_t n = 0;
  for (const double v : mask) {
    if (v > 0.5) {
      ++n;
    }
  }
  return n;
}

void MaskSet::apply(const std::string &name, double *field, double fill) const {
  const auto &mask = get(name);
  for (std::size_t i = 0; i < m_npts; ++i) {
    if (!(mask[i] > 0.5)) {
      field[i] = fill;
    }
  }
}

std::vector<std::string> MaskSet::names() const {
  std::vector<std::string> out;
  out.reserve(m_masks.size());
  for (const auto &[k, _] : m_masks) {
    out.push_back(k);
  }
  return out;
}

std::string MaskSet::to_string() const {
  std::string s = "MaskSet(" + std::to_string(m_npts) + " points";
  for (const auto &[k, _] : m_masks) {
    s += ", " + k + "=" + std::to_string(count(k));
  }
  return s + ")";
}

} // namespace emulator
