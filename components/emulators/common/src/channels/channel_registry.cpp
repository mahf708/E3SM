/**
 * @file channel_registry.cpp
 * @brief Implementation of ChannelRegistry.
 */

#include "channel_registry.hpp"

#include <stdexcept>

namespace emulator {

ChannelRegistry &ChannelRegistry::instance() {
  // Function-local static: constructed on first use, which is what makes
  // registration from another translation unit's static initializer safe.
  static ChannelRegistry registry;
  return registry;
}

void ChannelRegistry::add(const std::string &key, ChannelTableBuilder builder) {
  if (!m_builders.emplace(key, std::move(builder)).second) {
    throw std::runtime_error("ChannelRegistry: '" + key +
                             "' is already registered");
  }
}

bool ChannelRegistry::has(const std::string &key) const {
  return m_builders.find(key) != m_builders.end();
}

ChannelTable ChannelRegistry::get(const std::string &key) const {
  const auto it = m_builders.find(key);
  if (it == m_builders.end()) {
    std::string known;
    for (const auto &[k, _] : m_builders) {
      known += (known.empty() ? "" : ", ") + k;
    }
    throw std::runtime_error("ChannelRegistry: no channel table '" + key +
                             "'.  Registered: " +
                             (known.empty() ? "(none)" : known));
  }
  ChannelTable table = it->second();
  if (!table.is_finalized()) {
    // A builder that forgets finalize() produces a table whose every lookup
    // throws later, a long way from the cause.
    table.finalize();
  }
  return table;
}

std::vector<std::string> ChannelRegistry::keys() const {
  std::vector<std::string> out;
  out.reserve(m_builders.size());
  for (const auto &[k, _] : m_builders) {
    out.push_back(k);
  }
  return out; // std::map already keeps them sorted
}

RegisterChannelTable::RegisterChannelTable(const std::string &key,
                                           ChannelTableBuilder builder) {
  ChannelRegistry::instance().add(key, std::move(builder));
}

} // namespace emulator
