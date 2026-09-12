/**
 * @file channel_table.cpp
 * @brief Implementation of ChannelTable.
 */

#include "channel_table.hpp"

#include <algorithm>
#include <stdexcept>

namespace emulator {

ChannelTable::ChannelTable(std::string emulator_name, int model_dt)
    : m_emulator_name(std::move(emulator_name)), m_model_dt(model_dt) {}

void ChannelTable::add_input(std::string name) {
  m_inputs.push_back(std::move(name));
  m_finalized = false;
}

void ChannelTable::add_output(std::string name) {
  m_outputs.push_back(std::move(name));
  m_finalized = false;
}

void ChannelTable::add_forcing(std::string name) {
  m_forcing.push_back(std::move(name));
  m_finalized = false;
}

void ChannelTable::add_metadata(std::string name, std::string long_name,
                                std::string units) {
  m_metadata[std::move(name)] = {std::move(long_name), std::move(units)};
}

void ChannelTable::add_metadata_prefix(std::string prefix,
                                       std::string long_name,
                                       std::string units) {
  m_metadata_prefix.emplace_back(
      std::move(prefix), ChannelMetadata{std::move(long_name), std::move(units)});
  // Longest prefix first, so the lookup can stop at its first hit and a
  // special case declared after a general rule still wins.
  std::sort(m_metadata_prefix.begin(), m_metadata_prefix.end(),
            [](const auto &a, const auto &b) {
              return a.first.size() > b.first.size();
            });
}

namespace {

void build_index(const std::vector<std::string> &names, const char *what,
                 const std::string &emulator,
                 std::unordered_map<std::string, int> &index) {
  index.clear();
  for (int i = 0; i < static_cast<int>(names.size()); ++i) {
    // A duplicate name makes one of the two channels unreachable by name,
    // which is how a field silently stops being filled.
    if (!index.emplace(names[i], i).second) {
      throw std::runtime_error("ChannelTable(" + emulator + "): duplicate " +
                               what + " channel '" + names[i] + "' at index " +
                               std::to_string(i));
    }
  }
}

} // namespace

void ChannelTable::finalize() {
  build_index(m_inputs, "input", m_emulator_name, m_input_index);
  build_index(m_outputs, "output", m_emulator_name, m_output_index);

  m_input_from_output.assign(m_inputs.size(), -1);
  for (std::size_t i = 0; i < m_inputs.size(); ++i) {
    const auto it = m_output_index.find(m_inputs[i]);
    if (it != m_output_index.end()) {
      m_input_from_output[i] = it->second;
    }
  }

  // Every next-step forcing channel has to be a channel the model already
  // declares as an input; otherwise there is nothing to fill it from and the
  // appended block is whatever the buffer happened to hold.
  for (const auto &f : m_forcing) {
    if (m_input_index.find(f) == m_input_index.end()) {
      throw std::runtime_error("ChannelTable(" + m_emulator_name +
                               "): forcing channel '" + f +
                               "' is not one of the input channels");
    }
  }

  m_finalized = true;
}

void ChannelTable::check_finalized(const char *what) const {
  if (!m_finalized) {
    throw std::runtime_error("ChannelTable(" + m_emulator_name + "): " + what +
                             " before finalize()");
  }
}

int ChannelTable::input_index(const std::string &name) const {
  check_finalized("input_index");
  const auto it = m_input_index.find(name);
  return it == m_input_index.end() ? -1 : it->second;
}

int ChannelTable::output_index(const std::string &name) const {
  check_finalized("output_index");
  const auto it = m_output_index.find(name);
  return it == m_output_index.end() ? -1 : it->second;
}

int ChannelTable::require_input(const std::string &name) const {
  const int k = input_index(name);
  if (k < 0) {
    throw std::runtime_error("ChannelTable(" + m_emulator_name +
                             "): required input channel '" + name +
                             "' is not in this checkpoint");
  }
  return k;
}

int ChannelTable::require_output(const std::string &name) const {
  const int k = output_index(name);
  if (k < 0) {
    throw std::runtime_error("ChannelTable(" + m_emulator_name +
                             "): required output channel '" + name +
                             "' is not in this checkpoint");
  }
  return k;
}

const std::vector<int> &ChannelTable::input_from_output() const {
  check_finalized("input_from_output");
  return m_input_from_output;
}

ChannelMetadata ChannelTable::metadata(const std::string &name) const {
  const auto it = m_metadata.find(name);
  if (it != m_metadata.end()) {
    return it->second;
  }
  for (const auto &[prefix, meta] : m_metadata_prefix) {
    if (name.size() >= prefix.size() && name.compare(0, prefix.size(), prefix) == 0) {
      return meta;
    }
  }
  return {name, "unknown"};
}

} // namespace emulator
