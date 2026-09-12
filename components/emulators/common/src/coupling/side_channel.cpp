/**
 * @file side_channel.cpp
 * @brief Implementation of the in-process side channels.
 */

#include "side_channel.hpp"

#include <algorithm>
#include <stdexcept>

namespace emulator {

namespace {

std::string shape_of(int n_channels, int nx, int ny) {
  return "[" + std::to_string(n_channels) + "," + std::to_string(ny) + "," +
         std::to_string(nx) + "]";
}

} // namespace

FieldSideChannel::FieldSideChannel(std::string name, int n_channels, int nx,
                                   int ny)
    : m_name(std::move(name)), m_n_channels(n_channels), m_nx(nx), m_ny(ny) {
  if (n_channels <= 0 || nx <= 0 || ny <= 0) {
    throw std::runtime_error("FieldSideChannel('" + m_name +
                             "'): shape must be positive, got " +
                             shape_of(n_channels, nx, ny));
  }
  m_data.assign(static_cast<std::size_t>(n_channels) * npts(), 0.0);
}

void FieldSideChannel::publish(const double *data, int n_channels, int nx,
                               int ny) {
  if (n_channels != m_n_channels || nx != m_nx || ny != m_ny) {
    throw std::runtime_error(
        "FieldSideChannel('" + m_name + "'): publishing " +
        shape_of(n_channels, nx, ny) + " into a channel shaped " +
        shape_of(m_n_channels, m_nx, m_ny) +
        ".  The point count alone matching is not enough -- a transposed "
        "grid would pass that and exchange the fields silently wrong.");
  }
  std::copy(data, data + m_data.size(), m_data.begin());
  m_valid = true;
  ++m_publish_count;
}

bool FieldSideChannel::available(int n_channels, int nx, int ny) const {
  return m_valid && n_channels == m_n_channels && nx == m_nx && ny == m_ny;
}

bool FieldSideChannel::read(double *out, int n_channels, int nx, int ny) const {
  if (!available(n_channels, nx, ny)) {
    return false;
  }
  std::copy(m_data.begin(), m_data.end(), out);
  return true;
}

SideChannelRegistry &SideChannelRegistry::instance() {
  // Function-local static, so the registry exists before any component's
  // constructor can reach for it.
  static SideChannelRegistry registry;
  return registry;
}

FieldSideChannel &SideChannelRegistry::get(const std::string &name,
                                           int n_channels, int nx, int ny) {
  const auto it = m_channels.find(name);
  if (it != m_channels.end()) {
    FieldSideChannel &ch = *it->second;
    if (ch.n_channels() != n_channels || ch.nx() != nx || ch.ny() != ny) {
      throw std::runtime_error(
          "SideChannelRegistry: '" + name + "' already exists shaped " +
          shape_of(ch.n_channels(), ch.nx(), ch.ny()) + ", asked for " +
          shape_of(n_channels, nx, ny) +
          ".  Two components disagree about what they are exchanging.");
    }
    return ch;
  }
  auto channel =
      std::make_unique<FieldSideChannel>(name, n_channels, nx, ny);
  FieldSideChannel &ref = *channel;
  m_channels.emplace(name, std::move(channel));
  return ref;
}

FieldSideChannel *SideChannelRegistry::find(const std::string &name) {
  const auto it = m_channels.find(name);
  return it == m_channels.end() ? nullptr : it->second.get();
}

const FieldSideChannel *
SideChannelRegistry::find(const std::string &name) const {
  const auto it = m_channels.find(name);
  return it == m_channels.end() ? nullptr : it->second.get();
}

std::vector<std::string> SideChannelRegistry::names() const {
  std::vector<std::string> out;
  out.reserve(m_channels.size());
  for (const auto &[k, _] : m_channels) {
    out.push_back(k);
  }
  return out;
}

} // namespace emulator
