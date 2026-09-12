/**
 * @file registry_adapter.cpp
 * @brief Implementation of RegistryAdapter.
 */

#include "registry_adapter.hpp"

#include <algorithm>
#include <stdexcept>

namespace emulator {
namespace fields {

RegistryAdapter::RegistryAdapter(std::string component, FieldSet &imports,
                                 std::vector<FieldSpec> import_specs,
                                 FieldSet &exports,
                                 std::vector<FieldSpec> export_specs)
    : m_component(std::move(component)), m_imports(&imports),
      m_exports(&exports), m_import_specs(std::move(import_specs)),
      m_export_specs(std::move(export_specs)) {}

void RegistryAdapter::populate_registry(
    e3sm::coupler::FieldRegistry &registry) {
  using e3sm::coupler::FieldRole;
  using e3sm::coupler::RegisteredField;

  auto register_all = [&](const std::vector<FieldSpec> &specs, FieldSet &set,
                          FieldRole role, std::vector<Registered> &out) {
    out.clear();
    for (const auto &spec : specs) {
      auto data = set.get(spec.name);
      RegisteredField field;
      field.role = role;
      field.component = m_component;
      field.attributes.name = spec.name;
      field.attributes.units = spec.units;
      field.size = data.size();
      out.push_back({registry.register_field(std::move(field)), spec.name,
                     data});
    }
  };

  register_all(m_import_specs, *m_imports, FieldRole::Import,
               m_registered_imports);
  register_all(m_export_specs, *m_exports, FieldRole::Export,
               m_registered_exports);
}

std::vector<RegistryAdapter::Registered>
RegistryAdapter::resolve(const std::vector<Registered> &known,
                         std::span<const FieldID> ids, const char *what) {
  std::vector<Registered> out;
  out.reserve(ids.size());
  for (const auto id : ids) {
    const auto it = std::ranges::find_if(
        known, [id](const Registered &r) { return r.id == id; });
    if (it == known.end()) {
      throw std::invalid_argument(
          std::string("The coupler asked to ") + what + " field id " +
          std::to_string(id) +
          ", which this component did not register in that role.");
    }
    out.push_back(*it);
  }
  return out;
}

void RegistryAdapter::configure_coupling(std::span<const FieldID> export_ids,
                                         std::span<const FieldID> import_ids) {
  m_active_exports = resolve(m_registered_exports, export_ids, "export");
  m_active_imports = resolve(m_registered_imports, import_ids, "import");
}

void RegistryAdapter::export_fields(
    std::span<e3sm::coupler::ExportBuffer> buffers) const {
  if (buffers.size() != m_active_exports.size()) {
    throw std::invalid_argument(
        m_component + ": " + std::to_string(buffers.size()) +
        " export buffers for " + std::to_string(m_active_exports.size()) +
        " configured exports.");
  }
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    const auto &local = m_active_exports[i];
    auto &remote = buffers[i];
    if (remote.id != local.id || remote.data.size() != local.data.size()) {
      throw std::invalid_argument(
          m_component + ": export buffer " + std::to_string(i) +
          " does not match field '" + local.name + "' (id " +
          std::to_string(local.id) + ", " + std::to_string(local.data.size()) +
          " points); got id " + std::to_string(remote.id) + " with " +
          std::to_string(remote.data.size()) + " points.");
    }
    std::ranges::copy(local.data, remote.data.begin());
  }
}

void RegistryAdapter::import_fields(
    std::span<const e3sm::coupler::ImportBuffer> buffers) {
  if (buffers.size() != m_active_imports.size()) {
    throw std::invalid_argument(
        m_component + ": " + std::to_string(buffers.size()) +
        " import buffers for " + std::to_string(m_active_imports.size()) +
        " configured imports.");
  }
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    auto &local = m_active_imports[i];
    const auto &remote = buffers[i];
    if (remote.id != local.id || remote.data.size() != local.data.size()) {
      throw std::invalid_argument(
          m_component + ": import buffer " + std::to_string(i) +
          " does not match field '" + local.name + "' (id " +
          std::to_string(local.id) + ", " + std::to_string(local.data.size()) +
          " points); got id " + std::to_string(remote.id) + " with " +
          std::to_string(remote.data.size()) + " points.");
    }
    std::ranges::copy(remote.data, local.data.begin());
  }
}

} // namespace fields
} // namespace emulator
