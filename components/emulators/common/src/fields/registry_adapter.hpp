/**
 * @file registry_adapter.hpp
 * @brief A component's FieldSets, presented to the C++ coupler API.
 */

#ifndef E3SM_EMULATOR_FIELDS_REGISTRY_ADAPTER_HPP
#define E3SM_EMULATOR_FIELDS_REGISTRY_ADAPTER_HPP

#include <span>
#include <string>
#include <vector>

#include <field_registry.hpp>

#include "coupler_binding.hpp"
#include "field_set.hpp"

namespace emulator {
namespace fields {

/**
 * @brief The E3SMComponent coupling calls, implemented over FieldSets.
 *
 * The same fields a component binds to MCT attribute vectors through
 * CouplerBinding can be handed to `e3sm::coupler` through this, with no
 * change to the component's storage: a FieldSet field is already the
 * `std::span<double>` a `FieldBuffer` carries.  A component that wants to
 * satisfy `e3sm::coupler::E3SMComponent` holds one of these and forwards
 * populate_registry, configure_coupling, export_fields and import_fields to
 * it.
 *
 * Adapted from `CouplingAdapter` in the coupler API's own tests, with
 * storage owned by FieldSets and errors that name the field.
 */
class RegistryAdapter {
public:
  using FieldID = e3sm::coupler::FieldID;

  /// Both FieldSets must outlive the adapter; the specs are copied.
  RegistryAdapter(std::string component, FieldSet &imports,
                  std::vector<FieldSpec> import_specs, FieldSet &exports,
                  std::vector<FieldSpec> export_specs);

  /// Register every spec'd field, imports and exports, under `component`.
  void populate_registry(e3sm::coupler::FieldRegistry &registry);

  /// The ids the coupler will exchange, in the order it will pass buffers.
  void configure_coupling(std::span<const FieldID> export_ids,
                          std::span<const FieldID> import_ids);

  void export_fields(std::span<e3sm::coupler::ExportBuffer> buffers) const;
  void import_fields(std::span<const e3sm::coupler::ImportBuffer> buffers);

private:
  struct Registered {
    FieldID id;
    std::string name;
    std::span<double> data;
  };

  static std::vector<Registered>
  resolve(const std::vector<Registered> &known,
          std::span<const FieldID> ids, const char *what);

  std::string m_component;
  FieldSet *m_imports;
  FieldSet *m_exports;
  std::vector<FieldSpec> m_import_specs;
  std::vector<FieldSpec> m_export_specs;
  std::vector<Registered> m_registered_imports;
  std::vector<Registered> m_registered_exports;
  std::vector<Registered> m_active_imports;
  std::vector<Registered> m_active_exports;
};

} // namespace fields
} // namespace emulator

#endif // E3SM_EMULATOR_FIELDS_REGISTRY_ADAPTER_HPP
