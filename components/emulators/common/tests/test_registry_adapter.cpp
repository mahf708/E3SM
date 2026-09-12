// Catch2 v2 single header
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "coupler_binding.hpp"
#include "field_set.hpp"
#include "registry_adapter.hpp"

#include <components.hpp>
#include <field_registry.hpp>

#include <string_view>
#include <vector>

namespace emulator {
namespace fields {
namespace test {

using e3sm::coupler::ExportBuffer;
using e3sm::coupler::FieldID;
using e3sm::coupler::FieldRegistry;
using e3sm::coupler::ImportBuffer;

namespace {

/**
 * The smallest component written against FieldSets: SST out, heat flux in,
 * SST = 270 + flux / 100.  Its storage is the FieldSets and nothing else,
 * and the four coupling calls are one-line forwards.
 */
class FieldSetOcean {
public:
  explicit FieldSetOcean(std::size_t ncols)
      : m_imports(ncols), m_exports(ncols),
        m_adapter("ocn", m_imports, {{"Foxx_swnet", Need::Required, "W m-2"}},
                  m_exports, {{"So_t", Need::Required, "K"}}) {
    m_imports.add("Foxx_swnet");
    m_exports.add("So_t", 271.0);
  }

  static constexpr std::string_view name() { return "ocn"; }

  void populate_registry(FieldRegistry &registry) {
    m_adapter.populate_registry(registry);
  }
  void configure_coupling(std::span<const FieldID> export_ids,
                          std::span<const FieldID> import_ids) {
    m_adapter.configure_coupling(export_ids, import_ids);
  }
  void run() {
    const auto flux = m_imports.get("Foxx_swnet");
    auto sst = m_exports.get("So_t");
    for (std::size_t i = 0; i < sst.size(); ++i) {
      sst[i] = 270.0 + flux[i] / 100.0;
    }
  }
  void export_fields(std::span<ExportBuffer> buffers) const {
    m_adapter.export_fields(buffers);
  }
  void import_fields(std::span<const ImportBuffer> buffers) {
    m_adapter.import_fields(buffers);
  }

  FieldSet &imports() { return m_imports; }
  FieldSet &exports() { return m_exports; }

private:
  FieldSet m_imports;
  FieldSet m_exports;
  RegistryAdapter m_adapter;
};

} // namespace

TEST_CASE("A FieldSet component satisfies the coupler's component concept",
          "[fields][registry]") {
  STATIC_REQUIRE(e3sm::coupler::E3SMComponent<FieldSetOcean>);
}

TEST_CASE("Fields reach the C++ coupler's buffers by id, both ways",
          "[fields][registry]") {
  FieldSetOcean ocn(3);
  e3sm::coupler::AnyComponent any(ocn);

  FieldRegistry registry;
  any.populate_registry(registry);
  FieldID sst = registry.get_id("ocn", "So_t");
  FieldID flux = registry.get_id("ocn", "Foxx_swnet");
  REQUIRE(registry.get(sst).attributes.units == "K");
  REQUIRE(registry.get(flux).size == 3);

  std::vector<FieldID> export_ids{sst};
  std::vector<FieldID> import_ids{flux};
  any.configure_coupling(export_ids, import_ids);

  // What the coupler would do: hand the component its import, run it, and
  // collect the export.
  const std::vector<double> flux_in{100.0, 200.0, 300.0};
  std::vector<ImportBuffer> imports{{flux, flux_in}};
  any.import_fields(imports);
  any.run();

  std::vector<double> sst_out(3, -1.0);
  std::vector<ExportBuffer> exports{{sst, sst_out}};
  any.export_fields(exports);
  REQUIRE(sst_out == std::vector<double>{271.0, 272.0, 273.0});
}

TEST_CASE("One FieldSet serves MCT and the C++ coupler at once",
          "[fields][registry]") {
  // The design claim: a component's storage does not change when it moves
  // from the MCT seam to the C++ coupler.  Bind the same export FieldSet to
  // an attribute vector and to the registry, and check both see one value.
  FieldSetOcean ocn(2);
  const auto o2x = FieldList::parse("So_u:So_t");
  CouplerBinding mct(CouplerBinding::Direction::Export, ocn.exports(),
                     {{"So_t"}}, o2x);

  FieldRegistry registry;
  ocn.populate_registry(registry);
  const std::vector<FieldID> export_ids{registry.get_id("ocn", "So_t")};
  const std::vector<FieldID> no_ids;
  ocn.configure_coupling(export_ids, no_ids);

  ocn.exports().get("So_t")[1] = 290.5;

  std::vector<double> av(4, -1.0);
  AttrVectView view(av.data(), o2x, 2, 2);
  mct.push(view);

  std::vector<double> buffer(2, -1.0);
  std::vector<ExportBuffer> exports{{export_ids[0], buffer}};
  ocn.export_fields(exports);

  REQUIRE(view.at(1, 1) == 290.5);
  REQUIRE(buffer[1] == 290.5);
}

TEST_CASE("The adapter names the field when a buffer does not match",
          "[fields][registry]") {
  FieldSetOcean ocn(3);
  FieldRegistry registry;
  ocn.populate_registry(registry);
  const FieldID sst = registry.get_id("ocn", "So_t");
  const FieldID flux = registry.get_id("ocn", "Foxx_swnet");

  SECTION("an id registered in the other role") {
    const std::vector<FieldID> export_ids{flux};
    const std::vector<FieldID> no_ids;
    REQUIRE_THROWS_WITH(ocn.configure_coupling(export_ids, no_ids),
                        Catch::Contains("export field id") &&
                            Catch::Contains("in that role"));
  }

  SECTION("a buffer of the wrong length") {
    const std::vector<FieldID> export_ids{sst};
    const std::vector<FieldID> no_ids;
    ocn.configure_coupling(export_ids, no_ids);
    std::vector<double> short_buffer(2);
    std::vector<ExportBuffer> exports{{sst, short_buffer}};
    REQUIRE_THROWS_WITH(ocn.export_fields(exports),
                        Catch::Contains("'So_t'") &&
                            Catch::Contains("3 points") &&
                            Catch::Contains("with 2 points"));
  }
}

TEST_CASE("A spec without units is refused by the registry",
          "[fields][registry]") {
  FieldSet imports(1);
  FieldSet exports(1);
  exports.add("So_t");
  RegistryAdapter adapter("ocn", imports, {}, exports, {{"So_t"}});
  FieldRegistry registry;
  REQUIRE_THROWS_WITH(adapter.populate_registry(registry),
                      Catch::Contains("units"));
}

} // namespace test
} // namespace fields
} // namespace emulator
