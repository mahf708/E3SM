// Catch2 v2 single header
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "channel_registry.hpp"
#include "channel_table.hpp"

#include <stdexcept>

using emulator::ChannelRegistry;
using emulator::ChannelTable;
using emulator::RegisterChannelTable;

namespace {

// A miniature version of a real layout: two static inputs, two forcings,
// three prognostic channels that are both consumed and produced.
ChannelTable build_toy() {
  ChannelTable t("Toy", 3600);
  t.add_input("LANDFRAC");
  t.add_input("sea_surface_fraction");
  t.add_input("TAUX");
  t.add_input("LHFLX");
  t.add_input("sst");
  t.add_input("salinity_0");
  t.add_input("salinity_1");

  t.add_output("sst");
  t.add_output("salinity_0");
  t.add_output("salinity_1");

  t.add_forcing("TAUX");
  t.add_forcing("LHFLX");

  t.add_metadata("sst", "sea surface temperature", "K");
  t.add_metadata_prefix("salinity_", "coarsened potential salinity", "g/kg");
  t.finalize();
  return t;
}

} // namespace

TEST_CASE("channel table reports its shape", "[channels]") {
  const ChannelTable t = build_toy();
  REQUIRE(t.emulator_name() == "Toy");
  REQUIRE(t.model_dt() == 3600);
  REQUIRE(t.n_inputs() == 7);
  REQUIRE(t.n_outputs() == 3);
  REQUIRE(t.n_forcing() == 2);
  // The tensor handed to the model carries the forcing block twice: once as
  // state, once appended as next-step forcing.
  REQUIRE(t.n_tensor_inputs() == 9);
}

TEST_CASE("channel lookup distinguishes absent from present", "[channels]") {
  const ChannelTable t = build_toy();
  REQUIRE(t.input_index("LANDFRAC") == 0);
  REQUIRE(t.input_index("sst") == 4);
  REQUIRE(t.output_index("sst") == 0);

  // Absence is an answer, not an error...
  REQUIRE(t.input_index("TAUY") == -1);
  REQUIRE(t.output_index("TAUX") == -1);
  // ...until the caller says it is required.
  REQUIRE_THROWS_AS(t.require_input("TAUY"), std::runtime_error);
  REQUIRE_THROWS_AS(t.require_output("TAUX"), std::runtime_error);
  REQUIRE(t.require_input("sst") == 4);
}

TEST_CASE("the carry-forward map is derived from the names", "[channels]") {
  const ChannelTable t = build_toy();
  const auto &from = t.input_from_output();
  REQUIRE(from.size() == 7);
  // Static inputs and fluxes have to be supplied by the component.
  REQUIRE(from[0] == -1); // LANDFRAC
  REQUIRE(from[1] == -1); // sea_surface_fraction
  REQUIRE(from[2] == -1); // TAUX
  REQUIRE(from[3] == -1); // LHFLX
  // The prognostic block carries itself forward from the previous prediction.
  REQUIRE(from[4] == 0); // sst        <- output sst
  REQUIRE(from[5] == 1); // salinity_0 <- output salinity_0
  REQUIRE(from[6] == 2); // salinity_1 <- output salinity_1
}

TEST_CASE("metadata falls back from exact name to prefix to unknown",
          "[channels]") {
  const ChannelTable t = build_toy();
  REQUIRE(t.metadata("sst").units == "K");
  REQUIRE(t.metadata("salinity_1").long_name == "coarsened potential salinity");
  REQUIRE(t.metadata("salinity_1").units == "g/kg");
  // Nothing declared: the name is its own long_name, and the units are
  // honestly unknown rather than silently wrong.
  REQUIRE(t.metadata("TAUX").long_name == "TAUX");
  REQUIRE(t.metadata("TAUX").units == "unknown");
}

TEST_CASE("a duplicate channel name is fatal", "[channels]") {
  ChannelTable t("Dup", 60);
  t.add_input("sst");
  t.add_input("sst");
  t.add_output("sst");
  // Two channels of one name make the second unreachable by name, which is
  // how a field silently stops being filled.
  REQUIRE_THROWS_AS(t.finalize(), std::runtime_error);
}

TEST_CASE("a forcing channel must also be an input", "[channels]") {
  ChannelTable t("BadForcing", 60);
  t.add_input("sst");
  t.add_output("sst");
  t.add_forcing("TAUX"); // never declared as an input
  REQUIRE_THROWS_AS(t.finalize(), std::runtime_error);
}

TEST_CASE("queries before finalize() are refused", "[channels]") {
  ChannelTable t("Unfinalized", 60);
  t.add_input("sst");
  t.add_output("sst");
  REQUIRE_THROWS_AS(t.input_index("sst"), std::runtime_error);
  REQUIRE_THROWS_AS(t.input_from_output(), std::runtime_error);
  t.finalize();
  REQUIRE(t.input_index("sst") == 0);
}

TEST_CASE("the registry resolves a name to a table", "[channels]") {
  auto &reg = ChannelRegistry::instance();
  reg.add("Toy/ocn", build_toy);

  REQUIRE(reg.has("Toy/ocn"));
  REQUIRE_FALSE(reg.has("Toy/atm"));

  const ChannelTable t = reg.get("Toy", "ocn");
  REQUIRE(t.n_outputs() == 3);

  // A second registration under the same key would mean whichever
  // translation unit initialized last silently wins.
  REQUIRE_THROWS_AS(reg.add("Toy/ocn", build_toy), std::runtime_error);

  // The usual cause of a miss is a namelist typo, so the message lists what
  // is actually available.
  REQUIRE_THROWS_AS(reg.get("Toy", "lnd"), std::runtime_error);
  bool listed = false;
  try {
    reg.get("Toy", "lnd");
  } catch (const std::runtime_error &e) {
    listed = std::string(e.what()).find("Toy/ocn") != std::string::npos;
  }
  REQUIRE(listed);
}

TEST_CASE("a builder that forgets finalize() still yields a usable table",
          "[channels]") {
  auto &reg = ChannelRegistry::instance();
  reg.add("Raw/ocn", [] {
    ChannelTable t("Raw", 120);
    t.add_input("sst");
    t.add_output("sst");
    return t; // no finalize()
  });
  const ChannelTable t = reg.get("Raw/ocn");
  REQUIRE(t.is_finalized());
  REQUIRE(t.input_index("sst") == 0);
}
