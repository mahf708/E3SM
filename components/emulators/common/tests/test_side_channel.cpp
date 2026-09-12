// Catch2 v2 single header
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "side_channel.hpp"

#include <stdexcept>
#include <vector>

using emulator::FieldSideChannel;
using emulator::SideChannelRegistry;

TEST_CASE("a channel round-trips a published block", "[sidechannel]") {
  FieldSideChannel ch("flux", 2, 4, 3);
  REQUIRE(ch.name() == "flux");
  REQUIRE(ch.npts() == 12);
  REQUIRE_FALSE(ch.valid());
  REQUIRE(ch.publish_count() == 0);
  REQUIRE_FALSE(ch.available(2, 4, 3));

  std::vector<double> data(24);
  for (std::size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<double>(i);
  }
  ch.publish(data.data(), 2, 4, 3);
  REQUIRE(ch.valid());
  REQUIRE(ch.publish_count() == 1);
  REQUIRE(ch.available(2, 4, 3));

  std::vector<double> out(24, -1.0);
  REQUIRE(ch.read(out.data(), 2, 4, 3));
  REQUIRE(out == data);
}

TEST_CASE("a transposed grid does not pass as a matching point count",
          "[sidechannel]") {
  FieldSideChannel ch("flux", 1, 4, 3);
  std::vector<double> data(12, 1.0);
  // 4x3 and 3x4 agree on npts.  Accepting that is how two components
  // exchange transposed fields that are finite, in range and wrong.
  REQUIRE_THROWS_AS(ch.publish(data.data(), 1, 3, 4), std::runtime_error);
  REQUIRE_FALSE(ch.available(1, 3, 4));

  std::vector<double> out(12, -1.0);
  ch.publish(data.data(), 1, 4, 3);
  REQUIRE_FALSE(ch.read(out.data(), 1, 3, 4));
  REQUIRE(out[0] == -1.0); // untouched
}

TEST_CASE("a wrong channel count does not pass either", "[sidechannel]") {
  FieldSideChannel ch("flux", 2, 2, 2);
  std::vector<double> data(8, 1.0);
  REQUIRE_THROWS_AS(ch.publish(data.data(), 1, 2, 2), std::runtime_error);
  REQUIRE_FALSE(ch.available(3, 2, 2));
}

TEST_CASE("publications are counted so a consumer can see a fresh one",
          "[sidechannel]") {
  FieldSideChannel ch("flux", 1, 2, 1);
  const std::vector<double> a{1.0, 2.0};
  const std::vector<double> b{3.0, 4.0};
  ch.publish(a.data(), 1, 2, 1);
  const int first = ch.publish_count();
  ch.publish(b.data(), 1, 2, 1);
  REQUIRE(ch.publish_count() == first + 1);

  std::vector<double> out(2);
  ch.read(out.data(), 1, 2, 1);
  REQUIRE(out[0] == Approx(3.0));

  ch.invalidate();
  REQUIRE_FALSE(ch.valid());
  REQUIRE_FALSE(ch.available(1, 2, 1));
  // The shape survives invalidation; only the contents are gone.
  REQUIRE(ch.n_channels() == 1);
  REQUIRE(ch.publish_count() == first + 1);
}

TEST_CASE("a degenerate shape is refused", "[sidechannel]") {
  REQUIRE_THROWS_AS(FieldSideChannel("x", 0, 2, 2), std::runtime_error);
  REQUIRE_THROWS_AS(FieldSideChannel("x", 1, 0, 2), std::runtime_error);
  REQUIRE_THROWS_AS(FieldSideChannel("x", 1, 2, -1), std::runtime_error);
}

TEST_CASE("the registry creates on first use and returns the same channel",
          "[sidechannel][registry]") {
  auto &reg = SideChannelRegistry::instance();
  reg.clear();

  REQUIRE(reg.find("flux") == nullptr);
  FieldSideChannel &a = reg.get("flux", 3, 4, 2);
  FieldSideChannel &b = reg.get("flux", 3, 4, 2);
  REQUIRE(&a == &b);
  REQUIRE(reg.find("flux") == &a);
  REQUIRE(reg.names().size() == 1);

  // Two components disagreeing about the shape of what they exchange is a
  // wiring bug, not something to paper over by reallocating.
  REQUIRE_THROWS_AS(reg.get("flux", 3, 2, 4), std::runtime_error);
  REQUIRE_THROWS_AS(reg.get("flux", 4, 4, 2), std::runtime_error);

  reg.clear();
  REQUIRE(reg.find("flux") == nullptr);
}

TEST_CASE("a consumer-only run sees nothing published",
          "[sidechannel][registry]") {
  auto &reg = SideChannelRegistry::instance();
  reg.clear();
  // The ordinary case for an ocean emulator under EAM: the producing
  // component is not in this run at all, and a false here is the answer, not
  // an error.
  REQUIRE(reg.find(emulator::side_channels::ATM_OCN_FLUX()) == nullptr);
  reg.clear();
}
