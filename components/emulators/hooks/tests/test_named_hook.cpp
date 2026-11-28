#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "named_hook.hpp"
#include "sha256.hpp"

#include <cmath>
#include <string>
#include <vector>

using namespace e3sm::hooks;

namespace {
const std::string F = HOOKS_FIXTURE_DIR;
const std::string kContract = F + "/toy.yaml";
HookOptions opts(const std::string& mode, const std::string& pkg,
                 const std::string& on_error = "abort") {
  return HookOptions{mode, F + "/" + pkg, on_error, HOOKS_SITE_PACKAGES};
}
void fill(NamedHook& h, const std::vector<double>& x) {
  auto bx = h.input("x", x.size());
  auto bw = h.input("w", x.size());
  for (std::size_t i = 0; i < x.size(); ++i) { bx[i] = x[i]; bw[i] = 10.0 + i; }
  h.set_param("dt", 2.0);
}
} // namespace

TEST_CASE("sha256 matches FIPS test vector", "[hooks]") {
  const std::string abc = "abc";
  REQUIRE(sha256_bytes({abc.begin(), abc.end()}) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST_CASE("contract keeps file order, units and ranges", "[hooks]") {
  auto c = Contract::from_yaml(kContract);
  REQUIRE(c.key() == "test.toy@1");
  REQUIRE(c.inputs.size() == 2);
  REQUIRE(c.inputs[0].name == "x");
  REQUIRE(c.inputs[1].name == "w");
  REQUIRE(c.params[0].units == "s");
  REQUIRE(c.outputs[0].name == "y");
  REQUIRE(*c.outputs[0].max == 1.0e6);
  REQUIRE(c.masks == std::vector<std::string>{"valid"});
}

TEST_CASE("mode off loads nothing", "[hooks]") {
  NamedHook h(kContract, opts("off", "does_not_exist"));
  REQUIRE_FALSE(h.active());
  REQUIRE(h.provenance() == "test.toy@1 mode=off");
  NamedHook inert;
  REQUIRE_FALSE(inert.active());
}

TEST_CASE("package checks fail loudly at init", "[hooks]") {
  REQUIRE_THROWS_AS(NamedHook(kContract, opts("shadow", "bad_units_pkg")), HookError);
  REQUIRE_THROWS_AS(NamedHook(kContract, opts("shadow", "does_not_exist")), HookError);
  REQUIRE_THROWS_AS(NamedHook(kContract, opts("sideways", "stub_pkg")), HookError);
}

TEST_CASE("package param ranges are enforced", "[hooks]") {
  NamedHook h(kContract, opts("replace", "stub_pkg"));
  REQUIRE_NOTHROW(h.set_param("dt", 2.0));
  REQUIRE_THROWS_WITH(h.set_param("dt", 300.0), Catch::Contains("valid for dt in"));
}

TEST_CASE("stub backend runs the whole path", "[hooks]") {
  NamedHook h(kContract, opts("replace", "stub_pkg"));
  REQUIRE(h.mode() == Mode::Replace);
  fill(h, {1.0, 2.0, 3.0});
  REQUIRE(h.run(3));
  REQUIRE(h.output("y").size() == 3);
  REQUIRE(h.output("valid")[0] == 0.0);
  REQUIRE_THROWS_AS(h.input("nope", 3), HookError);
}

#ifdef HOOKS_HAVE_PYTHON
TEST_CASE("python package: values, masks, params, provenance", "[hooks][python]") {
  NamedHook h(kContract, opts("shadow", "toy_pkg"));
  fill(h, {-1.0, 0.0, 3.0});
  REQUIRE(h.run(3));
  REQUIRE(h.output("y")[2] == 6.0);
  REQUIRE(h.output("z")[1] == 11.0);
  REQUIRE(h.output("valid")[0] == 0.0);
  REQUIRE(h.output("valid")[2] == 1.0);
  REQUIRE(h.provenance().find("sha256=") != std::string::npos);
  // empty batch is legal
  fill(h, {});
  REQUIRE(h.run(0));
  REQUIRE(h.stats().calls == 2);
}

TEST_CASE("python package: NaN aborts or falls back, never silently", "[hooks][python]") {
  {
    NamedHook h(kContract, opts("replace", "toy_pkg", "abort"));
    fill(h, {1.0, -500.0});
    REQUIRE_THROWS_AS(h.run(2), HookError);
  }
  {
    NamedHook h(kContract, opts("replace", "toy_pkg", "native"));
    fill(h, {1.0, -500.0});
    REQUIRE_FALSE(h.run(2));
    REQUIRE(h.output("valid")[0] == 0.0); // masks zeroed: host commits native
    REQUIRE(h.stats().fallbacks == 1);
  }
}

TEST_CASE("python package: an unwritten output is caught", "[hooks][python]") {
  NamedHook h(kContract, opts("replace", "forget_pkg", "abort"));
  fill(h, {1.0, 2.0});
  REQUIRE_THROWS_WITH(h.run(2), Catch::Contains("z is not finite"));
}

TEST_CASE("python package: an exception honours on_error", "[hooks][python]") {
  {
    NamedHook h(kContract, opts("replace", "toy_pkg", "abort"));
    fill(h, {1.0, -999.0});
    REQUIRE_THROWS_WITH(h.run(2), Catch::Contains("backend raised"));
  }
  {
    NamedHook h(kContract, opts("replace", "toy_pkg", "native"));
    fill(h, {1.0, -999.0});
    REQUIRE_FALSE(h.run(2));
    REQUIRE(h.output("y")[0] == 0.0);
    REQUIRE(h.stats().fallbacks == 1);
  }
}

TEST_CASE("a failed run leaves no stale output span", "[hooks][python]") {
  NamedHook h(kContract, opts("shadow", "toy_pkg"));
  fill(h, {1.0, 2.0, 3.0, 4.0});
  REQUIRE(h.run(4));
  REQUIRE_THROWS_AS(h.run(100), HookError); // inputs have 4 points
  REQUIRE(h.output("y").size() == 0);
}

TEST_CASE("python package: output range is checked", "[hooks][python]") {
  NamedHook h(kContract, opts("replace", "toy_pkg", "abort"));
  fill(h, {1.0e6});            // y = 2e6 > max
  REQUIRE_THROWS_AS(h.run(1), HookError);
}
#endif
