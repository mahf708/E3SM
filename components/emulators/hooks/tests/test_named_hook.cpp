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
  NamedHook s(kContract, opts("shadow", "stub_pkg"));
  REQUIRE(s.provenance().find("NOT pinned") != std::string::npos); // stub_pkg lists no sha256
  NamedHook inert;
  REQUIRE_FALSE(inert.active());
}

TEST_CASE("package checks fail loudly at init", "[hooks]") {
  REQUIRE_THROWS_AS(NamedHook(kContract, opts("shadow", "bad_units_pkg")), HookError);
  REQUIRE_THROWS_AS(NamedHook(kContract, opts("shadow", "does_not_exist")), HookError);
  REQUIRE_THROWS_AS(NamedHook(kContract, opts("sideways", "stub_pkg")), HookError);
}

TEST_CASE("package param ranges: on_error decides; shadow never stops", "[hooks]") {
  {
    NamedHook h(kContract, opts("replace", "stub_pkg", "auto"));   // auto -> abort in replace
    fill(h, {1.0});
    h.set_param("dt", 300.0);                             // refused, but not here
    REQUIRE_THROWS_WITH(h.run(1), Catch::Contains("valid for dt in"));
    h.set_param("dt", 2.0);                               // back in range: usable again
    REQUIRE(h.run(1));
  }
  {
    NamedHook h(kContract, opts("shadow", "stub_pkg", "auto"));    // auto -> native in shadow
    fill(h, {1.0});
    h.set_param("dt", 300.0);
    REQUIRE_FALSE(h.run(1));                              // falls back, never throws
  }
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
  // (explicit on_error; see the "auto" test for the default)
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

TEST_CASE("the host's expected site@version is enforced", "[hooks]") {
  HookOptions o = opts("off", "stub_pkg");
  o.expect = "test.toy@2";
  REQUIRE_THROWS_WITH(NamedHook(kContract, o), Catch::Contains("expects test.toy@2"));
  o.expect = "test.toy@1";
  REQUIRE_NOTHROW(NamedHook(kContract, o));
}

TEST_CASE("on_error auto: shadow never stops the run, replace does", "[hooks][python]") {
  {
    NamedHook h(kContract, opts("shadow", "toy_pkg", "auto"));
    fill(h, {1.0, -500.0});
    REQUIRE_FALSE(h.run(2));
  }
  {
    NamedHook h(kContract, opts("replace", "toy_pkg", "auto"));
    fill(h, {1.0, -500.0});
    REQUIRE_THROWS_AS(h.run(2), HookError);
    REQUIRE(h.output("y").size() == 0); // rejected outputs are not readable
  }
}

TEST_CASE("max_fallbacks turns repeated fallbacks into an abort", "[hooks][python]") {
  HookOptions o = opts("replace", "toy_pkg", "native");
  o.max_fallbacks = 1;
  NamedHook h(kContract, o);
  fill(h, {1.0, -500.0});
  REQUIRE_FALSE(h.run(2));
  REQUIRE_THROWS_WITH(h.run(2), Catch::Contains("max_fallbacks"));
}

TEST_CASE("per-field dims: shaped arrays, per-column fields and masks", "[hooks][python]") {
  NamedHook h(F + "/column.yaml", opts("replace", "column_pkg"));
  REQUIRE(h.contract().has_dims);
  REQUIRE_THROWS_WITH(h.input("t"), Catch::Contains("set_dims"));
  h.set_dims({{"ncol", 3}, {"nlev", 4}});
  auto t = h.input("t");
  auto ts = h.input("tsfc");
  REQUIRE(t.size() == 12);
  REQUIRE(ts.size() == 3);
  REQUIRE_THROWS_AS(h.input("t", 5), HookError); // the host's count must match the dims
  REQUIRE_THROWS_WITH(h.run(7), Catch::Contains("batch dims give 12"));
  for (int i = 0; i < 3; ++i) {
    ts[i] = i == 1 ? -1.0 : 1.0;
    for (int k = 0; k < 4; ++k) t[i * 4 + k] = 10.0 * i + k; // last dim fastest
  }
  h.set_param("dt", 2.0);
  REQUIRE(h.run());
  REQUIRE(h.output("tend").size() == 12);
  REQUIRE(h.output("colsum").size() == 3);
  REQUIRE(h.output("tend")[4 + 2] == (12.0 - (-1.0)) * 2.0);
  REQUIRE(h.output("colsum")[0] == ((0 + 1 + 2 + 3) - 4 * 1.0) * 2.0);
  REQUIRE(h.output("ok")[1] == 0.0);
  REQUIRE(h.output("ok")[2] == 1.0);
}

TEST_CASE("per-field dims: a spectral site with five shapes (RRTMGP-like)", "[hooks][python]") {
  NamedHook h(F + "/spectral.yaml", opts("shadow", "spectral_pkg"));
  h.set_dims({{"ncol", 2}, {"nlay", 3}, {"nlev", 4}, {"ngpt", 5}});
  for (const char* n : {"p_lay", "t_lay", "vmr_h2o"}) {
    auto b = h.input(n);
    REQUIRE(b.size() == 6);
    std::fill(b.begin(), b.end(), std::string(n) == "p_lay" ? 5.0e4 : std::string(n) == "t_lay" ? 250.0 : 1e-3);
  }
  auto tl = h.input("t_lev");
  REQUIRE(tl.size() == 8);
  std::fill(tl.begin(), tl.end(), 260.0);
  auto ts = h.input("t_sfc");
  ts[0] = 150.0; ts[1] = 290.0;
  REQUIRE(h.run());
  REQUIRE(h.output("tau").size() == 2 * 3 * 5);
  REQUIRE(h.output("lev_src").size() == 2 * 4 * 5);
  REQUIRE(h.output("sfc_src").size() == 2 * 5);
  REQUIRE(h.output("ok")[0] == 0.0);
  REQUIRE(h.output("ok")[1] == 1.0);
  // tau(col 1, lay 2, g 4) = vmr * p/1e5 * g_4, g = linspace(0.1, 1, 5)
  REQUIRE(h.output("tau")[(1 * 3 + 2) * 5 + 4] == Approx(1e-3 * 0.5 * 1.0));
}

TEST_CASE("two packages with the same python module name are refused", "[hooks][python]") {
  NamedHook a(kContract, opts("shadow", "toy_pkg"));
  REQUIRE_THROWS_WITH(NamedHook(kContract, opts("shadow", "toy_dup_pkg")),
                      Catch::Contains("already loaded from package"));
}

TEST_CASE("inputs outside their contract range fail the batch", "[hooks][python]") {
  NamedHook h(kContract, opts("replace", "toy_pkg", "native"));
  fill(h, {1.0, 2.0});
  h.input("w", 2)[1] = 5.0e3; // above max
  REQUIRE_FALSE(h.run(2));
  REQUIRE(h.stats().fallbacks == 1);
  NamedHook a(kContract, opts("replace", "toy_pkg", "abort"));
  fill(a, {1.0, 2.0});
  a.input("w", 2)[0] = 5.0e3;
  REQUIRE_THROWS_WITH(a.run(2), Catch::Contains("input w out of its contract range"));
}

TEST_CASE("replace mode refuses an unpinned package; shadow allows it", "[hooks][python]") {
  REQUIRE_THROWS_WITH(NamedHook(F + "/spectral.yaml", opts("replace", "spectral_pkg")),
                      Catch::Contains("needs a pinned package"));
  REQUIRE_NOTHROW(NamedHook(F + "/spectral.yaml", opts("shadow", "spectral_pkg")));
}

TEST_CASE("max: .inf does not let an infinite output through", "[hooks][python]") {
  NamedHook h(F + "/toy_inf.yaml", opts("replace", "toy_pkg", "abort"));
  fill(h, {1.0e308});                 // y = x * dt = inf
  REQUIRE_THROWS_WITH(h.run(1), Catch::Contains("y is not finite"));
}

TEST_CASE("a failed call leaves no readable outputs, even after a size error", "[hooks][python]") {
  NamedHook h(F + "/column.yaml", opts("shadow", "column_pkg"));
  h.set_dims({{"ncol", 2}, {"nlev", 2}});
  for (auto n : {"t", "tsfc"}) { auto b = h.input(n); std::fill(b.begin(), b.end(), 1.0); }
  h.set_param("dt", 1.0);
  REQUIRE(h.run());
  REQUIRE(h.output("tend").size() == 4);
  REQUIRE_THROWS_AS(h.run(5), HookError);   // wrong count
  REQUIRE(h.output("tend").size() == 0);    // the previous outputs are no longer readable
}

TEST_CASE("python package: output range is checked", "[hooks][python]") {
  NamedHook h(kContract, opts("replace", "toy_pkg", "abort"));
  fill(h, {1.0e6});            // y = 2e6 > max
  REQUIRE_THROWS_AS(h.run(1), HookError);
}
#endif
