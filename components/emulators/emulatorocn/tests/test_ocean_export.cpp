// Catch2 v2 single header
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "channel_registry.hpp"
#include "channel_table.hpp"
#include "ocean_export.hpp"
#include "samudra_channels.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

using emulator::ChannelRegistry;
using emulator::ChannelTable;
using emulator::MaskSet;
using namespace emulator::ocn;

namespace {

constexpr int NX = 4;
constexpr int NY = 3;
constexpr std::size_t NPTS = NX * NY;

/// The real Samudra table, so the test is bound to the actual channel names.
ChannelTable samudra_table() {
  link_samudra_channels();
  return ChannelRegistry::instance().get("SamudrACE-E3SMv3", "ocn");
}

std::vector<double> lats() { return {-45.0, 0.0, 45.0}; }

/// A state with each exported channel set to a recognisable constant.
std::vector<double> make_state(const ChannelTable &t, double sst, double sss,
                               double u, double v, double ssh, double ifrac) {
  std::vector<double> s(static_cast<std::size_t>(t.n_outputs()) * NPTS, 0.0);
  auto fill = [&](const char *name, double value) {
    const int k = t.require_output(name);
    for (std::size_t i = 0; i < NPTS; ++i) {
      s[static_cast<std::size_t>(k) * NPTS + i] = value;
    }
  };
  fill("sst", sst);
  fill("salinityCoarsened_0", sss);
  fill("velocityZonalCoarsened_0", u);
  fill("velocityMeridionalCoarsened_0", v);
  fill("ssh", ssh);
  fill("ocean_sea_ice_fraction", ifrac);
  return s;
}

} // namespace

TEST_CASE("the export resolves the surface channels it needs", "[export]") {
  const ChannelTable t = samudra_table();
  OceanSurfaceExport ex(t, NX, NY, lats());
  REQUIRE(ex.npts() == NPTS);
  REQUIRE(ex.has_sea_ice());
}

TEST_CASE("a checkpoint without the surface state is refused", "[export]") {
  ChannelTable t("Sparse", 3600);
  t.add_input("sst");
  t.add_output("sst"); // and nothing else
  t.finalize();
  // A silent -1 here would export a 0 K sea surface to the atmosphere.
  REQUIRE_THROWS_AS(OceanSurfaceExport(t, NX, NY, lats()), std::runtime_error);
}

TEST_CASE("the grid has to be consistent with the latitudes", "[export]") {
  const ChannelTable t = samudra_table();
  REQUIRE_THROWS_AS(OceanSurfaceExport(t, NX, NY, std::vector<double>{0.0}),
                    std::runtime_error);
  REQUIRE_THROWS_AS(OceanSurfaceExport(t, 0, NY, lats()), std::runtime_error);
}

TEST_CASE("land gets a finite physical value, not zero", "[export]") {
  const ChannelTable t = samudra_table();
  OceanSurfaceExport ex(t, NX, NY, lats());

  MaskSet masks(NPTS);
  std::vector<double> ocean(NPTS, 1.0);
  ocean[0] = 0.0; // one land cell
  masks.set(OCEAN_MASK_NAME(), ocean);
  masks.set(SEA_ICE_MASK_NAME(), std::vector<double>(NPTS, 1.0));

  const auto state = make_state(t, 300.0, 35.0, 0.5, -0.5, 0.2, 0.3);
  OceanSurfaceFields out;
  ex.extract(state.data(), masks, out);

  REQUIRE(out.sst[1] == Approx(300.0));
  // Zero would make the saturation humidity infinite in the bulk flux
  // scheme, which runs before the coupler weights by ocean fraction.
  REQUIRE(out.sst[0] == Approx(ex.land_fill.sst));
  REQUIRE(out.sst[0] > 200.0);
  REQUIRE(out.sss[0] == Approx(ex.land_fill.sss));
  REQUIRE(out.ifrac[0] == Approx(0.0));
}

TEST_CASE("the surface state is clamped to something physical", "[export]") {
  const ChannelTable t = samudra_table();
  OceanSurfaceExport ex(t, NX, NY, lats());
  MaskSet masks(NPTS);
  masks.set(OCEAN_MASK_NAME(), std::vector<double>(NPTS, 1.0));
  masks.set(SEA_ICE_MASK_NAME(), std::vector<double>(NPTS, 1.0));

  // Below freezing, negative salinity, out-of-range ice fraction.
  const auto state = make_state(t, 100.0, -5.0, 0.0, 0.0, 0.0, 1.7);
  OceanSurfaceFields out;
  ex.extract(state.data(), masks, out);
  REQUIRE(out.sst[0] == Approx(ex.bounds.sst_min));
  REQUIRE(out.sss[0] == Approx(0.0));
  REQUIRE(out.ifrac[0] == Approx(1.0));

  const auto salty = make_state(t, 300.0, 999.0, 0.0, 0.0, 0.0, -0.4);
  ex.extract(salty.data(), masks, out);
  REQUIRE(out.sss[0] == Approx(ex.bounds.sss_max));
  REQUIRE(out.ifrac[0] == Approx(0.0));
}

TEST_CASE("the ice fraction is bounded by the sea-ice mask, not the ocean mask",
          "[export][mask]") {
  const ChannelTable t = samudra_table();
  OceanSurfaceExport ex(t, NX, NY, lats());

  MaskSet masks(NPTS);
  masks.set(OCEAN_MASK_NAME(), std::vector<double>(NPTS, 1.0));
  // The tighter footprint the ice channel was actually trained under.
  std::vector<double> ice(NPTS, 0.0);
  ice[0] = 1.0;
  ice[1] = 1.0;
  masks.set(SEA_ICE_MASK_NAME(), ice);

  // The network emits a large ice fraction everywhere, including the
  // tropics, because outside its mask its output is a number and not a
  // prediction.
  const auto state = make_state(t, 302.0, 35.0, 0.0, 0.0, 0.0, 0.9);
  OceanSurfaceFields out;
  ex.extract(state.data(), masks, out);

  REQUIRE(out.ifrac[0] == Approx(0.9));
  REQUIRE(out.ifrac[1] == Approx(0.9));
  // The cells the coupler would otherwise have frozen.
  for (std::size_t k = 2; k < NPTS; ++k) {
    REQUIRE(out.ifrac[k] == Approx(0.0));
  }

  // Without a sea-ice mask at all, the ocean mask is the documented
  // fallback -- and it is exactly the defect, which is why the component
  // warns when it takes this path.
  MaskSet wide(NPTS);
  wide.set(OCEAN_MASK_NAME(), std::vector<double>(NPTS, 1.0));
  ex.extract(state.data(), wide, out);
  REQUIRE(out.ifrac[NPTS - 1] == Approx(0.9));
}

TEST_CASE("the SSH slope is periodic in longitude", "[export][ssh]") {
  const ChannelTable t = samudra_table();
  OceanSurfaceExport ex(t, NX, NY, lats());
  MaskSet masks(NPTS);
  masks.set(OCEAN_MASK_NAME(), std::vector<double>(NPTS, 1.0));
  masks.set(SEA_ICE_MASK_NAME(), std::vector<double>(NPTS, 1.0));

  // A zonal ramp that wraps: 0, 1, 2, 3 along each row.
  auto state = make_state(t, 300.0, 35.0, 0.0, 0.0, 0.0, 0.0);
  const int kssh = t.require_output("ssh");
  for (int j = 0; j < NY; ++j) {
    for (int i = 0; i < NX; ++i) {
      state[static_cast<std::size_t>(kssh) * NPTS + j * NX + i] = i;
    }
  }
  OceanSurfaceFields out;
  ex.extract(state.data(), masks, out);

  // Interior cells see a centred difference of (i+1)-(i-1) = 2.
  const double interior = out.dhdx[1 * NX + 1];
  REQUIRE(interior > 0.0);
  REQUIRE(out.dhdx[1 * NX + 2] == Approx(interior));
  // A ramp that does not actually wrap has a step at the seam, and a
  // periodic centred difference reports it: i=0 sees ssh[1]-ssh[3] = -2 and
  // i=3 sees ssh[0]-ssh[2] = -2, so both wrap points are equal to each other
  // and opposite in sign to the interior.  Finite, symmetric, no NaN -- and
  // the point is that the stencil wraps at all rather than reading past the
  // end of the row.
  REQUIRE(out.dhdx[1 * NX + 0] == Approx(out.dhdx[1 * NX + 3]));
  REQUIRE(out.dhdx[1 * NX + 0] == Approx(-interior));
  REQUIRE(std::isfinite(out.dhdx[1 * NX + 0]));

  // A meridional ramp gives a finite dhdy at the row adjacent to the edge.
  for (int j = 0; j < NY; ++j) {
    for (int i = 0; i < NX; ++i) {
      state[static_cast<std::size_t>(kssh) * NPTS + j * NX + i] = j;
    }
  }
  ex.extract(state.data(), masks, out);
  REQUIRE(std::isfinite(out.dhdy[1 * NX + 1]));
  REQUIRE(out.dhdy[1 * NX + 1] > 0.0);
}

TEST_CASE("the slope is zero over land", "[export][ssh]") {
  const ChannelTable t = samudra_table();
  OceanSurfaceExport ex(t, NX, NY, lats());
  MaskSet masks(NPTS);
  std::vector<double> ocean(NPTS, 1.0);
  ocean[5] = 0.0;
  masks.set(OCEAN_MASK_NAME(), ocean);
  masks.set(SEA_ICE_MASK_NAME(), std::vector<double>(NPTS, 1.0));

  const auto state = make_state(t, 300.0, 35.0, 0.0, 0.0, 1.0, 0.0);
  OceanSurfaceFields out;
  ex.extract(state.data(), masks, out);
  REQUIRE(out.dhdx[5] == Approx(0.0));
  REQUIRE(out.dhdy[5] == Approx(0.0));
}

TEST_CASE("a mask of the wrong size is refused", "[export][mask]") {
  const ChannelTable t = samudra_table();
  OceanSurfaceExport ex(t, NX, NY, lats());
  MaskSet masks(NPTS - 1);
  masks.set(OCEAN_MASK_NAME(), std::vector<double>(NPTS - 1, 1.0));
  const auto state = make_state(t, 300.0, 35.0, 0.0, 0.0, 0.0, 0.0);
  OceanSurfaceFields out;
  REQUIRE_THROWS_AS(ex.extract(state.data(), masks, out), std::runtime_error);
}
