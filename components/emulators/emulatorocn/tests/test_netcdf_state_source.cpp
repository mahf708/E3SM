// Catch2 v2 single header
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "netcdf_state_source.hpp"
#include "ocean_state_source.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

using emulator::ocn::NetcdfStateSource;
using emulator::ocn::OceanStateSource;

namespace {

// The fixture grid, as fixtures/make_netcdf_fixture.py writes it.
constexpr int NX = 4; // lon, the fast index
constexpr int NY = 3; // lat, the slow index
constexpr std::size_t NPTS = static_cast<std::size_t>(NX) * NY;

std::string fixture(const char *name) {
  return std::string(EMULATOR_TEST_NETCDF_FIXTURE_DIR) + "/" + name;
}

/// The value the fixture's `sst` carries at (j, i): 100*j + i.  A transposed
/// read, or a row off by one, disagrees in the first few elements.
double expected_ramp(int j, int i) {
  return 100.0 * static_cast<double>(j) + static_cast<double>(i);
}

NetcdfStateSource open_good() {
  return NetcdfStateSource(fixture("ic_good.nc"), NX, NY);
}

} // namespace

TEST_CASE("opening a well-formed initial condition succeeds") {
  NetcdfStateSource src = open_good();

  CHECK(src.nx() == NX);
  CHECK(src.ny() == NY);
  // The description is what the component quotes in every error message about
  // the initial condition, so it has to name the file.
  CHECK(src.description().find("ic_good.nc") != std::string::npos);
  CHECK(src.description().find("lat") != std::string::npos);
  CHECK(src.description().find("lon") != std::string::npos);
}

TEST_CASE("a file that does not exist throws from the constructor") {
  // Not a read_field returning false: a missing file is a configuration
  // mistake, and it is found when the component is configured.
  CHECK_THROWS_AS(NetcdfStateSource(fixture("no_such_file.nc"), NX, NY),
                  std::runtime_error);
  try {
    NetcdfStateSource(fixture("no_such_file.nc"), NX, NY);
  } catch (const std::runtime_error &e) {
    const std::string what(e.what());
    CHECK(what.find("no_such_file.nc") != std::string::npos);
  }
}

TEST_CASE("a grid mismatch throws, and names both shapes") {
  // NX and NY swapped: the same cell count, which is exactly why this check
  // exists rather than an element-count check somewhere downstream.
  try {
    NetcdfStateSource(fixture("ic_good.nc"), NY, NX);
    FAIL("a transposed grid was accepted");
  } catch (const std::runtime_error &e) {
    const std::string what(e.what());
    CHECK(what.find("3x4") != std::string::npos);
    CHECK(what.find("4x3") != std::string::npos);
  }

  // And a plainly wrong resolution.
  CHECK_THROWS_AS(NetcdfStateSource(fixture("ic_good.nc"), 360, 180),
                  std::runtime_error);
}

TEST_CASE("alternate horizontal dimension names are recognised") {
  SECTION("y and x") {
    NetcdfStateSource src(fixture("ic_xy.nc"), NX, NY);
    std::vector<double> f(NPTS, -1.0);
    REQUIRE(src.read_field("sst", f.data(), NPTS));
    CHECK(f[0] == expected_ramp(0, 0));
    CHECK(f[NPTS - 1] == expected_ramp(NY - 1, NX - 1));
  }

  SECTION("dimensions named nothing recognisable fall back to the last two") {
    NetcdfStateSource src(fixture("ic_nodimnames.nc"), NX, NY);
    std::vector<double> f(NPTS, -1.0);
    REQUIRE(src.read_field("sst", f.data(), NPTS));
    CHECK(f[0] == expected_ramp(0, 0));
  }

  SECTION("and the fallback still validates the shape") {
    CHECK_THROWS_AS(NetcdfStateSource(fixture("ic_nodimnames.nc"), NY, NX),
                    std::runtime_error);
  }
}

TEST_CASE("a double field reads with the right values in j*nx+i order") {
  NetcdfStateSource src = open_good();
  std::vector<double> f(NPTS, -1.0);
  REQUIRE(src.read_field("sst", f.data(), NPTS));

  // Longitude fastest, which is what netCDF's row-major (lat, lon) gives and
  // what the component indexes.  Checked cell by cell rather than at the
  // corners: a transpose of a 3x4 field agrees at [0] and nowhere else.
  for (int j = 0; j < NY; ++j) {
    for (int i = 0; i < NX; ++i) {
      CHECK(f[static_cast<std::size_t>(j) * NX + i] == expected_ramp(j, i));
    }
  }
}

TEST_CASE("an absent variable returns false rather than throwing") {
  NetcdfStateSource src = open_good();
  std::vector<double> f(NPTS, 42.0);

  CHECK_FALSE(src.has_field("mask_ocean_sea_ice_fraction"));
  CHECK_FALSE(src.read_field("mask_ocean_sea_ice_fraction", f.data(), NPTS));
  // And the buffer is untouched, so a caller that ignores the return value
  // does not get half a field.
  CHECK(f[0] == 42.0);

  CHECK(src.has_field("mask_2d"));
  CHECK(src.read_field("mask_2d", f.data(), NPTS));
}

TEST_CASE("a float32 variable converts to double") {
  NetcdfStateSource src = open_good();
  std::vector<double> f(NPTS, -1.0);
  REQUIRE(src.read_field("ssh", f.data(), NPTS));
  // Halves, so float32 holds them exactly and this needs no tolerance.
  for (std::size_t k = 0; k < NPTS; ++k) {
    CHECK(f[k] == 0.5 * static_cast<double>(k));
  }
}

TEST_CASE("an integer variable converts to double") {
  NetcdfStateSource src = open_good();
  std::vector<double> f(NPTS, -1.0);
  REQUIRE(src.read_field("mask_int", f.data(), NPTS));
  for (int i = 0; i < NX; ++i) {
    CHECK(f[static_cast<std::size_t>(i)] == 0.0); // row 0 is "land"
    CHECK(f[static_cast<std::size_t>(NX) + i] == 1.0);
  }
  CHECK(src.last_nonfinite_count() == 0);
}

TEST_CASE("a singleton leading dimension is tolerated") {
  NetcdfStateSource src = open_good();
  std::vector<double> f(NPTS, -1.0);

  SECTION("time=1") {
    REQUIRE(src.read_field("timed", f.data(), NPTS));
    CHECK(f[0] == expected_ramp(0, 0));
    CHECK(f[NPTS - 1] == expected_ramp(NY - 1, NX - 1));
  }

  SECTION("sample=1 and time=1") {
    REQUIRE(src.read_field("sampled", f.data(), NPTS));
    CHECK(f[NX + 2] == expected_ramp(1, 2));
  }
}

TEST_CASE("NaN is left exactly as the file has it by default") {
  NetcdfStateSource src = open_good();
  REQUIRE_FALSE(src.has_nan_fill());

  std::vector<double> f(NPTS, -1.0);
  REQUIRE(src.read_field("with_nan", f.data(), NPTS));

  // The three cells the fixture makes NaN: (0,0), (1,2), (2,3).
  CHECK(std::isnan(f[0]));
  CHECK(std::isnan(f[static_cast<std::size_t>(NX) + 2]));
  CHECK(std::isnan(f[static_cast<std::size_t>(2) * NX + 3]));
  // Everything else is the value it had.
  CHECK(f[1] == expected_ramp(0, 1));
  CHECK(f[NX] == expected_ramp(1, 0));

  // Counted even though nothing was replaced: "this field is 25% NaN" is what
  // a caller wants in a log line whichever policy it chose.
  CHECK(src.last_nonfinite_count() == 3);
  CHECK(src.nonfinite_count("with_nan") == 3);
  CHECK(src.nonfinite_count("sst") == 0);
  CHECK(src.nonfinite_report().find("with_nan") != std::string::npos);
}

TEST_CASE("NaN is replaced when a fill is set, and the count is right") {
  NetcdfStateSource src = open_good();
  src.set_nan_fill(0.0);
  REQUIRE(src.has_nan_fill());
  CHECK(src.nan_fill() == 0.0);

  std::vector<double> f(NPTS, -1.0);
  REQUIRE(src.read_field("with_nan", f.data(), NPTS));

  for (std::size_t k = 0; k < NPTS; ++k) {
    CHECK(std::isfinite(f[k]));
  }
  CHECK(f[0] == 0.0);
  CHECK(f[static_cast<std::size_t>(NX) + 2] == 0.0);
  CHECK(f[static_cast<std::size_t>(2) * NX + 3] == 0.0);
  CHECK(f[1] == expected_ramp(0, 1)); // finite values are not touched
  CHECK(src.last_nonfinite_count() == 3);

  SECTION("a fill other than zero") {
    src.set_nan_fill(-9.0);
    REQUIRE(src.read_field("with_nan", f.data(), NPTS));
    CHECK(f[0] == -9.0);
    CHECK(src.last_nonfinite_count() == 3);
  }

  SECTION("and the policy can be turned back off") {
    src.clear_nan_fill();
    REQUIRE_FALSE(src.has_nan_fill());
    REQUIRE(src.read_field("with_nan", f.data(), NPTS));
    CHECK(std::isnan(f[0]));
    CHECK(src.last_nonfinite_count() == 3);
  }

  SECTION("a field with no NaN is reported as such") {
    REQUIRE(src.read_field("sst", f.data(), NPTS));
    CHECK(src.last_nonfinite_count() == 0);
  }
}

TEST_CASE("a variable of the wrong shape throws") {
  NetcdfStateSource src = open_good();
  std::vector<double> f(NPTS, -1.0);

  SECTION("transposed: (lon, lat) rather than (lat, lon)") {
    // The subtle one.  Same element count, plausible numbers, and silently
    // reordering it would be indistinguishable downstream from not having to.
    try {
      src.read_field("transposed", f.data(), NPTS);
      FAIL("a (lon, lat) variable was read as (lat, lon)");
    } catch (const std::runtime_error &e) {
      const std::string what(e.what());
      CHECK(what.find("transposed") != std::string::npos);
      CHECK(what.find("lat") != std::string::npos);
    }
  }

  SECTION("a leading dimension with more than one sample") {
    CHECK_THROWS_AS(src.read_field("manytimes", f.data(), NPTS),
                    std::runtime_error);
  }

  SECTION("a 1-D variable") {
    CHECK_THROWS_AS(src.read_field("just_lat", f.data(), NPTS),
                    std::runtime_error);
  }

  SECTION("a type that is not a number") {
    try {
      src.read_field("label", f.data(), NPTS);
      FAIL("a char variable was read as a field");
    } catch (const std::runtime_error &e) {
      const std::string what(e.what());
      CHECK(what.find("label") != std::string::npos);
      CHECK(what.find("char") != std::string::npos);
    }
  }
}

TEST_CASE("asking for the wrong number of points throws") {
  // Not `false`: the caller and the file disagree about the grid, which is a
  // mistake in the component's configuration and not a missing channel.
  NetcdfStateSource src = open_good();
  std::vector<double> f(NPTS + 5, -1.0);
  CHECK_THROWS_AS(src.read_field("sst", f.data(), NPTS + 5),
                  std::runtime_error);
}

TEST_CASE("it is usable through the OceanStateSource interface") {
  // Which is the whole point: EmulatorOcn::load_initial_state() holds a base
  // pointer and cannot tell this from a MemoryStateSource.
  NetcdfStateSource concrete = open_good();
  OceanStateSource &src = concrete;

  std::vector<double> f(NPTS, -1.0);
  CHECK(src.description().find("ic_good.nc") != std::string::npos);
  CHECK(src.read_field("mask_2d", f.data(), NPTS));
  CHECK_FALSE(src.read_field("not_a_channel", f.data(), NPTS));
}
