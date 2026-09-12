// Catch2 v2 single header
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "ocean_forcing.hpp"

#include <stdexcept>
#include <vector>

using namespace emulator::ocn;

namespace {

// Three points is enough to see a per-point operation and cheap to write out.
constexpr std::size_t NPTS = 3;

std::vector<double> ones(double v) { return std::vector<double>(NPTS, v); }

} // namespace

TEST_CASE("the forcing channel list is the checkpoint's forcing block",
          "[forcing]") {
  const auto &names = forcing_channel_names();
  REQUIRE(names.size() == FORCING_COUNT);
  REQUIRE(names[FORCING_TAUX] == "TAUX");
  REQUIRE(names[FORCING_PREC] == "surface_precipitation_rate");
  REQUIRE(names[FORCING_SNOW] == "frozen_precipitation_rate");
  REQUIRE(names[FORCING_SHFLX] == "SHFLX");
}

TEST_CASE("the raw path converts nothing", "[forcing][raw]") {
  RawAtmForcingSource raw(NPTS);
  REQUIRE(raw.name() == "atm_raw");
  REQUIRE_FALSE(raw.available());

  // One sample: every channel a distinct value so a transposition shows up.
  std::vector<double> sample(FORCING_COUNT * NPTS);
  for (int c = 0; c < FORCING_COUNT; ++c) {
    for (std::size_t i = 0; i < NPTS; ++i) {
      sample[c * NPTS + i] = 10.0 * (c + 1);
    }
  }
  raw.accumulate(sample.data());
  raw.accumulate(sample.data());
  REQUIRE(raw.available());
  REQUIRE(raw.samples() == 2);

  std::vector<double> mean(FORCING_COUNT * NPTS);
  raw.interval_mean(mean.data());
  // These are the atmosphere emulator's own channels in its own units and
  // sign convention, so the interval mean is the only operation.
  for (int c = 0; c < FORCING_COUNT; ++c) {
    REQUIRE(mean[c * NPTS + 0] == Approx(10.0 * (c + 1)));
    REQUIRE(mean[c * NPTS + 2] == Approx(10.0 * (c + 1)));
  }

  raw.reset();
  REQUIRE_FALSE(raw.available());
}

TEST_CASE("the coupler path flips the six signs that need flipping",
          "[forcing][coupler]") {
  CouplerForcingSource cpl(NPTS);
  REQUIRE(cpl.name() == "coupler");

  const auto taux = ones(0.1);
  const auto tauy = ones(0.2);
  const auto prec = ones(3.0e-5);
  const auto snow = ones(1.0e-5);
  const auto flus = ones(400.0);
  const auto fsus = ones(30.0);
  const auto flds = ones(300.0);
  const auto fsds = ones(200.0);
  const auto lhflx = ones(80.0);
  const auto shflx = ones(15.0);

  cpl.accumulate(taux.data(), tauy.data(), prec.data(), snow.data(),
                 flus.data(), fsus.data(), flds.data(), fsds.data(),
                 lhflx.data(), shflx.data());
  REQUIRE(cpl.samples() == 1);

  std::vector<double> m(FORCING_COUNT * NPTS);
  cpl.interval_mean(m.data());

  // The coupler's surface fluxes are positive into the surface; the
  // emulator's upward fluxes and its stress-on-the-atmosphere are not.
  REQUIRE(m[FORCING_TAUX * NPTS] == Approx(-0.1));
  REQUIRE(m[FORCING_TAUY * NPTS] == Approx(-0.2));
  REQUIRE(m[FORCING_FLUS * NPTS] == Approx(-400.0));
  REQUIRE(m[FORCING_LHFLX * NPTS] == Approx(-80.0));
  REQUIRE(m[FORCING_SHFLX * NPTS] == Approx(-15.0));
  // ...and the three that keep their sign.
  REQUIRE(m[FORCING_FSUS * NPTS] == Approx(30.0));
  REQUIRE(m[FORCING_FLDS * NPTS] == Approx(300.0));
  REQUIRE(m[FORCING_FSDS * NPTS] == Approx(200.0));
  // Precipitation passes through by default: the checkpoint's own
  // normalization mean for this channel is in kg/m2/s, and dividing by the
  // density of fresh water would hand the network a thousandth of it.
  REQUIRE(m[FORCING_PREC * NPTS] == Approx(3.0e-5));
  REQUIRE(m[FORCING_SNOW * NPTS] == Approx(1.0e-5));
}

TEST_CASE("the coupler path clips negative precipitation", "[forcing][coupler]") {
  CouplerForcingSource cpl(NPTS);
  const auto z = ones(0.0);
  const auto neg = ones(-1.0e-6);
  cpl.accumulate(z.data(), z.data(), neg.data(), neg.data(), z.data(), z.data(),
                 z.data(), z.data(), z.data(), z.data());
  std::vector<double> m(FORCING_COUNT * NPTS);
  cpl.interval_mean(m.data());
  // A negative precipitation rate is noise, not a flux of water out of the
  // ocean, and the reference implementation forces it positive too.
  REQUIRE(m[FORCING_PREC * NPTS] == Approx(0.0));
  REQUIRE(m[FORCING_SNOW * NPTS] == Approx(0.0));
}

TEST_CASE("precip_scale exists for a checkpoint that wants a depth rate",
          "[forcing][coupler]") {
  CouplerForcingSource cpl(NPTS, 1.0 / 1000.0);
  const auto z = ones(0.0);
  const auto p = ones(2.0);
  cpl.accumulate(z.data(), z.data(), p.data(), p.data(), z.data(), z.data(),
                 z.data(), z.data(), z.data(), z.data());
  std::vector<double> m(FORCING_COUNT * NPTS);
  cpl.interval_mean(m.data());
  REQUIRE(m[FORCING_PREC * NPTS] == Approx(0.002));

  REQUIRE_THROWS_AS(CouplerForcingSource(NPTS, 0.0), std::runtime_error);
  REQUIRE_THROWS_AS(CouplerForcingSource(NPTS, -1.0), std::runtime_error);
}

TEST_CASE("the accumulated sums stay in the coupler's convention",
          "[forcing][coupler]") {
  // The sign flip belongs in interval_mean, not in accumulate: the running
  // sums are what a restart file holds, and they have to mean one thing.
  CouplerForcingSource cpl(NPTS);
  const auto z = ones(0.0);
  const auto lh = ones(80.0);
  cpl.accumulate(z.data(), z.data(), z.data(), z.data(), z.data(), z.data(),
                 z.data(), z.data(), lh.data(), z.data());
  const double *raw_sum = cpl.accumulator().sum("LHFLX");
  REQUIRE(raw_sum[0] == Approx(80.0)); // not -80
}

TEST_CASE("the two paths are compared channel by channel",
          "[forcing][compare]") {
  RawAtmForcingSource raw(NPTS);
  CouplerForcingSource cpl(NPTS);

  // Nothing to compare until both have samples.
  REQUIRE(compare_paths(raw, cpl, NPTS).empty());

  std::vector<double> rs(FORCING_COUNT * NPTS, 0.0);
  for (std::size_t i = 0; i < NPTS; ++i) {
    rs[FORCING_LHFLX * NPTS + i] = 68.0; // the emulator's own latent flux
  }
  raw.accumulate(rs.data());

  const auto z = ones(0.0);
  const auto lh = ones(-73.0); // coupler convention: into the surface
  cpl.accumulate(z.data(), z.data(), z.data(), z.data(), z.data(), z.data(),
                 z.data(), z.data(), lh.data(), z.data());

  const auto rows = compare_paths(raw, cpl, NPTS);
  REQUIRE(rows.size() == FORCING_COUNT);
  const auto &lhrow = rows[FORCING_LHFLX];
  REQUIRE(lhrow.channel == "LHFLX");
  REQUIRE(lhrow.raw == Approx(68.0));
  // The coupler's -73 into the surface is +73 upward in the emulator's
  // convention, so the two paths disagree by 5 W/m2 -- which is the whole
  // point of carrying both.
  REQUIRE(lhrow.coupler == Approx(73.0));
  REQUIRE(lhrow.diff() == Approx(-5.0));
}

TEST_CASE("a channel missed in a coupler step is refused", "[forcing]") {
  // CouplerForcingSource::accumulate takes all ten at once precisely so this
  // cannot happen through the public interface; reach into the accumulator
  // to prove the guard underneath is live.
  CouplerForcingSource cpl(NPTS);
  const auto v = ones(1.0);
  cpl.accumulator().add("LHFLX", v.data());
  REQUIRE_THROWS_AS(cpl.accumulator().end_sample(), std::runtime_error);
}

TEST_CASE("a mean with no samples is an error, not zeros", "[forcing]") {
  RawAtmForcingSource raw(NPTS);
  std::vector<double> m(FORCING_COUNT * NPTS);
  // Returning zeros would quietly hand the model a dead ocean.
  REQUIRE_THROWS_AS(raw.interval_mean(m.data()), std::runtime_error);
}
