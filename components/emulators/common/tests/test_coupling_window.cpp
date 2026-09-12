// Catch2 v2 single header
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "emulator_clock.hpp"
#include "flux_accumulator.hpp"
#include "mask_set.hpp"
#include "state_interpolator.hpp"

#include <stdexcept>
#include <vector>

using emulator::EmulatorClock;
using emulator::FluxAccumulator;
using emulator::MaskSet;
using emulator::StateInterpolator;

// ---------------------------------------------------------------- clock ----

TEST_CASE("the clock counts seconds rather than reading the calendar",
          "[coupling][clock]") {
  // Five days of emulator step against half-hour coupler steps: 240 of them.
  EmulatorClock clock(5 * 24 * 3600);
  REQUIRE(clock.model_dt() == 432000);

  for (int i = 0; i < 239; ++i) {
    REQUIRE_FALSE(clock.tick(1800));
  }
  REQUIRE(clock.fraction() == Approx(239.0 / 240.0));
  REQUIRE(clock.tick(1800)); // the 240th closes the interval
  REQUIRE(clock.fraction() == Approx(1.0));

  clock.begin_interval();
  REQUIRE(clock.elapsed() == 0);
  REQUIRE(clock.fraction() == Approx(0.0));
}

TEST_CASE("fraction never runs past the bracket it was computed for",
          "[coupling][clock]") {
  // A coupler step that does not divide the emulator step exactly.
  EmulatorClock clock(1000);
  REQUIRE_FALSE(clock.tick(400));
  REQUIRE_FALSE(clock.tick(400));
  REQUIRE(clock.tick(400)); // 1200 > 1000
  // Extrapolating past the upper bracket would be worse than clamping.
  REQUIRE(clock.fraction() == Approx(1.0));
}

TEST_CASE("the advance is idempotent in model time", "[coupling][clock]") {
  EmulatorClock clock(3600);
  REQUIRE_FALSE(clock.already_advanced_at(10101, 0));
  clock.record_advance(10101, 0);
  REQUIRE(clock.already_advanced_at(10101, 0));
  // The driver may call run() twice at one model time; advancing twice there
  // leaves the emulator permanently a step ahead of the coupler.
  REQUIRE_FALSE(clock.already_advanced_at(10101, 3600));
  REQUIRE_FALSE(clock.already_advanced_at(10102, 0));
}

TEST_CASE("the clock rejects nonsense", "[coupling][clock]") {
  REQUIRE_THROWS_AS(EmulatorClock(0), std::runtime_error);
  REQUIRE_THROWS_AS(EmulatorClock(-5), std::runtime_error);
  EmulatorClock clock(3600);
  REQUIRE_THROWS_AS(clock.tick(0), std::runtime_error);
  REQUIRE_THROWS_AS(clock.set_elapsed(-1), std::runtime_error);
  EmulatorClock unset;
  REQUIRE_THROWS_AS(unset.tick(1800), std::runtime_error);
}

// ---------------------------------------------------------- accumulator ----

TEST_CASE("the accumulator averages over the interval", "[coupling][accum]") {
  FluxAccumulator acc({"LHFLX", "SHFLX"}, 3);
  REQUIRE(acc.n_channels() == 2);
  REQUIRE(acc.npts() == 3);
  REQUIRE(acc.index("LHFLX") == 0);
  REQUIRE(acc.index("FLDS") == -1);

  const std::vector<double> a{1.0, 2.0, 3.0};
  const std::vector<double> b{10.0, 20.0, 30.0};
  for (int step = 0; step < 4; ++step) {
    acc.add("LHFLX", a.data());
    acc.add("SHFLX", b.data());
    acc.end_sample();
  }
  REQUIRE(acc.samples() == 4);

  std::vector<double> out(3);
  acc.mean("LHFLX", out.data());
  REQUIRE(out[0] == Approx(1.0));
  REQUIRE(out[2] == Approx(3.0));

  // The scale argument is where a sign flip or a unit conversion goes, so
  // the caller does not need a second pass over the field.
  acc.mean("SHFLX", out.data(), -1.0);
  REQUIRE(out[1] == Approx(-20.0));

  acc.reset();
  REQUIRE(acc.samples() == 0);
  REQUIRE_THROWS_AS(acc.mean("LHFLX", out.data()), std::runtime_error);
}

TEST_CASE("a channel missed in one step is caught, not averaged away",
          "[coupling][accum]") {
  FluxAccumulator acc({"LHFLX", "SHFLX"}, 2);
  const std::vector<double> v{1.0, 1.0};

  acc.add("LHFLX", v.data());
  // SHFLX was never added.  Left unchecked this makes its interval mean
  // short by one sample's worth: no NaN, no complaint, a few per cent wrong.
  REQUIRE_THROWS_AS(acc.end_sample(), std::runtime_error);

  bool named = false;
  try {
    FluxAccumulator a2({"LHFLX", "SHFLX"}, 2);
    a2.add("LHFLX", v.data());
    a2.end_sample();
  } catch (const std::runtime_error &e) {
    named = std::string(e.what()).find("SHFLX") != std::string::npos;
  }
  REQUIRE(named);
}

TEST_CASE("adding one channel twice in a step is caught", "[coupling][accum]") {
  FluxAccumulator acc({"LHFLX"}, 2);
  const std::vector<double> v{1.0, 1.0};
  acc.add("LHFLX", v.data());
  REQUIRE_THROWS_AS(acc.add("LHFLX", v.data()), std::runtime_error);
}

TEST_CASE("the running sums and sample count survive a restart round trip",
          "[coupling][accum]") {
  FluxAccumulator acc({"LHFLX"}, 2);
  const std::vector<double> v{2.0, 4.0};
  acc.add("LHFLX", v.data());
  acc.end_sample();
  acc.add("LHFLX", v.data());
  acc.end_sample();

  // What a restart file would hold.
  const std::vector<double> saved(acc.sum("LHFLX"), acc.sum("LHFLX") + 2);
  const int saved_n = acc.samples();

  FluxAccumulator fresh({"LHFLX"}, 2);
  std::copy(saved.begin(), saved.end(), fresh.sum("LHFLX"));
  fresh.set_samples(saved_n);

  std::vector<double> out(2);
  fresh.mean("LHFLX", out.data());
  REQUIRE(out[0] == Approx(2.0));
  REQUIRE(out[1] == Approx(4.0));
}

// --------------------------------------------------------- interpolator ----

TEST_CASE("the interpolator blends between the two brackets",
          "[coupling][interp]") {
  StateInterpolator si(2, 2); // two channels, two points
  const std::vector<double> zero{0.0, 0.0, 0.0, 0.0};
  const std::vector<double> ten{10.0, 10.0, 100.0, 100.0};

  si.set_both(zero.data());
  std::vector<double> out(4);
  si.blend(0.5, out.data());
  REQUIRE(out[0] == Approx(0.0));

  si.advance(ten.data());
  si.blend(0.0, out.data());
  REQUIRE(out[0] == Approx(0.0)); // lower bracket is the old upper
  si.blend(1.0, out.data());
  REQUIRE(out[0] == Approx(10.0));
  si.blend(0.25, out.data());
  REQUIRE(out[0] == Approx(2.5));
  REQUIRE(out[2] == Approx(25.0));

  // One channel at a time, for an export that only wants a few of eighty.
  std::vector<double> ch(2);
  si.blend_channel(0.5, 1, ch.data());
  REQUIRE(ch[0] == Approx(50.0));
}

TEST_CASE("advancing rolls the upper bracket down", "[coupling][interp]") {
  StateInterpolator si(1, 1);
  const double a = 1.0, b = 2.0, c = 3.0;
  si.set_both(&a);
  si.advance(&b);
  si.advance(&c);
  std::vector<double> out(1);
  si.blend(0.0, out.data());
  REQUIRE(out[0] == Approx(2.0)); // b became the lower bracket
  si.blend(1.0, out.data());
  REQUIRE(out[0] == Approx(3.0));
}

TEST_CASE("interpolation can be switched off as an ablation",
          "[coupling][interp]") {
  StateInterpolator si(1, 1);
  const double a = 0.0, b = 10.0;
  si.set_both(&a);
  si.advance(&b);
  si.set_interpolate(false);
  std::vector<double> out(1);
  // Holding the newest prediction flat is what the coupler used to see, and
  // the difference between the two answers "how much of this is smoothing?".
  si.blend(0.0, out.data());
  REQUIRE(out[0] == Approx(10.0));
  si.blend(0.5, out.data());
  REQUIRE(out[0] == Approx(10.0));
}

TEST_CASE("the interpolator rejects nonsense", "[coupling][interp]") {
  REQUIRE_THROWS_AS(StateInterpolator(0, 4), std::runtime_error);
  StateInterpolator si(2, 2);
  REQUIRE_THROWS_AS(si.lower_channel(2), std::runtime_error);
  StateInterpolator unset;
  const double x = 1.0;
  REQUIRE_THROWS_AS(unset.set_both(&x), std::runtime_error);
}

// -------------------------------------------------------------- masks ------

TEST_CASE("an export is bounded by its own channel's mask",
          "[coupling][mask]") {
  MaskSet masks(4);
  masks.set("ocean", std::vector<double>{1.0, 1.0, 1.0, 0.0});
  masks.set("sea_ice", std::vector<double>{1.0, 0.0, 0.0, 0.0});

  REQUIRE(masks.has("ocean"));
  REQUIRE_FALSE(masks.has("land"));
  REQUIRE(masks.count("ocean") == 3);
  REQUIRE(masks.count("sea_ice") == 1);

  // The defect this type exists for: exporting a sea-ice channel on the
  // ocean mask leaves ice in the two cells where the network was never
  // trained to predict any.
  std::vector<double> ifrac{0.9, 0.8, 0.7, 0.6};
  masks.apply("sea_ice", ifrac.data());
  REQUIRE(ifrac[0] == Approx(0.9));
  REQUIRE(ifrac[1] == Approx(0.0));
  REQUIRE(ifrac[2] == Approx(0.0));
  REQUIRE(ifrac[3] == Approx(0.0));

  // A land fill can be something other than zero -- a sea surface
  // temperature of 0 K makes the bulk flux scheme produce infinities long
  // before the coupler multiplies it by an ocean fraction of zero.
  std::vector<double> sst{300.0, 300.0, 300.0, 300.0};
  masks.apply("ocean", sst.data(), 271.35);
  REQUIRE(sst[2] == Approx(300.0));
  REQUIRE(sst[3] == Approx(271.35));
}

TEST_CASE("a missing mask names the masks that exist", "[coupling][mask]") {
  MaskSet masks(2);
  masks.set("ocean", std::vector<double>{1.0, 1.0});
  REQUIRE_THROWS_AS(masks.get("sea_ice"), std::runtime_error);
  bool listed = false;
  try {
    masks.get("sea_ice");
  } catch (const std::runtime_error &e) {
    listed = std::string(e.what()).find("ocean") != std::string::npos;
  }
  REQUIRE(listed);

  // Falling back to a wider mask is defensible once, loudly -- so it is a
  // named operation rather than a silent default.
  masks.alias("sea_ice", "ocean");
  REQUIRE(masks.count("sea_ice") == 2);

  REQUIRE_THROWS_AS(masks.set("bad", std::vector<double>{1.0}),
                    std::runtime_error);
  REQUIRE(masks.to_string().find("ocean=2") != std::string::npos);
}
