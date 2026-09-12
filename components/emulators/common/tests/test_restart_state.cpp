// Catch2 v2 single header
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "emulator_clock.hpp"
#include "flux_accumulator.hpp"
#include "restart_state.hpp"
#include "state_interpolator.hpp"

#include <stdexcept>
#include <vector>

using emulator::EmulatorClock;
using emulator::FluxAccumulator;
using emulator::MemoryRestartStore;
using emulator::RestartNotes;
using emulator::RestartTolerance;
using emulator::StateInterpolator;

TEST_CASE("the store round-trips arrays and integers", "[restart]") {
  MemoryRestartStore store;
  const std::vector<double> a{1.0, 2.0, 3.0};
  store.write_array("x", a.data(), a.size());
  store.write_int("n", 7);

  std::vector<double> out(3, -1.0);
  REQUIRE(store.read_array("x", out.data(), 3));
  REQUIRE(out == a);
  int n = 0;
  REQUIRE(store.read_int("n", n));
  REQUIRE(n == 7);

  REQUIRE_FALSE(store.read_array("nope", out.data(), 3));
  REQUIRE_FALSE(store.read_int("nope", n));

  // A wrong length is an error, not a partial read: a silently truncated
  // field is worse than a missing one.
  REQUIRE_THROWS_AS(store.read_array("x", out.data(), 2), std::runtime_error);
}

TEST_CASE("the clock survives a restart, guard included", "[restart][clock]") {
  EmulatorClock clock(432000);
  clock.tick(1800);
  clock.tick(1800);
  clock.record_advance(10106, 3600);

  MemoryRestartStore store;
  emulator::save_clock(store, "ocn_", clock);

  EmulatorClock fresh(432000);
  RestartNotes notes;
  emulator::load_clock(store, "ocn_", fresh, notes);
  REQUIRE(notes.empty());
  REQUIRE(fresh.elapsed() == 3600);
  REQUIRE(fresh.fraction() == Approx(3600.0 / 432000.0));
  // Keeping the guard across the restart is what stops the first call after
  // it from advancing the emulator a second time at the same model time.
  REQUIRE(fresh.already_advanced_at(10106, 3600));
}

TEST_CASE("a restart without the clock guard notes it and carries on",
          "[restart][clock]") {
  MemoryRestartStore store;
  EmulatorClock clock(3600);
  clock.tick(600);
  emulator::save_clock(store, "ocn_", clock);
  store.erase("ocn_last_advance_ymd");

  EmulatorClock fresh(3600);
  RestartNotes notes;
  emulator::load_clock(store, "ocn_", fresh, notes);
  REQUIRE(fresh.elapsed() == 600);
  REQUIRE(notes.size() == 1);
  // Costs at most one extra emulator step, so it is a note and not a throw.
  REQUIRE_FALSE(fresh.already_advanced_at(10101, 0));
}

TEST_CASE("both interpolation brackets survive a restart",
          "[restart][interp]") {
  StateInterpolator si(2, 3);
  const std::vector<double> first{1, 1, 1, 10, 10, 10};
  const std::vector<double> second{2, 2, 2, 20, 20, 20};
  si.set_both(first.data());
  si.advance(second.data());

  MemoryRestartStore store;
  emulator::save_interpolator(store, "ocn_state_", si);

  StateInterpolator fresh(2, 3);
  RestartNotes notes;
  emulator::load_interpolator(store, "ocn_state_", fresh, notes);
  REQUIRE(notes.empty());

  // The blend must be the same function of the clock as before, which is
  // only true if *both* brackets came back.
  std::vector<double> a(6);
  std::vector<double> b(6);
  si.blend(0.25, a.data());
  fresh.blend(0.25, b.data());
  REQUIRE(a == b);
  REQUIRE(b[0] == Approx(1.25));
}

TEST_CASE("a restart from a different checkpoint is refused",
          "[restart][interp]") {
  StateInterpolator eighty(80, 4);
  MemoryRestartStore store;
  emulator::save_interpolator(store, "ocn_state_", eighty);

  // Continuing an 80-channel run into a 44-channel emulator would read the
  // brackets as if the channels lined up.  They do not.
  StateInterpolator fortyfour(44, 4);
  RestartNotes notes;
  REQUIRE_THROWS_AS(
      emulator::load_interpolator(store, "ocn_state_", fortyfour, notes),
      std::runtime_error);
}

TEST_CASE("an accumulator's sums and sample count survive a restart",
          "[restart][accum]") {
  FluxAccumulator acc({"LHFLX", "SHFLX"}, 2);
  const std::vector<double> v{3.0, 5.0};
  for (int i = 0; i < 3; ++i) {
    acc.add("LHFLX", v.data());
    acc.add("SHFLX", v.data());
    acc.end_sample();
  }

  MemoryRestartStore store;
  emulator::save_accumulator(store, "ocn_acc_", acc);

  FluxAccumulator fresh({"LHFLX", "SHFLX"}, 2);
  RestartNotes notes;
  emulator::load_accumulator(store, "ocn_acc_", fresh,
                             RestartTolerance::REQUIRED, notes);
  REQUIRE(notes.empty());
  REQUIRE(fresh.samples() == 3);

  // A mid-interval restart that forgot these would drive the next emulator
  // step with a partial interval mean: no NaN, a few per cent wrong.
  std::vector<double> mean(2);
  fresh.mean("LHFLX", mean.data());
  REQUIRE(mean[0] == Approx(3.0));
  REQUIRE(mean[1] == Approx(5.0));
}

TEST_CASE("the sums are stored in the convention they were accumulated in",
          "[restart][accum]") {
  FluxAccumulator acc({"LHFLX"}, 1);
  const double v = 80.0;
  acc.add("LHFLX", &v);
  acc.end_sample();

  MemoryRestartStore store;
  emulator::save_accumulator(store, "a_", acc);
  double stored = 0.0;
  REQUIRE(store.read_array("a_LHFLX", &stored, 1));
  // Not -80: the sign flip belongs to mean(), so a restart file means one
  // thing regardless of which forcing path reads it.
  REQUIRE(stored == Approx(80.0));
}

TEST_CASE("an older restart missing an optional accumulator starts empty",
          "[restart][accum]") {
  FluxAccumulator acc({"TAUX", "TAUY"}, 2);
  MemoryRestartStore store; // written by a version that had no raw path

  RestartNotes notes;
  emulator::load_accumulator(store, "ocn_raw_", acc,
                             RestartTolerance::OPTIONAL, notes);
  // Self-consistent: no sums and no sample count, so the accumulator reads
  // as empty rather than as a partially filled interval.
  REQUIRE(acc.samples() == 0);
  REQUIRE(notes.size() == 3); // two channels plus the sample count
  std::vector<double> m(2);
  REQUIRE_THROWS_AS(acc.mean("TAUX", m.data()), std::runtime_error);
}

TEST_CASE("a required accumulator missing from the restart is fatal",
          "[restart][accum]") {
  FluxAccumulator acc({"TAUX"}, 2);
  MemoryRestartStore store;
  RestartNotes notes;
  REQUIRE_THROWS_AS(emulator::load_accumulator(store, "ocn_acc_", acc,
                                               RestartTolerance::REQUIRED,
                                               notes),
                    std::runtime_error);
}

TEST_CASE("a full component round trip reproduces the blend exactly",
          "[restart]") {
  // Everything an emulator component holds between coupler steps.
  EmulatorClock clock(432000);
  StateInterpolator state(3, 4);
  FluxAccumulator acc({"LHFLX", "SHFLX"}, 4);

  const std::vector<double> lo(12, 1.0);
  const std::vector<double> hi(12, 4.0);
  state.set_both(lo.data());
  state.advance(hi.data());
  const std::vector<double> f(4, 2.0);
  for (int i = 0; i < 17; ++i) {
    clock.tick(1800);
    acc.add("LHFLX", f.data());
    acc.add("SHFLX", f.data());
    acc.end_sample();
  }
  clock.record_advance(10111, 0);

  MemoryRestartStore store;
  emulator::save_clock(store, "p_", clock);
  emulator::save_interpolator(store, "p_state_", state);
  emulator::save_accumulator(store, "p_acc_", acc);

  EmulatorClock c2(432000);
  StateInterpolator s2(3, 4);
  FluxAccumulator a2({"LHFLX", "SHFLX"}, 4);
  RestartNotes notes;
  emulator::load_clock(store, "p_", c2, notes);
  emulator::load_interpolator(store, "p_state_", s2, notes);
  emulator::load_accumulator(store, "p_acc_", a2, RestartTolerance::REQUIRED,
                             notes);
  REQUIRE(notes.empty());

  std::vector<double> before(12);
  std::vector<double> after(12);
  state.blend(clock.fraction(), before.data());
  s2.blend(c2.fraction(), after.data());
  REQUIRE(before == after);

  std::vector<double> mb(4);
  std::vector<double> ma(4);
  acc.mean("LHFLX", mb.data());
  a2.mean("LHFLX", ma.data());
  REQUIRE(mb == ma);
  REQUIRE(c2.already_advanced_at(10111, 0));
}
