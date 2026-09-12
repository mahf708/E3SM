// Catch2 v2 single header
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "channel_registry.hpp"
#include "inference_backend.hpp"
#include "ocn.hpp"
#include "restart_state.hpp"

#include <fstream>
#include <cstdio>

#include <memory>
#include <stdexcept>
#include <vector>

using emulator::ChannelRegistry;
using emulator::ChannelTable;

using emulator::EmulatorOcn;
using emulator::OceanConfig;
using namespace emulator::ocn;

namespace {

constexpr int NX = 4;
constexpr int NY = 3;
constexpr std::size_t NPTS = NX * NY;
constexpr int CPL_DT = 1800;          ///< half an hour
constexpr int SAMUDRA_DT = 432000;    ///< five days
constexpr int STEPS_PER_INTERVAL = SAMUDRA_DT / CPL_DT; ///< 240

/**
 * @brief A scripted model: every output channel becomes its input value plus
 *        a fixed increment.
 *
 * Enough to prove the state really flows input -> model -> brackets ->
 * blend -> coupler, with an answer known in closed form.
 */
class RampBackend : public emulator::inference::InferenceBackend {
public:
  RampBackend(const emulator::inference::InferenceConfig &cfg,
              const emulator::inference::InferenceContext &ctx, double step,
              int n_out)
      : InferenceBackend(cfg, ctx), m_step(step), m_n_out(n_out) {}

  std::string name() const override { return "ramp"; }
  int calls() const { return m_calls; }

protected:
  void init_impl() override {}
  void final_impl() override {}

  bool infer_impl(const emulator::inference::TensorMap &inputs,
                  emulator::inference::TensorMap &outputs) override {
    ++m_calls;
    const double *in = inputs.begin()->cdata();
    double *out = outputs.begin()->data();
    const int n_in = static_cast<int>(inputs.begin()->dim(1));
    // The state block of the input tensor sits after the twelve static and
    // forcing channels, in output order -- which is the layout the channel
    // table's carry-forward map produced.
    const int offset = n_in - m_n_out - 10; // 10 appended next-step forcings
    for (int c = 0; c < m_n_out; ++c) {
      for (std::size_t i = 0; i < NPTS; ++i) {
        out[c * NPTS + i] = in[(offset + c) * NPTS + i] + m_step;
      }
    }
    return true;
  }

private:
  double m_step;
  int m_n_out;
  int m_calls = 0;
};

EmulatorGridDesc make_grid(std::vector<int> &gids, std::vector<double> &lat,
                           std::vector<double> &lon) {
  gids.resize(NPTS);
  lat.resize(NPTS);
  lon.resize(NPTS);
  const double rowlat[NY] = {-45.0, 0.0, 45.0};
  for (int j = 0; j < NY; ++j) {
    for (int i = 0; i < NX; ++i) {
      const std::size_t k = static_cast<std::size_t>(j) * NX + i;
      gids[k] = static_cast<int>(k) + 1;
      lat[k] = rowlat[j];
      lon[k] = 360.0 * i / NX;
    }
  }
  EmulatorGridDesc g{};
  g.nx = NX;
  g.ny = NY;
  g.num_local_cols = static_cast<int>(NPTS);
  g.num_global_cols = static_cast<int>(NPTS);
  g.col_gids = gids.data();
  g.lat = lat.data();
  g.lon = lon.data();
  g.area = nullptr;
  return g;
}

/// A complete, plausible initial condition for the Samudra ocean table.
std::shared_ptr<MemoryStateSource> make_ic(const ChannelTable &t,
                                           bool with_ice_mask = true) {
  auto src = std::make_shared<MemoryStateSource>(NPTS, "test fixture");
  src->set_constant("mask_2d", 1.0);
  if (with_ice_mask) {
    std::vector<double> ice(NPTS, 0.0);
    ice[0] = 1.0;
    src->set("mask_ocean_sea_ice_fraction", ice);
  }
  src->set_constant("LANDFRAC", 0.0);
  src->set_constant("sea_surface_fraction", 1.0);
  for (const auto &name : t.outputs()) {
    // A recognisable, physical-ish value per channel family.
    double v = 0.0;
    if (name == "sst") {
      v = 300.0;
    } else if (name.rfind("salinityCoarsened_", 0) == 0) {
      v = 35.0;
    } else if (name.rfind("temperatureCoarsened_", 0) == 0) {
      v = 10.0;
    } else if (name == "ocean_sea_ice_fraction") {
      v = 0.25;
    }
    src->set_constant(name, v);
  }
  return src;
}

struct Harness {
  std::vector<int> gids;
  std::vector<double> lat, lon;
  std::shared_ptr<RampBackend> backend;
  std::unique_ptr<EmulatorOcn> ocean;
};

Harness build(double ramp_step = 1.0, const char *forcing = "atm_raw",
              bool with_ice_mask = true) {
  Harness h;
  h.ocean = std::make_unique<EmulatorOcn>();
  h.ocean->create_instance(0, 2, "", "", 0, 10101, 0);

  const ChannelTable t = ChannelRegistry::instance().get("SamudrACE-E3SMv3", "ocn");
  emulator::inference::InferenceConfig cfg;
  emulator::inference::InferenceContext ctx;
  h.backend = std::make_shared<RampBackend>(cfg, ctx, ramp_step, t.n_outputs());

  const EmulatorGridDesc g = make_grid(h.gids, h.lat, h.lon);
  h.ocean->set_grid_data(g);
  h.ocean->set_state_source(make_ic(t, with_ice_mask));
  h.ocean->set_inference_backend(h.backend);

  // Reach into the config the way the namelist would.
  OceanConfig oc;
  oc.forcing_source = forcing;
  oc.compare_forcing_paths = false;
  // create_instance already parsed (an absent) file; override by re-parsing
  // is not available, so exercise the public path: a config file.
  (void)oc;
  return h;
}

/// One coupler step of raw forcing, all ten channels.
void push_raw(EmulatorOcn &o, double value) {
  std::vector<double> ch(FORCING_COUNT * NPTS, value);
  o.accumulate_raw_forcing(ch.data());
}

/// One coupler step of coupler forcing, all ten fields.
void push_coupler(EmulatorOcn &o, double value) {
  std::vector<double> v(NPTS, value);
  o.accumulate_coupler_forcing(v.data(), v.data(), v.data(), v.data(), v.data(),
                               v.data(), v.data(), v.data(), v.data(),
                               v.data());
}

} // namespace

TEST_CASE("the component initializes from a channel table and an IC",
          "[component]") {
  Harness h = build();
  h.ocean->initialize();

  REQUIRE(h.ocean->channels().emulator_name() == "SamudrACE-E3SMv3");
  REQUIRE(h.ocean->channels().n_inputs() == 92);
  REQUIRE(h.ocean->channels().n_outputs() == 80);
  REQUIRE(h.ocean->channels().n_forcing() == 10);
  REQUIRE(h.ocean->clock().model_dt() == SAMUDRA_DT);

  // The coupler reads the ocean's export before the first run(), so the
  // initial condition has to be there already rather than zeros.
  REQUIRE(h.ocean->surface().sst[0] == Approx(300.0));
  REQUIRE(h.ocean->surface().sss[0] == Approx(35.0));
  REQUIRE(h.ocean->inference_count() == 0);

  // The masks were read, with the tighter ice footprint kept separate.
  REQUIRE(h.ocean->masks().count("ocean") == NPTS);
  REQUIRE(h.ocean->masks().count("sea_ice") == 1);
}

TEST_CASE("inference happens on emulator boundaries only", "[component]") {
  Harness h = build(/*ramp_step=*/2.0);
  h.ocean->initialize();

  for (int step = 1; step < STEPS_PER_INTERVAL; ++step) {
    push_raw(*h.ocean, 1.0);
    h.ocean->run(CPL_DT);
    REQUIRE(h.ocean->inference_count() == 0);
  }
  // The 240th half-hour closes the five-day interval.
  push_raw(*h.ocean, 1.0);
  h.ocean->run(CPL_DT);
  REQUIRE(h.ocean->inference_count() == 1);
  REQUIRE(h.backend->calls() == 1);
  REQUIRE(h.ocean->active_forcing_source() == "atm_raw");
}

TEST_CASE("the coupler sees a blend, not a five-day step", "[component]") {
  Harness h = build(/*ramp_step=*/10.0);
  h.ocean->initialize();

  // Close the first interval: the prediction is IC + 10.
  for (int step = 0; step < STEPS_PER_INTERVAL; ++step) {
    push_raw(*h.ocean, 1.0);
    h.ocean->run(CPL_DT);
  }
  REQUIRE(h.ocean->inference_count() == 1);
  // Immediately after the advance the clock is at the start of the new
  // interval, so the coupler still sees the old state.
  REQUIRE(h.ocean->surface().sst[0] == Approx(300.0));

  // Half way through the second interval it should see half the step.
  h.ocean->set_model_time(10106, 0);
  for (int step = 0; step < STEPS_PER_INTERVAL / 2; ++step) {
    push_raw(*h.ocean, 1.0);
    h.ocean->run(CPL_DT);
  }
  REQUIRE(h.ocean->inference_count() == 1);
  REQUIRE(h.ocean->surface().sst[0] == Approx(305.0));

  // And at the end of it, the full step -- plus the next prediction.
  for (int step = STEPS_PER_INTERVAL / 2; step < STEPS_PER_INTERVAL; ++step) {
    push_raw(*h.ocean, 1.0);
    h.ocean->run(CPL_DT);
  }
  REQUIRE(h.ocean->inference_count() == 2);
  REQUIRE(h.ocean->surface().sst[0] == Approx(310.0));
}

TEST_CASE("holding the brackets flat is available as an ablation",
          "[component]") {
  // Written as a config file, which is the path a real run takes.
  const std::string path = "test_ocn_in_flat";
  {
    std::ofstream out(path);
    out << "# a component namelist\n"
        << "emulator: SamudrACE-E3SMv3\n"
        << "forcing_source: 'atm_raw'\n"
        << "interpolate_state: .false.\n"
        << "compare_forcing_paths: .false.\n";
  }
  Harness h;
  h.ocean = std::make_unique<EmulatorOcn>();
  h.ocean->create_instance(0, 2, path, "", 0, 10101, 0);
  REQUIRE(h.ocean->config().forcing_source == "atm_raw");
  REQUIRE_FALSE(h.ocean->config().interpolate_state);

  const ChannelTable t = ChannelRegistry::instance().get("SamudrACE-E3SMv3", "ocn");
  emulator::inference::InferenceConfig cfg;
  emulator::inference::InferenceContext ctx;
  h.backend = std::make_shared<RampBackend>(cfg, ctx, 10.0, t.n_outputs());
  const EmulatorGridDesc g = make_grid(h.gids, h.lat, h.lon);
  h.ocean->set_grid_data(g);
  h.ocean->set_state_source(make_ic(t));
  h.ocean->set_inference_backend(h.backend);
  h.ocean->initialize();

  for (int step = 0; step < STEPS_PER_INTERVAL; ++step) {
    push_raw(*h.ocean, 1.0);
    h.ocean->run(CPL_DT);
  }
  // With interpolation off the newest prediction is handed over whole, which
  // is what the coupler used to see.
  REQUIRE(h.ocean->surface().sst[0] == Approx(310.0));
  std::remove(path.c_str());
}

TEST_CASE("the advance is idempotent at one model time", "[component]") {
  Harness h = build(/*ramp_step=*/5.0);
  h.ocean->initialize();
  h.ocean->set_model_time(10106, 0);

  for (int step = 0; step < STEPS_PER_INTERVAL; ++step) {
    push_raw(*h.ocean, 1.0);
    h.ocean->run(CPL_DT);
  }
  REQUIRE(h.ocean->inference_count() == 1);

  // The driver calls run() again at the same model time.  Advancing twice
  // here would leave the emulator permanently a step ahead of the coupler.
  for (int step = 0; step < STEPS_PER_INTERVAL; ++step) {
    push_raw(*h.ocean, 1.0);
    h.ocean->run(CPL_DT);
  }
  REQUIRE(h.ocean->inference_count() == 1);
}

TEST_CASE("asking for raw forcing without an emulator atmosphere falls back",
          "[component][forcing]") {
  Harness h = build(/*ramp_step=*/1.0, "atm_raw");
  h.ocean->initialize();

  // Only the coupler is feeding this ocean, which is the ordinary case with
  // an EAM or EAMxx atmosphere.
  for (int step = 0; step < STEPS_PER_INTERVAL; ++step) {
    push_coupler(*h.ocean, 1.0);
    h.ocean->run(CPL_DT);
  }
  REQUIRE(h.ocean->inference_count() == 1);
  REQUIRE(h.ocean->active_forcing_source() == "coupler");
}

TEST_CASE("an IC without the tighter ice mask warns and uses the ocean mask",
          "[component][mask]") {
  Harness h = build(1.0, "atm_raw", /*with_ice_mask=*/false);
  h.ocean->initialize();
  // The documented fallback: every ocean cell may now be given ice.
  REQUIRE(h.ocean->masks().count("sea_ice") == NPTS);
}

TEST_CASE("initialization refuses an incomplete setup", "[component]") {
  SECTION("no grid") {
    EmulatorOcn o;
    o.create_instance(0, 2, "", "", 0, 10101, 0);
    REQUIRE_THROWS_AS(o.initialize(), std::runtime_error);
  }
  SECTION("no state source") {
    EmulatorOcn o;
    o.create_instance(0, 2, "", "", 0, 10101, 0);
    std::vector<int> gids;
    std::vector<double> lat, lon;
    o.set_grid_data(make_grid(gids, lat, lon));
    REQUIRE_THROWS_AS(o.initialize(), std::runtime_error);
  }
  SECTION("an IC missing prognostic channels is not a cold start") {
    EmulatorOcn o;
    o.create_instance(0, 2, "", "", 0, 10101, 0);
    std::vector<int> gids;
    std::vector<double> lat, lon;
    o.set_grid_data(make_grid(gids, lat, lon));
    auto src = std::make_shared<MemoryStateSource>(NPTS, "sparse fixture");
    src->set_constant("mask_2d", 1.0);
    src->set_constant("LANDFRAC", 0.0);
    src->set_constant("sea_surface_fraction", 1.0);
    src->set_constant("sst", 300.0); // and none of the other 79
    o.set_state_source(src);
    REQUIRE_THROWS_AS(o.initialize(), std::runtime_error);
  }
  SECTION("no ocean mask at all") {
    EmulatorOcn o;
    o.create_instance(0, 2, "", "", 0, 10101, 0);
    std::vector<int> gids;
    std::vector<double> lat, lon;
    o.set_grid_data(make_grid(gids, lat, lon));
    o.set_state_source(std::make_shared<MemoryStateSource>(NPTS, "empty"));
    REQUIRE_THROWS_AS(o.initialize(), std::runtime_error);
  }
}

TEST_CASE("a bad forcing_source is rejected at configuration time",
          "[component][config]") {
  const std::string path = "test_ocn_in_bad";
  {
    std::ofstream out(path);
    out << "forcing_source: 'atm_ra'\n"; // a typo
  }
  EmulatorOcn o;
  // Not five simulated days later, on the first emulator boundary, after a
  // several-hundred-megabyte model load.
  REQUIRE_THROWS_AS(o.create_instance(0, 2, path, "", 0, 10101, 0),
                    std::runtime_error);
  std::remove(path.c_str());
}

TEST_CASE("config parsing handles fortran-flavoured values",
          "[component][config]") {
  const std::string path = "test_ocn_in_cfg";
  {
    std::ofstream out(path);
    out << "emulator: 'SamudrACE-E3SMv3'   ! trailing comment\n"
        << "forcing_source: coupler\n"
        << "precip_scale: 0.001\n"
        << "interpolate_state: .true.\n"
        << "verbose: .false.\n"
        << "# a comment line\n"
        << "inference.backend: stub\n" // somebody else's key
        << "ic_file: \"/path/to/ic.nc\"\n";
  }
  const OceanConfig cfg = OceanConfig::from_file(path);
  REQUIRE(cfg.emulator == "SamudrACE-E3SMv3");
  REQUIRE(cfg.forcing_source == "coupler");
  REQUIRE(cfg.precip_scale == Approx(0.001));
  REQUIRE(cfg.interpolate_state);
  REQUIRE_FALSE(cfg.verbose);
  REQUIRE(cfg.ic_file == "/path/to/ic.nc");
  std::remove(path.c_str());

  // A missing file is defaults, which is what a first run and a unit test
  // both want.
  const OceanConfig missing = OceanConfig::from_file("no_such_file_at_all");
  REQUIRE(missing.forcing_source == "atm_raw");
}

TEST_CASE("a restart reproduces the surface the coupler was seeing",
          "[component][restart]") {
  Harness h = build(/*ramp_step=*/10.0);
  h.ocean->initialize();

  // Run past one emulator boundary and part way into the next interval, so
  // both brackets differ and the accumulators are partly filled: the state
  // a restart is most likely to get wrong.
  for (int step = 0; step < STEPS_PER_INTERVAL; ++step) {
    push_raw(*h.ocean, 1.0);
    h.ocean->run(CPL_DT);
  }
  h.ocean->set_model_time(10106, 0);
  for (int step = 0; step < 37; ++step) {
    push_raw(*h.ocean, 1.0);
    h.ocean->run(CPL_DT);
  }
  const double sst_before = h.ocean->surface().sst[0];
  const int inferences_before = h.ocean->inference_count();

  emulator::MemoryRestartStore store;
  h.ocean->save_restart(store);

  // A fresh component, same configuration, same initial condition.
  Harness g = build(/*ramp_step=*/10.0);
  g.ocean->initialize();
  const emulator::RestartNotes notes = g.ocean->load_restart(store);
  REQUIRE(notes.empty());

  // The surface the coupler reads immediately after the restart, before any
  // run() call, has to be the one it was reading before.
  REQUIRE(g.ocean->surface().sst[0] == Approx(sst_before));
  REQUIRE(g.ocean->clock().elapsed() == 37 * CPL_DT);

  // And the rest of the interval has to unfold the same way: same number of
  // steps to the next boundary, same blend at every point.
  g.ocean->set_model_time(10106, 0);
  for (int step = 37; step < STEPS_PER_INTERVAL; ++step) {
    push_raw(*g.ocean, 1.0);
    g.ocean->run(CPL_DT);
    push_raw(*h.ocean, 1.0);
    h.ocean->run(CPL_DT);
    REQUIRE(g.ocean->surface().sst[0] == Approx(h.ocean->surface().sst[0]));
  }
  // g's counter starts at zero on the fresh component, so what has to match
  // is the number of advances *after* the restart point.
  REQUIRE(g.ocean->inference_count() ==
          h.ocean->inference_count() - inferences_before);
}

TEST_CASE("a restart from before the raw path starts it empty",
          "[component][restart]") {
  Harness h = build();
  h.ocean->initialize();
  push_coupler(*h.ocean, 1.0);
  h.ocean->run(CPL_DT);

  emulator::MemoryRestartStore store;
  h.ocean->save_restart(store);
  // What an older restart file looks like.
  for (const auto &name : forcing_channel_names()) {
    store.erase("eocn_raw_" + name);
  }
  store.erase("eocn_raw_samples");

  Harness g = build();
  g.ocean->initialize();
  const emulator::RestartNotes notes = g.ocean->load_restart(store);
  // Noted, not fatal: eleven names, the ten channels plus the sample count.
  REQUIRE(notes.size() == 11);
  REQUIRE(g.ocean->clock().elapsed() == CPL_DT);
}

TEST_CASE("restart before initialize is refused", "[component][restart]") {
  EmulatorOcn o;
  o.create_instance(0, 2, "", "", 0, 10101, 0);
  emulator::MemoryRestartStore store;
  REQUIRE_THROWS_AS(o.save_restart(store), std::runtime_error);
  REQUIRE_THROWS_AS(o.load_restart(store), std::runtime_error);
}
