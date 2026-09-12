/**
 * @file samudra_channels.cpp
 * @brief The channel layout of the SamudrACE-E3SMv3 ocean checkpoint.
 *
 * Derived from the checkpoint's own `in_names` / `out_names`, which the
 * tracing script writes to the `*_metadata.yaml` next to the traced `.pt`.
 * Keep in sync with that file: it, and not this, is the authority.
 *
 * Samudra on the 180x360 Gaussian grid, 19 depth levels, a five-day step.
 * Two static inputs, ten atmospheric flux forcings, then the eighty
 * prognostic channels the model both consumes and produces -- which is what
 * makes it autoregressive, and what ChannelTable's carry-forward map picks
 * up without anybody writing down a block offset.
 *
 * The ten flux channels appear twice in the input tensor: once in the state
 * block and once appended as `next_step_forcing`.  Reference inference hands
 * the model the fluxes over the interval it is *about* to predict; online
 * there is no such thing, because the atmosphere has not run those five days
 * yet, so the component drives each step with the mean over the interval
 * that just closed.  That is a five-day persistence assumption on the
 * forcing and the only causal choice available.
 */

#include <string>

#include "channel_registry.hpp"
#include "channel_table.hpp"
#include "samudra_channels.hpp"

namespace emulator {
namespace ocn {

namespace {

/// The 19 coarsened depth levels of each 3-D field.
constexpr int N_LEVELS = 19;

/// Samudra's own timestep: five days.
constexpr int SAMUDRA_DT = 5 * 24 * 60 * 60;

void add_levels(ChannelTable &t, const std::string &prefix) {
  for (int k = 0; k < N_LEVELS; ++k) {
    t.add_output(prefix + std::to_string(k));
  }
}

ChannelTable build_samudrace_ocean_table() {
  ChannelTable t("SamudrACE-E3SMv3", SAMUDRA_DT);

  // --- inputs: two static, ten forcing -----------------------------------
  t.add_input("LANDFRAC");
  t.add_input("sea_surface_fraction");
  t.add_input("TAUX");
  t.add_input("TAUY");
  t.add_input("surface_precipitation_rate");
  t.add_input("frozen_precipitation_rate");
  t.add_input("FLUS");
  t.add_input("FSUS");
  t.add_input("FLDS");
  t.add_input("FSDS");
  t.add_input("LHFLX");
  t.add_input("SHFLX");

  // --- outputs: the eighty prognostic channels ---------------------------
  t.add_output("sst");
  t.add_output("ssh");
  add_levels(t, "salinityCoarsened_");
  add_levels(t, "temperatureCoarsened_");
  add_levels(t, "velocityZonalCoarsened_");
  add_levels(t, "velocityMeridionalCoarsened_");
  t.add_output("ocean_sea_ice_fraction");
  t.add_output("iceVolumeTotal");

  // The state block of the input tensor is the output block, in order.
  // Declaring it this way rather than by index is what lets ChannelTable
  // derive the carry-forward map from the names alone.
  for (const auto &name : t.outputs()) {
    t.add_input(name);
  }

  // --- next-step forcing: the ten atmospheric fluxes, again --------------
  t.add_forcing("TAUX");
  t.add_forcing("TAUY");
  t.add_forcing("surface_precipitation_rate");
  t.add_forcing("frozen_precipitation_rate");
  t.add_forcing("FLUS");
  t.add_forcing("FSUS");
  t.add_forcing("FLDS");
  t.add_forcing("FSDS");
  t.add_forcing("LHFLX");
  t.add_forcing("SHFLX");

  // --- metadata, enough to make a restart self-describing ----------------
  t.add_metadata_prefix("salinityCoarsened_", "coarsened potential salinity",
                        "g/kg");
  t.add_metadata_prefix("temperatureCoarsened_",
                        "coarsened potential temperature", "degC");
  t.add_metadata_prefix("velocityZonalCoarsened_", "coarsened zonal velocity",
                        "m/s");
  t.add_metadata_prefix("velocityMeridionalCoarsened_",
                        "coarsened meridional velocity", "m/s");
  t.add_metadata("sst", "sea surface temperature", "K");
  t.add_metadata("ssh", "sea surface height", "m");
  t.add_metadata("ocean_sea_ice_fraction",
                 "sea ice fraction of the ocean surface", "1");
  t.add_metadata("iceVolumeTotal", "sea ice volume per unit area", "m");
  t.add_metadata("LANDFRAC", "land fraction", "1");
  t.add_metadata("sea_surface_fraction", "sea surface fraction", "1");
  t.add_metadata("TAUX", "zonal surface stress on the atmosphere", "N/m2");
  t.add_metadata("TAUY", "meridional surface stress on the atmosphere", "N/m2");
  t.add_metadata("surface_precipitation_rate", "total precipitation rate",
                 "kg/m2/s");
  t.add_metadata("frozen_precipitation_rate", "frozen precipitation rate",
                 "kg/m2/s");
  t.add_metadata("FLUS", "upward longwave at the surface", "W/m2");
  t.add_metadata("FSUS", "upward shortwave at the surface", "W/m2");
  t.add_metadata("FLDS", "downward longwave at the surface", "W/m2");
  t.add_metadata("FSDS", "downward shortwave at the surface", "W/m2");
  t.add_metadata("LHFLX", "upward latent heat flux", "W/m2");
  t.add_metadata("SHFLX", "upward sensible heat flux", "W/m2");

  t.finalize();
  return t;
}

const RegisterChannelTable reg_samudrace_ocn("SamudrACE-E3SMv3/ocn",
                                             build_samudrace_ocean_table);

} // namespace

void link_samudra_channels() {} ///< see samudra_channels.hpp

} // namespace ocn
} // namespace emulator
