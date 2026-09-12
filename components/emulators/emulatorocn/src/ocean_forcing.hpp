/**
 * @file ocean_forcing.hpp
 * @brief Where an ocean emulator's atmospheric forcing comes from.
 *
 * A Samudra-family ocean emulator is driven by ten atmospheric channels.
 * There are two places to get them, they are not equivalent, and which one
 * is used is the single largest control on how the coupled pair behaves --
 * so it is a type here rather than a branch inside the component.
 *
 * **The reference path** (`atm_raw`).  In reference SamudrACE inference the
 * coupler averages the *atmosphere emulator's own generated channels* over
 * the ocean's step and hands them straight to the ocean.  Nothing is
 * recomputed and nothing is weighted.  Both halves come from one checkpoint,
 * so the channels the atmosphere writes are, name for name and sign for
 * sign, the channels the ocean reads.
 *
 * **The coupler path** (`coupler`).  Routed through E3SM's coupler instead,
 * none of those channels survives: the driver discards the emulator's
 * turbulent fluxes and rebuilds them from bulk formulae, then hands the
 * ocean only the open-water share.  Recovering a whole-cell flux from that
 * means dividing by the open-water fraction, which is unbounded as the ice
 * closes, and the shortwave has to be split into up and down components with
 * an assumed albedo because only the net crosses the coupler.  This path is
 * what an EAM or EAMxx atmosphere can offer, so it has to work -- but it is
 * a reconstruction, not the reference.
 *
 * Measured against the reference implementation over 125 days, switching
 * from the coupler path to the raw path takes the sea surface error from
 * 6.96 K to 4.72 K on its own, and corrects the emulator's sea-ice fraction
 * bias inside its own ice zone from -0.072 to +0.010.
 *
 * Both sources accumulate on every coupling step whichever one is selected,
 * because the gap between them is the whole of what the coupler's
 * recomputation does to the forcing and is not otherwise measurable from
 * inside a run.
 */

#ifndef EMULATOROCN_OCEAN_FORCING_HPP
#define EMULATOROCN_OCEAN_FORCING_HPP

#include <memory>
#include <string>
#include <vector>

#include "flux_accumulator.hpp"

namespace emulator {
namespace ocn {

/**
 * @brief The ten atmospheric forcing channels, in the emulator's own names.
 *
 * The order is the order of the checkpoint's forcing block, and both
 * forcing sources and the component's input assembly index by it, so it is
 * declared once.
 */
const std::vector<std::string> &forcing_channel_names();

/// @brief Positions within forcing_channel_names(), for readable call sites.
enum ForcingChannel {
  FORCING_TAUX = 0,  ///< N/m2, stress on the atmosphere
  FORCING_TAUY = 1,  ///< N/m2, stress on the atmosphere
  FORCING_PREC = 2,  ///< kg/m2/s, total precipitation
  FORCING_SNOW = 3,  ///< kg/m2/s, frozen precipitation
  FORCING_FLUS = 4,  ///< W/m2, upward longwave
  FORCING_FSUS = 5,  ///< W/m2, upward shortwave
  FORCING_FLDS = 6,  ///< W/m2, downward longwave
  FORCING_FSDS = 7,  ///< W/m2, downward shortwave
  FORCING_LHFLX = 8, ///< W/m2, upward latent
  FORCING_SHFLX = 9, ///< W/m2, upward sensible
  FORCING_COUNT = 10
};

/**
 * @brief A source of interval-mean atmospheric forcing for the ocean.
 *
 * Implementations own a FluxAccumulator, are fed every coupling step, and
 * produce the interval mean in the *emulator's* units and sign convention --
 * so the component that assembles the input tensor does no conversion and
 * cannot apply one twice.
 */
class ForcingSource {
public:
  virtual ~ForcingSource() = default;

  /// @brief Name for logs and for the namelist that selects it.
  virtual std::string name() const = 0;

  /**
   * @brief Can this source describe the interval that just closed?
   *
   * False for the raw path whenever no emulator atmosphere is publishing --
   * an EAM or EAMxx run, or an emulated atmosphere on ranks that do not
   * coincide with the ocean's.  A component asking for the raw path then
   * falls back, once and loudly.
   */
  virtual bool available() const = 0;

  /// @brief Coupling steps accumulated into the current interval.
  virtual int samples() const = 0;

  /**
   * @brief Write the interval mean of every channel.
   * @param out FORCING_COUNT * npts doubles, channel-major, already in the
   *            emulator's units and sign convention
   */
  virtual void interval_mean(double *out) const = 0;

  /// @brief Start a fresh interval.
  virtual void reset() = 0;

  /// @brief The accumulator, for restart I/O.
  virtual FluxAccumulator &accumulator() = 0;
  const FluxAccumulator &accumulator() const {
    return const_cast<ForcingSource *>(this)->accumulator();
  }
};

/**
 * @brief Forcing rebuilt from the coupler's merged x2o fields.
 *
 * Applies the conversions that carry the coupler's convention into the
 * emulator's, and nothing else:
 *
 *  - the coupler's surface fluxes are positive *into* the surface, while the
 *    emulator's FLUS, FSUS, LHFLX and SHFLX are positive upward, and its
 *    TAUX/TAUY are the stress on the atmosphere, so those six change sign;
 *  - precipitation is clipped at zero and scaled by `precip_scale`.
 *
 * On `precip_scale`: the checkpoint settles it.  Samudra's own normalization
 * mean for `surface_precipitation_rate` is 2.82e-5, which is kg/m2/s, and
 * the atmosphere and ocean halves carry identical statistics because the
 * reference coupler passes the channel through unconverted.  Dividing by the
 * density of fresh water hands the network a thousandth of the
 * precipitation -- a uniform -0.66 sigma dry anomaly on every step.  So the
 * default is 1.0 and the divide-by-rho option exists only for a checkpoint
 * that really does want a depth rate.
 */
class CouplerForcingSource : public ForcingSource {
public:
  /**
   * @param npts         Local horizontal size
   * @param precip_scale Multiplier on both precipitation channels
   */
  CouplerForcingSource(std::size_t npts, double precip_scale = 1.0);

  std::string name() const override { return "coupler"; }
  bool available() const override { return m_acc.samples() > 0; }
  int samples() const override { return m_acc.samples(); }
  void interval_mean(double *out) const override;
  void reset() override { m_acc.reset(); }
  FluxAccumulator &accumulator() override { return m_acc; }

  /**
   * @brief Accumulate one coupling step from the coupler's fields.
   *
   * Every pointer is npts doubles in the *coupler's* convention; the sign
   * flips happen in interval_mean(), not here, so the accumulated sums stay
   * in one convention and a restart file means one thing.
   */
  void accumulate(const double *taux, const double *tauy, const double *prec,
                  const double *snow, const double *flus, const double *fsus,
                  const double *flds, const double *fsds, const double *lhflx,
                  const double *shflx);

private:
  FluxAccumulator m_acc;
  double m_precip_scale;
  std::size_t m_npts;
};

/**
 * @brief Forcing taken from the atmosphere emulator's own output channels.
 *
 * This is the reference path, so there is nothing to convert: the channels
 * arrive in the emulator's units and sign convention already, because they
 * *are* the emulator's channels.  The only work is the interval mean.
 */
class RawAtmForcingSource : public ForcingSource {
public:
  explicit RawAtmForcingSource(std::size_t npts);

  std::string name() const override { return "atm_raw"; }
  bool available() const override { return m_acc.samples() > 0; }
  int samples() const override { return m_acc.samples(); }
  void interval_mean(double *out) const override;
  void reset() override { m_acc.reset(); }
  FluxAccumulator &accumulator() override { return m_acc; }

  /**
   * @brief Accumulate one coupling step of published raw channels.
   * @param channels FORCING_COUNT * npts doubles, channel-major, exactly as
   *                 the atmosphere emulator generated them
   */
  void accumulate(const double *channels);

private:
  FluxAccumulator m_acc;
  std::size_t m_npts;
};

/**
 * @brief One row of the two-path comparison.
 *
 * The only place in a run where the cost of the coupler's flux
 * reconstruction is visible. Reported per channel as a plain grid mean --
 * the question is order of magnitude and sign, not a closed budget.
 */
struct ForcingComparison {
  std::string channel;
  double raw = 0.0;
  double coupler = 0.0;
  double diff() const { return raw - coupler; }
};

/**
 * @brief Compare the two paths channel by channel over the closed interval.
 *
 * Returns an empty vector unless both sources have samples.
 */
std::vector<ForcingComparison> compare_paths(const ForcingSource &raw,
                                             const ForcingSource &coupler,
                                             std::size_t npts);

} // namespace ocn
} // namespace emulator

#endif // EMULATOROCN_OCEAN_FORCING_HPP
