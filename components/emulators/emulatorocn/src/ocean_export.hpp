/**
 * @file ocean_export.hpp
 * @brief The ocean surface state the coupler wants, out of the emulator's
 *        eighty output channels.
 *
 * Three things happen here that are easy to get wrong and were each wrong at
 * some point, so each has a note at its implementation:
 *
 *  - **Land needs a finite, physical value, not zero.**  The coupler
 *    multiplies by the ocean fraction, so a land cell contributes nothing to
 *    the merge -- but the surface flux scheme evaluates its bulk formulae
 *    over the whole vector *before* that weighting.  A 0 K sea surface
 *    produces infinities in the saturation humidity long before anyone
 *    multiplies by zero.
 *  - **The sea-ice fraction is bounded by the sea-ice mask, not the ocean
 *    mask.**  See mask_set.hpp for the full account; it is worth 5 K of
 *    global sea surface error.
 *  - **The sea surface height slope is a centred difference that has to be
 *    periodic in longitude**, or the coupler sees a seam at the date line.
 */

#ifndef EMULATOROCN_OCEAN_EXPORT_HPP
#define EMULATOROCN_OCEAN_EXPORT_HPP

#include <cstddef>
#include <string>
#include <vector>

#include "channel_table.hpp"
#include "mask_set.hpp"

namespace emulator {
namespace ocn {

/// @brief Mask names an ocean emulator's export is bounded by.
inline const char *OCEAN_MASK_NAME() { return "ocean"; }
inline const char *SEA_ICE_MASK_NAME() { return "sea_ice"; }

/**
 * @brief The fields an ocean component hands the coupler.
 *
 * Flat, length npts, indexed `j * nx + i` -- longitude fastest, which is
 * both the emulator tensor's own memory order and the Fortran component's.
 */
struct OceanSurfaceFields {
  std::vector<double> sst;   ///< K
  std::vector<double> sss;   ///< g/kg
  std::vector<double> u;     ///< m/s, zonal surface current
  std::vector<double> v;     ///< m/s, meridional surface current
  std::vector<double> ssh;   ///< m
  std::vector<double> dhdx;  ///< m/m, zonal SSH slope
  std::vector<double> dhdy;  ///< m/m, meridional SSH slope
  std::vector<double> ifrac; ///< sea ice fraction of the sea surface

  void resize(std::size_t npts);
  std::size_t size() const { return sst.size(); }
};

/// @brief Values written where the emulator has no ocean.
struct LandFill {
  double sst = 271.35;  ///< freezing point of sea water, K
  double sss = 34.7;    ///< a plausible mean ocean salinity, g/kg
  double u = 0.0;
  double v = 0.0;
  double ssh = 0.0;
  double ifrac = 0.0;
};

/// @brief Physical bounds applied to the emulator's surface prediction.
struct ExportBounds {
  double sst_min = 271.35; ///< freezing point of sea water, K
  double sss_min = 0.0;
  double sss_max = 60.0;
};

/**
 * @brief Turns a blended emulator state into coupler fields.
 *
 * Stateless apart from the channel indices, the grid and the masks, so it
 * is cheap to construct and easy to test against hand-built states.
 */
class OceanSurfaceExport {
public:
  /**
   * @brief Resolve the output channels this export needs.
   * @param table The checkpoint's channel layout
   * @param nx    Longitude points
   * @param ny    Latitude points
   * @param lat   Latitude of each row, ny values, degrees north
   * @throws std::runtime_error if the checkpoint does not provide the
   *         surface state the coupler needs -- a silent zero here would
   *         export a 0 K sea surface to the atmosphere
   */
  OceanSurfaceExport(const ChannelTable &table, int nx, int ny,
                     std::vector<double> lat);

  /**
   * @brief Fill the coupler fields from an emulator state.
   * @param state  n_outputs * npts doubles, channel-major
   * @param masks  Must contain OCEAN_MASK_NAME(); SEA_ICE_MASK_NAME() bounds
   *               the ice fraction when present
   * @param out    Resized as needed
   */
  void extract(const double *state, const MaskSet &masks,
               OceanSurfaceFields &out) const;

  std::size_t npts() const { return static_cast<std::size_t>(m_nx) * m_ny; }

  /// @brief Whether the checkpoint predicts a sea ice fraction at all.
  bool has_sea_ice() const { return m_ix_sifrac >= 0; }

  LandFill land_fill;    ///< Editable: a different ocean may want different values
  ExportBounds bounds;   ///< Editable

private:
  /// @brief Centred SSH slope, periodic in longitude, one-sided at the poles.
  void ssh_slope(OceanSurfaceFields &out, const std::vector<double> &ocean) const;

  int m_nx;
  int m_ny;
  std::vector<double> m_lat;

  int m_ix_sst;
  int m_ix_sss;
  int m_ix_uvel;
  int m_ix_vvel;
  int m_ix_ssh;
  int m_ix_sifrac; ///< -1 if this checkpoint has no ice channel
};

} // namespace ocn
} // namespace emulator

#endif // EMULATOROCN_OCEAN_EXPORT_HPP
