/**
 * @file ocean_export.cpp
 * @brief Implementation of OceanSurfaceExport.
 */

#include "ocean_export.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace emulator {
namespace ocn {

namespace {
constexpr double EARTH_RADIUS = 6.37122e6; ///< m, SHR_CONST_REARTH
constexpr double PI = 3.14159265358979323846;
constexpr double DEG2RAD = PI / 180.0;
} // namespace

void OceanSurfaceFields::resize(std::size_t npts) {
  sst.assign(npts, 0.0);
  sss.assign(npts, 0.0);
  u.assign(npts, 0.0);
  v.assign(npts, 0.0);
  ssh.assign(npts, 0.0);
  dhdx.assign(npts, 0.0);
  dhdy.assign(npts, 0.0);
  ifrac.assign(npts, 0.0);
}

OceanSurfaceExport::OceanSurfaceExport(const ChannelTable &table, int nx,
                                      int ny, std::vector<double> lat)
    : m_nx(nx), m_ny(ny), m_lat(std::move(lat)) {
  if (nx <= 0 || ny <= 0) {
    throw std::runtime_error("OceanSurfaceExport: nx and ny must be positive, "
                             "got " + std::to_string(nx) + "x" +
                             std::to_string(ny));
  }
  if (m_lat.size() != static_cast<std::size_t>(ny)) {
    throw std::runtime_error("OceanSurfaceExport: given " +
                             std::to_string(m_lat.size()) +
                             " latitudes for ny=" + std::to_string(ny));
  }

  // Every field the coupler is handed has to come from somewhere.  require_*
  // rather than a lookup: a silent -1 here exports a 0 K sea surface.
  m_ix_sst = table.require_output("sst");
  m_ix_sss = table.require_output("salinityCoarsened_0");
  m_ix_uvel = table.require_output("velocityZonalCoarsened_0");
  m_ix_vvel = table.require_output("velocityMeridionalCoarsened_0");
  m_ix_ssh = table.require_output("ssh");

  // The ice fraction is optional: an ocean checkpoint without one is a
  // legitimate configuration, and the coupler then gets an ice-free ocean
  // from a real sea ice component instead.
  m_ix_sifrac = table.output_index("ocean_sea_ice_fraction");
}

void OceanSurfaceExport::extract(const double *state, const MaskSet &masks,
                                 OceanSurfaceFields &out) const {
  const std::size_t n = npts();
  if (out.size() != n) {
    out.resize(n);
  }

  const std::vector<double> &ocean = masks.get(OCEAN_MASK_NAME());
  if (ocean.size() != n) {
    throw std::runtime_error("OceanSurfaceExport: ocean mask has " +
                             std::to_string(ocean.size()) +
                             " points, grid has " + std::to_string(n));
  }

  const double *sst = state + static_cast<std::size_t>(m_ix_sst) * n;
  const double *sss = state + static_cast<std::size_t>(m_ix_sss) * n;
  const double *uvel = state + static_cast<std::size_t>(m_ix_uvel) * n;
  const double *vvel = state + static_cast<std::size_t>(m_ix_vvel) * n;
  const double *ssh = state + static_cast<std::size_t>(m_ix_ssh) * n;

  for (std::size_t k = 0; k < n; ++k) {
    if (ocean[k] > 0.5) {
      out.sst[k] = std::max(sst[k], bounds.sst_min);
      out.sss[k] = std::min(std::max(sss[k], bounds.sss_min), bounds.sss_max);
      out.u[k] = uvel[k];
      out.v[k] = vvel[k];
      out.ssh[k] = ssh[k];
    } else {
      // Not cosmetic: the surface flux scheme runs its bulk formulae over
      // the whole vector before the coupler weights by ocean fraction, and a
      // 0 K sea surface makes the saturation humidity infinite.
      out.sst[k] = land_fill.sst;
      out.sss[k] = land_fill.sss;
      out.u[k] = land_fill.u;
      out.v[k] = land_fill.v;
      out.ssh[k] = land_fill.ssh;
    }
    out.ifrac[k] = land_fill.ifrac;
  }

  // The sea ice fraction is bounded by the mask that channel was *trained*
  // under, which is much tighter than the ocean mask: for SamudrACE-E3SMv3,
  // 25,923 cells against 44,892.  Outside it the network was never shown ice
  // and what it emits is a number, not a prediction.  Exported on the ocean
  // mask instead it puts ice fractions above 0.5 into ~2,000 tropical and
  // subtropical cells, which the coupler treats as ice-covered: those cells
  // stop exchanging heat and cool from ~302 K to ~272 K.
  if (m_ix_sifrac >= 0) {
    const double *sif = state + static_cast<std::size_t>(m_ix_sifrac) * n;
    const bool have_ice_mask = masks.has(SEA_ICE_MASK_NAME());
    const std::vector<double> &ice =
        have_ice_mask ? masks.get(SEA_ICE_MASK_NAME()) : ocean;
    for (std::size_t k = 0; k < n; ++k) {
      if (ocean[k] > 0.5 && ice[k] > 0.5) {
        out.ifrac[k] = std::min(std::max(sif[k], 0.0), 1.0);
      }
    }
  }

  ssh_slope(out, ocean);
}

void OceanSurfaceExport::ssh_slope(OceanSurfaceFields &out,
                                   const std::vector<double> &ocean) const {
  // Centred differences, periodic in longitude so the coupler sees no seam
  // at the date line.  The poles get a one-sided difference; on a Gaussian
  // grid there is no cell exactly there anyway.
  const double dlon_rad = (360.0 / static_cast<double>(m_nx)) * DEG2RAD;

  for (int j = 0; j < m_ny; ++j) {
    const int jp = std::min(j + 1, m_ny - 1);
    const int jm = std::max(j - 1, 0);
    // Floored so a cell adjacent to the pole does not divide by ~0.
    const double coslat = std::max(std::cos(m_lat[j] * DEG2RAD), 1.0e-3);
    const double dy = (m_lat[jp] - m_lat[jm]) * DEG2RAD * EARTH_RADIUS;
    const double dx = 2.0 * dlon_rad * EARTH_RADIUS * coslat;

    for (int i = 0; i < m_nx; ++i) {
      const int ip = (i + 1) % m_nx;
      const int im = (i - 1 + m_nx) % m_nx;
      const std::size_t k = static_cast<std::size_t>(j) * m_nx + i;

      if (!(ocean[k] > 0.5)) {
        out.dhdx[k] = 0.0;
        out.dhdy[k] = 0.0;
        continue;
      }
      const std::size_t row = static_cast<std::size_t>(j) * m_nx;
      out.dhdx[k] = (out.ssh[row + ip] - out.ssh[row + im]) / dx;
      if (std::abs(dy) > 0.0) {
        const std::size_t kp = static_cast<std::size_t>(jp) * m_nx + i;
        const std::size_t km = static_cast<std::size_t>(jm) * m_nx + i;
        out.dhdy[k] = (out.ssh[kp] - out.ssh[km]) / dy;
      } else {
        out.dhdy[k] = 0.0;
      }
    }
  }
}

} // namespace ocn
} // namespace emulator
