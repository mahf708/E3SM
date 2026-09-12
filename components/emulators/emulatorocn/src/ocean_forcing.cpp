/**
 * @file ocean_forcing.cpp
 * @brief Implementation of the ocean forcing sources.
 */

#include "ocean_forcing.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace emulator {
namespace ocn {

const std::vector<std::string> &forcing_channel_names() {
  static const std::vector<std::string> names = {
      "TAUX",
      "TAUY",
      "surface_precipitation_rate",
      "frozen_precipitation_rate",
      "FLUS",
      "FSUS",
      "FLDS",
      "FSDS",
      "LHFLX",
      "SHFLX"};
  return names;
}

namespace {

/// Per-channel factor carrying the coupler's convention into the emulator's.
///
/// The coupler's surface fluxes are positive into the surface; the
/// emulator's upward fluxes and its stress-on-the-atmosphere are the other
/// way round.  Precipitation is handled separately because it also needs a
/// clip at zero, which is not a multiply.
double coupler_sign(int channel) {
  switch (channel) {
  case FORCING_TAUX:
  case FORCING_TAUY:
  case FORCING_FLUS:
  case FORCING_LHFLX:
  case FORCING_SHFLX:
    return -1.0;
  case FORCING_FSUS:
  case FORCING_FLDS:
  case FORCING_FSDS:
    return 1.0;
  default:
    return 1.0;
  }
}

} // namespace

// --------------------------------------------------------------- coupler ----

CouplerForcingSource::CouplerForcingSource(std::size_t npts,
                                           double precip_scale)
    : m_acc(forcing_channel_names(), npts), m_precip_scale(precip_scale),
      m_npts(npts) {
  if (!(precip_scale > 0.0) || !std::isfinite(precip_scale)) {
    throw std::runtime_error("CouplerForcingSource: precip_scale must be a "
                             "positive finite number");
  }
}

void CouplerForcingSource::accumulate(const double *taux, const double *tauy,
                                      const double *prec, const double *snow,
                                      const double *flus, const double *fsus,
                                      const double *flds, const double *fsds,
                                      const double *lhflx,
                                      const double *shflx) {
  m_acc.add(FORCING_TAUX, taux);
  m_acc.add(FORCING_TAUY, tauy);
  m_acc.add(FORCING_PREC, prec);
  m_acc.add(FORCING_SNOW, snow);
  m_acc.add(FORCING_FLUS, flus);
  m_acc.add(FORCING_FSUS, fsus);
  m_acc.add(FORCING_FLDS, flds);
  m_acc.add(FORCING_FSDS, fsds);
  m_acc.add(FORCING_LHFLX, lhflx);
  m_acc.add(FORCING_SHFLX, shflx);
  // Fails, naming the channel, if one of the ten was missed.
  m_acc.end_sample();
}

void CouplerForcingSource::interval_mean(double *out) const {
  for (int c = 0; c < FORCING_COUNT; ++c) {
    double *dst = out + static_cast<std::size_t>(c) * m_npts;
    if (c == FORCING_PREC || c == FORCING_SNOW) {
      // Clip before scaling: a negative precipitation rate is the network's
      // or the coupler's noise, not a physical flux of water out of the
      // ocean, and the reference implementation forces it positive too.
      m_acc.mean(c, dst, m_precip_scale);
      for (std::size_t i = 0; i < m_npts; ++i) {
        dst[i] = std::max(dst[i], 0.0);
      }
    } else {
      m_acc.mean(c, dst, coupler_sign(c));
    }
  }
}

// ------------------------------------------------------------------- raw ----

RawAtmForcingSource::RawAtmForcingSource(std::size_t npts)
    : m_acc(forcing_channel_names(), npts), m_npts(npts) {}

void RawAtmForcingSource::accumulate(const double *channels) {
  for (int c = 0; c < FORCING_COUNT; ++c) {
    m_acc.add(c, channels + static_cast<std::size_t>(c) * m_npts);
  }
  m_acc.end_sample();
}

void RawAtmForcingSource::interval_mean(double *out) const {
  // Nothing to convert.  These are the atmosphere emulator's own channels in
  // the atmosphere emulator's own units and sign convention, which is the
  // whole reason this path exists.
  for (int c = 0; c < FORCING_COUNT; ++c) {
    m_acc.mean(c, out + static_cast<std::size_t>(c) * m_npts);
  }
}

// ----------------------------------------------------------- comparison ----

std::vector<ForcingComparison> compare_paths(const ForcingSource &raw,
                                             const ForcingSource &coupler,
                                             std::size_t npts) {
  std::vector<ForcingComparison> rows;
  if (!raw.available() || !coupler.available() || npts == 0) {
    return rows;
  }

  std::vector<double> rbuf(FORCING_COUNT * npts);
  std::vector<double> cbuf(FORCING_COUNT * npts);
  raw.interval_mean(rbuf.data());
  coupler.interval_mean(cbuf.data());

  const auto &names = forcing_channel_names();
  rows.reserve(FORCING_COUNT);
  for (int c = 0; c < FORCING_COUNT; ++c) {
    const std::size_t off = static_cast<std::size_t>(c) * npts;
    double rsum = 0.0;
    double csum = 0.0;
    for (std::size_t i = 0; i < npts; ++i) {
      rsum += rbuf[off + i];
      csum += cbuf[off + i];
    }
    const double w = 1.0 / static_cast<double>(npts);
    rows.push_back({names[c], rsum * w, csum * w});
  }
  return rows;
}

} // namespace ocn
} // namespace emulator
