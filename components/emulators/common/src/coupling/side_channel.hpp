/**
 * @file side_channel.hpp
 * @brief A named block of fields one component publishes for another to read,
 *        inside a single executable.
 *
 * Some things two emulated components need to exchange have no field in the
 * coupler at all.  A traced ocean predicts a sea-ice fraction that the
 * atmosphere half of the same checkpoint consumes, and there is no `o2x`
 * field for it; with a stub ice component the coupler has no ice fraction of
 * its own either.  And the ocean wants the atmosphere's *own generated* flux
 * channels rather than the coupler's reconstruction of them -- see
 * emulatorocn/src/ocean_forcing.hpp for why that is worth several kelvin.
 *
 * This is the seam for exactly those cases, and it is worth being honest
 * about what it is: **a global, in-process channel that works only because
 * every component of an E3SM executable shares an address space, and only
 * when the producer and consumer share a grid and a decomposition.**  That is
 * true for an emulated pair and for nothing else.  It is not a substitute for
 * a coupler field; it is what you use while the coupler does not have one.
 *
 * Two things it checks that its Fortran predecessor did not:
 *
 *  - **The grid shape is part of the contract, not just the point count.**  A
 *    180x360 producer and a 360x180 consumer agree on `npts` and would
 *    otherwise exchange transposed fields that are finite, in range, and
 *    silently wrong.
 *  - **Publications are counted**, so a consumer can tell a fresh publication
 *    from a stale one left over from a previous step.
 *
 * Nothing here is thread-safe.  Components are called in sequence by the
 * driver on a given rank, which is the only arrangement this supports.
 */

#ifndef E3SM_EMULATOR_SIDE_CHANNEL_HPP
#define E3SM_EMULATOR_SIDE_CHANNEL_HPP

#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace emulator {

/**
 * @brief One named, shaped block of channels.
 *
 * Row-major, channel-major: `data[c * nx * ny + j * nx + i]`, longitude
 * fastest, which is the memory order of both the emulator tensors and the
 * Fortran components.
 */
class FieldSideChannel {
public:
  FieldSideChannel(std::string name, int n_channels, int nx, int ny);

  const std::string &name() const { return m_name; }
  int n_channels() const { return m_n_channels; }
  int nx() const { return m_nx; }
  int ny() const { return m_ny; }
  std::size_t npts() const { return static_cast<std::size_t>(m_nx) * m_ny; }

  /**
   * @brief Publish a set of channels, copying them.
   *
   * The shape is passed again rather than assumed so that a producer whose
   * grid has changed -- or which was wired to the wrong channel -- fails here
   * instead of corrupting the consumer.
   *
   * @throws std::runtime_error on a shape mismatch
   */
  void publish(const double *data, int n_channels, int nx, int ny);

  /**
   * @brief Is there a published set matching this shape exactly?
   *
   * A false is not an error.  It is the ordinary answer whenever the
   * producing component is not in this run at all -- an ocean emulator under
   * EAM rather than under an emulated atmosphere -- and the consumer is
   * expected to fall back.
   */
  bool available(int n_channels, int nx, int ny) const;

  /**
   * @brief Read the published channels.
   * @return false, leaving `out` untouched, if nothing matching is published
   */
  bool read(double *out, int n_channels, int nx, int ny) const;

  /// @brief Publications since construction; a consumer can watch it move.
  int publish_count() const { return m_publish_count; }

  /// @brief Drop the published set without forgetting the shape.
  void invalidate() { m_valid = false; }

  bool valid() const { return m_valid; }

private:
  std::string m_name;
  int m_n_channels;
  int m_nx;
  int m_ny;
  std::vector<double> m_data;
  bool m_valid = false;
  int m_publish_count = 0;
};

/**
 * @brief The process-wide set of side channels, looked up by name.
 *
 * A registry rather than a named module per purpose, so that adding an
 * exchange is not adding a file to `share/util` -- and so the whole thing can
 * be cleared between unit tests, which a Fortran `save`d module cannot be.
 */
class SideChannelRegistry {
public:
  static SideChannelRegistry &instance();

  /**
   * @brief The named channel, created on first use.
   * @throws std::runtime_error if it exists with a different shape, which
   *         means two components disagree about what they are exchanging
   */
  FieldSideChannel &get(const std::string &name, int n_channels, int nx,
                        int ny);

  /// @brief The named channel, or nullptr if nobody has created it.
  FieldSideChannel *find(const std::string &name);
  const FieldSideChannel *find(const std::string &name) const;

  std::vector<std::string> names() const;

  /// @brief Forget every channel.  For tests; a run has no reason to call it.
  void clear() { m_channels.clear(); }

private:
  SideChannelRegistry() = default;
  std::map<std::string, std::unique_ptr<FieldSideChannel>> m_channels;
};

/// @brief Well-known channel names, so producer and consumer cannot disagree.
namespace side_channels {

/**
 * @brief The atmosphere emulator's ten generated surface flux channels.
 *
 * In the emulator's own units and sign convention -- they *are* the
 * emulator's channels, which is the point -- in the order
 * emulatorocn/src/ocean_forcing.hpp declares.
 */
inline const char *ATM_OCN_FLUX() { return "atm_ocn_flux"; }

/**
 * @brief The ocean emulator's sea-ice fraction and unmerged sea surface
 *        temperature, for an atmosphere that needs both and can get neither
 *        from the coupler.
 */
inline const char *OCN_ATM_ICE() { return "ocn_atm_ice"; }

} // namespace side_channels

} // namespace emulator

#endif // E3SM_EMULATOR_SIDE_CHANNEL_HPP
