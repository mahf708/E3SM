/**
 * @file ocean_state_source.hpp
 * @brief Where an ocean emulator's initial state and masks come from.
 *
 * An interface rather than a direct netCDF call for two reasons.  The
 * component's job is to assemble an eighty-channel state and drive a model;
 * whether those numbers arrived from a file, a restart or a test fixture is
 * not its business.  And it means the whole of the coupling logic --
 * accumulate, step, blend, export -- is unit testable with no I/O library
 * and no data file, which is what makes it testable at all.
 */

#ifndef EMULATOROCN_OCEAN_STATE_SOURCE_HPP
#define EMULATOROCN_OCEAN_STATE_SOURCE_HPP

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace emulator {
namespace ocn {

/// @brief A named 2-D field read from an initial condition or restart.
class OceanStateSource {
public:
  virtual ~OceanStateSource() = default;

  /// @brief Where this state came from, for a log line.
  virtual std::string description() const = 0;

  /**
   * @brief Read one named field.
   * @param name Field name, as the channel table spells it
   * @param out  npts doubles
   * @return false if the source has no such field, which the caller may
   *         treat as fatal or as a documented fallback
   */
  virtual bool read_field(const std::string &name, double *out,
                          std::size_t npts) = 0;

  /**
   * @brief Non-finite values replaced during the most recent read_field().
   *
   * Zero for a source that has none to replace, which is why this is
   * defaulted rather than pure: only a file-backed source can answer it, and
   * the consumer holds the base reference.  Worth logging -- a field that is
   * thirty per cent non-finite is information, and a NaN that survives into
   * a forward() pass poisons the whole field rather than one cell.
   */
  virtual std::size_t last_nonfinite_count() const { return 0; }
};

/**
 * @brief An in-memory state source, for tests and for a cold start built in
 *        code rather than read from a file.
 */
class MemoryStateSource : public OceanStateSource {
public:
  explicit MemoryStateSource(std::size_t npts, std::string description = "memory")
      : m_npts(npts), m_description(std::move(description)) {}

  std::string description() const override { return m_description; }

  void set(const std::string &name, std::vector<double> values);

  /// @brief Set a field to one value everywhere.
  void set_constant(const std::string &name, double value);

  bool read_field(const std::string &name, double *out,
                  std::size_t npts) override;

private:
  std::size_t m_npts;
  std::string m_description;
  std::map<std::string, std::vector<double>> m_fields;
};

} // namespace ocn
} // namespace emulator

#endif // EMULATOROCN_OCEAN_STATE_SOURCE_HPP
