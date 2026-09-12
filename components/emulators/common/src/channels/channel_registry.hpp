/**
 * @file channel_registry.hpp
 * @brief Named registry of the channel tables this build knows how to drive.
 *
 * A component is configured with the *name* of a checkpoint family --
 * `eocn_emulator = 'SamudrACE-E3SMv3'` in a namelist -- and has to turn that
 * into a ChannelTable.  Doing it with a `select case` in the component, as
 * the Fortran did, means every new checkpoint edits the component; doing it
 * here means a new checkpoint is one registration in its own file.
 *
 * Tables are registered at start-up by the component that owns them, keyed
 * by `"<family>/<component>"` -- `"SamudrACE-E3SMv3/ocn"` -- because the
 * atmosphere and ocean halves of one coupled checkpoint share a family name
 * and have entirely different channel layouts.
 */

#ifndef E3SM_EMULATOR_CHANNEL_REGISTRY_HPP
#define E3SM_EMULATOR_CHANNEL_REGISTRY_HPP

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "channel_table.hpp"

namespace emulator {

/// @brief Builds a finalized table.  Called once, on first request.
using ChannelTableBuilder = std::function<ChannelTable()>;

class ChannelRegistry {
public:
  static ChannelRegistry &instance();

  /**
   * @brief Register a table under "<family>/<component>".
   * @throws std::runtime_error if that key is already taken, which would
   *         otherwise mean whichever translation unit initialized last wins.
   */
  void add(const std::string &key, ChannelTableBuilder builder);

  bool has(const std::string &key) const;

  /**
   * @brief Build the named table.
   * @throws std::runtime_error naming every registered key, because the
   *         usual cause is a typo in a namelist and the fix is the list.
   */
  ChannelTable get(const std::string &key) const;

  /// @brief Convenience for the usual "family" + "component" call site.
  ChannelTable get(const std::string &family,
                   const std::string &component) const {
    return get(family + "/" + component);
  }

  /// @brief Every registered key, sorted, for errors and tools.
  std::vector<std::string> keys() const;

private:
  ChannelRegistry() = default;
  std::map<std::string, ChannelTableBuilder> m_builders;
};

/**
 * @brief Register a channel table at static-initialization time.
 *
 * Declare one of these at file scope in the translation unit that knows a
 * checkpoint's layout:
 * @code
 * static const emulator::RegisterChannelTable
 *     reg_samudra("SamudrACE-E3SMv3/ocn", build_samudra_ocean_table);
 * @endcode
 */
struct RegisterChannelTable {
  RegisterChannelTable(const std::string &key, ChannelTableBuilder builder);
};

} // namespace emulator

#endif // E3SM_EMULATOR_CHANNEL_REGISTRY_HPP
