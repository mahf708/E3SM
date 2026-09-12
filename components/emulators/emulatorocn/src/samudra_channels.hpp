/**
 * @file samudra_channels.hpp
 * @brief Pull in the checkpoint channel-table registrations.
 *
 * The tables register themselves from static initializers, and a static
 * library drops any object file no symbol refers to -- so without this the
 * registry would simply be empty in the executable, and the failure looks
 * like a namelist typo ("no channel table ...") a long way from the cause.
 *
 * Anything that resolves an ocean channel table by name calls this first.
 */

#ifndef EMULATOROCN_SAMUDRA_CHANNELS_HPP
#define EMULATOROCN_SAMUDRA_CHANNELS_HPP

namespace emulator {
namespace ocn {

/// @brief Force samudra_channels.cpp to be linked in.  Idempotent, cheap.
void link_samudra_channels();

} // namespace ocn
} // namespace emulator

#endif // EMULATOROCN_SAMUDRA_CHANNELS_HPP
