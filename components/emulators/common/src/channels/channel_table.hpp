/**
 * @file channel_table.hpp
 * @brief The channel layout of a traced emulator checkpoint.
 *
 * An ACE-family emulator is a black box that consumes a
 * `[1, n_in, ny, nx]` tensor and produces a `[1, n_out, ny, nx]` one.  The
 * only thing standing between that and a coupled component is knowing which
 * physical field sits in which channel -- so the component can fill the
 * input from the coupler plus its own previous output, pull out the fields
 * the coupler wants back, and name the channels in a restart file.
 *
 * That knowledge is a property of the *checkpoint*, not of the component:
 * the atmosphere and the ocean halves of SamudrACE differ only in their
 * tables.  So it lives here, once, and each component registers the tables
 * it knows how to drive (see channel_registry.hpp).
 *
 * Indices are 0-based and -1 means "this checkpoint does not have that
 * channel", which is a legal and common answer -- ACE2-EAMv3 has no TAUX.
 * Ask with index() when absence is a configuration to handle, and with
 * require() when absence is a bug.
 */

#ifndef E3SM_EMULATOR_CHANNEL_TABLE_HPP
#define E3SM_EMULATOR_CHANNEL_TABLE_HPP

#include <string>
#include <unordered_map>
#include <vector>

namespace emulator {

/// @brief Enough metadata to make a restart file self-describing.
struct ChannelMetadata {
  std::string long_name;
  std::string units;
};

/**
 * @brief Ordered input / output / next-step-forcing channel names.
 *
 * Build with the add_* methods, then call finalize() once.  Everything
 * after that is const; a table is cheap to copy and safe to share.
 */
class ChannelTable {
public:
  ChannelTable() = default;

  /**
   * @brief Start a table.
   * @param emulator_name  The checkpoint this describes, e.g. "SamudrACE-E3SMv3"
   * @param model_dt       The emulator's own timestep, in seconds
   */
  ChannelTable(std::string emulator_name, int model_dt);

  // --- construction ------------------------------------------------------

  void add_input(std::string name);
  void add_output(std::string name);

  /// @brief Declare a next-step forcing channel, appended to the input tensor.
  void add_forcing(std::string name);

  /// @brief Metadata for one channel, matched on the exact name.
  void add_metadata(std::string name, std::string long_name, std::string units);

  /**
   * @brief Metadata for a family of channels, matched on a name prefix.
   *
   * The nineteen depth levels of `salinityCoarsened_*` share one entry.
   * Exact names win over prefixes; among prefixes the longest match wins,
   * so a general rule and a special case can coexist.
   */
  void add_metadata_prefix(std::string prefix, std::string long_name,
                           std::string units);

  /**
   * @brief Resolve the name lookups and the carry-forward map.
   * @throws std::runtime_error on a duplicate input or output name -- which
   *         would otherwise make one of the two unreachable by name.
   */
  void finalize();

  // --- queries -----------------------------------------------------------

  const std::string &emulator_name() const { return m_emulator_name; }
  int model_dt() const { return m_model_dt; }
  bool is_finalized() const { return m_finalized; }

  int n_inputs() const { return static_cast<int>(m_inputs.size()); }
  int n_outputs() const { return static_cast<int>(m_outputs.size()); }
  int n_forcing() const { return static_cast<int>(m_forcing.size()); }

  /// @brief Channels in the tensor actually handed to the model.
  int n_tensor_inputs() const { return n_inputs() + n_forcing(); }

  const std::vector<std::string> &inputs() const { return m_inputs; }
  const std::vector<std::string> &outputs() const { return m_outputs; }
  const std::vector<std::string> &forcing() const { return m_forcing; }

  /// @brief 0-based input index, or -1 if this checkpoint lacks the channel.
  int input_index(const std::string &name) const;

  /// @brief 0-based output index, or -1 if this checkpoint lacks the channel.
  int output_index(const std::string &name) const;

  /// @brief input_index(), but absence is fatal.
  int require_input(const std::string &name) const;

  /// @brief output_index(), but absence is fatal.
  int require_output(const std::string &name) const;

  /**
   * @brief For each input channel, the output channel it is carried forward
   *        from, or -1 when the component has to supply it.
   *
   * This is what makes an emulator autoregressive without the component
   * hard-coding a block layout: every input whose name also names an output
   * is copied from the previous prediction, and the rest -- the static masks
   * and the atmospheric fluxes -- are filled from the coupler.
   */
  const std::vector<int> &input_from_output() const;

  /// @brief Metadata for a channel; falls back to the name and "unknown".
  ChannelMetadata metadata(const std::string &name) const;

private:
  void check_finalized(const char *what) const;

  std::string m_emulator_name = "unset";
  int m_model_dt = 0;

  std::vector<std::string> m_inputs;
  std::vector<std::string> m_outputs;
  std::vector<std::string> m_forcing;

  std::unordered_map<std::string, int> m_input_index;
  std::unordered_map<std::string, int> m_output_index;
  std::vector<int> m_input_from_output;

  std::unordered_map<std::string, ChannelMetadata> m_metadata;
  std::vector<std::pair<std::string, ChannelMetadata>> m_metadata_prefix;

  bool m_finalized = false;
};

} // namespace emulator

#endif // E3SM_EMULATOR_CHANNEL_TABLE_HPP
