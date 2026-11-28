/**
 * @file named_hook.hpp
 * @brief Named hooks: a host scheme declares a site with a contract; at run
 *        time a package may shadow or replace it.  See RFC 0001
 *        (github.com/mahf708/named-hooks).
 *
 * The runtime knows nothing about the host's data structures.  The host
 * adapter flattens its data into the hook's contiguous double buffers
 * (input()), calls run(), and reads output().  What the host does with the
 * outputs (merge, limit) is the host's business; mode() tells it which.
 *
 * Prototype: class and method names are not a proposal.
 */
#ifndef E3SM_NAMED_HOOK_HPP
#define E3SM_NAMED_HOOK_HPP

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace e3sm::emulator::inference {
class InferenceBackend;
}

namespace e3sm::hooks {

enum class Mode { Off = 0, Shadow = 1, Replace = 2 };
enum class OnError { Abort = 0, Native = 1 };

Mode mode_from_string(const std::string& s);
OnError on_error_from_string(const std::string& s);
std::string to_string(Mode m);

/// One field crossing the site.
struct FieldSpec {
  std::string name;
  std::string units;              ///< UDUNITS string; "1" for dimensionless
  std::optional<double> min, max; ///< valid range (outputs are checked)
};

/// The contract a scheme team publishes next to its code.
struct Contract {
  std::string site;
  int version = 0;
  std::string granularity;        ///< pointwise | column | patch
  std::vector<FieldSpec> inputs;
  std::vector<FieldSpec> params;  ///< run-time scalars (e.g. dt)
  std::vector<FieldSpec> outputs;
  std::vector<std::string> masks; ///< 0/1 outputs: where the hook claims validity

  static Contract from_yaml(const std::string& path);
  const FieldSpec* find(const std::vector<FieldSpec>& v, const std::string& n) const;
  std::string key() const { return site + "@" + std::to_string(version); }
};

/// Options that every host adapter maps from its native config format.
struct HookOptions {
  std::string mode = "off";       ///< off | shadow | replace
  std::string package;            ///< directory holding package.yaml
  std::string on_error = "abort"; ///< abort | native
  std::string python_path;        ///< extra sys.path entries (site-packages)
};

/// Thrown on contract/package mismatch at init, or with on_error=abort.
class HookError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct HookStats {
  std::int64_t calls = 0;     ///< run() calls
  std::int64_t points = 0;    ///< points sent to the backend
  std::int64_t fallbacks = 0; ///< batches that fell back to native
  double seconds = 0;         ///< wall time inside the backend
};

class NamedHook {
public:
  /// An inert hook (mode off). Costs nothing.
  NamedHook();
  /// Reads the contract; if mode != off, loads and checks the package.
  NamedHook(const std::string& contract_path, const HookOptions& opts);
  ~NamedHook();
  NamedHook(NamedHook&&) noexcept;
  NamedHook& operator=(NamedHook&&) noexcept;

  bool active() const { return mode_ != Mode::Off; }
  Mode mode() const { return mode_; }
  const Contract& contract() const { return contract_; }
  const HookStats& stats() const { return stats_; }
  /// "p3.warm_rain@1 mode=shadow package=... sha256=..." for history metadata.
  std::string provenance() const;

  /// Buffer for input `name`, resized to n points (contiguous, host memory).
  std::span<double> input(const std::string& name, std::int64_t n);
  void set_param(const std::string& name, double value);
  /// Output `name` (or mask) from the last run(); n points.
  std::span<const double> output(const std::string& name) const;

  /// Runs the backend on n points and checks outputs (finite, in range,
  /// masks 0/1).  Returns true if outputs may be used.  On a failed check:
  /// on_error=abort throws HookError; on_error=native returns false, zeroes
  /// all outputs (masks included) and counts a fallback (the host then commits native).
  bool run(std::int64_t n);

private:
  Mode mode_ = Mode::Off;
  OnError on_error_ = OnError::Abort;
  Contract contract_;
  std::string package_dir_, package_sha_;
  std::unique_ptr<e3sm::emulator::inference::InferenceBackend> backend_;
  std::map<std::string, std::vector<double>> in_, out_;
  std::map<std::string, double> params_;
  std::map<std::string, std::pair<double, double>> param_ranges_; ///< from package.yaml params:
  HookStats stats_;
  std::int64_t n_ = 0;
  bool stub_ = false; ///< stub writes nothing: outputs and masks stay 0 (host commits native)
};

} // namespace e3sm::hooks
#endif
