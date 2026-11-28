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
OnError on_error_from_string(const std::string& s, Mode m);
std::string to_string(Mode m);

/// One field crossing the site.
struct FieldSpec {
  std::string name;
  std::string units;              ///< UDUNITS string; "1" for dimensionless
  std::optional<double> min, max; ///< valid range (outputs are checked)
  std::vector<std::string> dims;  ///< named dims, slowest first; empty = the contract's batch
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
  std::vector<FieldSpec> mask_specs;          ///< masks as fields (units "1", range [0,1], dims)
  std::vector<std::string> batch; ///< named batch dims (e.g. ncol, nlev); flattened if no field has dims
  bool has_dims = false;          ///< some field declares dims: use set_dims()/run()

  static Contract from_yaml(const std::string& path);
  const FieldSpec* find(const std::vector<FieldSpec>& v, const std::string& n) const;
  std::string key() const { return site + "@" + std::to_string(version); }
};

/// Options that every host adapter maps from its native config format.
struct HookOptions {
  std::string mode = "off";       ///< off | shadow | replace
  std::string package;            ///< directory holding package.yaml
  std::string on_error = "auto";  ///< abort | native | auto (abort in replace, native in shadow)
  std::string python_path;        ///< extra sys.path entries (site-packages)
  std::string expect;             ///< "site@version" the host was written for; refused otherwise
  std::int64_t max_fallbacks = -1; ///< abort after this many fallbacks (-1: no limit)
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

  /// Sizes of the named dims (contracts whose fields declare dims).
  void set_dims(const std::map<std::string, std::int64_t>& sizes);
  /// Dim sizes set so far; set_dims_partial accepts an incomplete set (C ABI sets one at a time).
  const std::map<std::string, std::int64_t>& dims() const { return sizes_; }
  void set_dims_partial(const std::map<std::string, std::int64_t>& sizes) { sizes_ = sizes; }
  /// Buffer for input `name`: n points (flat contracts), or the product of its
  /// dims (after set_dims; n must then equal that product, or be -1).
  std::span<double> input(const std::string& name, std::int64_t n = -1);
  void set_param(const std::string& name, double value);
  /// Output `name` (or mask) from the last run(); n points.
  std::span<const double> output(const std::string& name) const;

  /// Runs the backend on n points and checks outputs (finite, in range,
  /// masks 0/1).  Returns true if outputs may be used.  On a failed check:
  /// on_error=abort throws HookError; on_error=native returns false, zeroes
  /// all outputs (masks included) and counts a fallback (the host then commits native).
  bool run(std::int64_t n);
  /// Same, for contracts with dims (sizes from set_dims).
  bool run();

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
  bool ready_ = false;  ///< outputs of the last run() passed (or were zeroed by) the checks
  std::map<std::string, std::int64_t> sizes_;
  std::vector<std::int64_t> shape_of(const FieldSpec& f, std::int64_t n) const;
  bool run_impl(std::int64_t n);
  std::int64_t max_fallbacks_ = -1;
  std::map<std::string, std::string> param_refusals_; ///< params out of the package's range: fail run()
  bool pinned_ = false;       ///< package.yaml lists sha256 of its files
  bool stub_ = false; ///< stub writes nothing: outputs and masks stay 0 (host commits native)
};

} // namespace e3sm::hooks
#endif
