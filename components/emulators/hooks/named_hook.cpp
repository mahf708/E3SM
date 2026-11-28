#include "named_hook.hpp"
#include "sha256.hpp"

#include <create_inference_backend.hpp>
#include <inference_backend.hpp>
#include <tensor.hpp>

#include <fpe_guard.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <sstream>

namespace e3sm::hooks {

namespace fs = std::filesystem;
namespace inf = e3sm::emulator::inference;

Mode mode_from_string(const std::string& s) {
  if (s == "off") return Mode::Off;
  if (s == "shadow") return Mode::Shadow;
  if (s == "replace") return Mode::Replace;
  throw HookError("hook mode '" + s + "' is not one of off|shadow|replace");
}

OnError on_error_from_string(const std::string& s, Mode m) {
  if (s == "abort") return OnError::Abort;
  if (s == "native") return OnError::Native;
  // auto: a shadow hook must never stop a run; a replace hook must not fail silently
  if (s == "auto" || s.empty()) return m == Mode::Replace ? OnError::Abort : OnError::Native;
  throw HookError("hook on_error '" + s + "' is not one of abort|native|auto");
}

std::string to_string(Mode m) {
  return m == Mode::Off ? "off" : m == Mode::Shadow ? "shadow" : "replace";
}

namespace {

// Python caches modules by name: module -> the package dir it was loaded from.
std::map<std::string, std::string>& python_modules() {
  static std::map<std::string, std::string> m;
  return m;
}

std::optional<double> get_number(const YAML::Node& f, const char* key) {
  if (!f[key]) return std::nullopt;
  return f[key].as<double>(); // yaml-cpp reads 0, 1e-3 and .inf alike
}

// Keeps file order: libtorch takes inputs positionally in contract order.
std::vector<FieldSpec> read_specs(const YAML::Node& p, const char* section) {
  std::vector<FieldSpec> v;
  if (!p[section]) return v;
  for (const auto& kv : p[section]) {
    const auto name = kv.first.as<std::string>();
    const auto& f = kv.second;
    FieldSpec spec{name, f["units"] ? f["units"].as<std::string>() : ""};
    if (spec.units.empty())
      throw HookError(std::string(section) + "." + name + ": units are mandatory");
    spec.min = get_number(f, "min");
    spec.max = get_number(f, "max");
    if (f["dims"]) spec.dims = f["dims"].as<std::vector<std::string>>();
    v.push_back(std::move(spec));
  }
  return v;
}

} // namespace

Contract Contract::from_yaml(const std::string& path) {
  Contract c;
  YAML::Node p;
  try {
    p = YAML::LoadFile(path);
  } catch (const std::exception& e) {
    throw HookError("cannot read hook contract '" + path + "': " + e.what());
  }
  if (!p["site"] || !p["version"]) throw HookError(path + ": needs site and version");
  c.site = p["site"].as<std::string>();
  c.version = p["version"].as<int>();
  c.granularity = p["granularity"] ? p["granularity"].as<std::string>() : "pointwise";
  c.inputs = read_specs(p, "inputs");
  c.params = read_specs(p, "params");
  c.outputs = read_specs(p, "outputs");
  if (p["masks"])
    for (const auto& kv : p["masks"]) {
      FieldSpec m{kv.first.as<std::string>(), "1", 0.0, 1.0, {}};
      if (kv.second.IsMap() && kv.second["dims"]) m.dims = kv.second["dims"].as<std::vector<std::string>>();
      c.masks.push_back(m.name);
      c.mask_specs.push_back(std::move(m));
    }
  if (p["batch"]) c.batch = p["batch"].as<std::vector<std::string>>();
  if (c.outputs.empty()) throw HookError(c.site + ": contract has no outputs");
  auto any_dims = [](const std::vector<FieldSpec>& v) {
    return std::any_of(v.begin(), v.end(), [](auto& f) { return !f.dims.empty(); });
  };
  c.has_dims = any_dims(c.inputs) || any_dims(c.outputs) || any_dims(c.mask_specs);
  // Every dim a field names must be a batch dim
  for (const auto* v : {&c.inputs, &c.outputs, &c.mask_specs})
    for (const auto& f : *v)
      for (const auto& d : f.dims)
        if (std::find(c.batch.begin(), c.batch.end(), d) == c.batch.end())
          throw HookError(c.site + ": field '" + f.name + "' uses dim '" + d + "', not in batch");
  return c;
}

const FieldSpec* Contract::find(const std::vector<FieldSpec>& v,
                                const std::string& n) const {
  auto it = std::find_if(v.begin(), v.end(), [&](auto& f) { return f.name == n; });
  return it == v.end() ? nullptr : &*it;
}

NamedHook::NamedHook() = default;
NamedHook::~NamedHook() {
  if (backend_) {
    try { backend_->finalize(); } catch (...) {}
  }
}
NamedHook::NamedHook(NamedHook&&) noexcept = default;
NamedHook& NamedHook::operator=(NamedHook&&) noexcept = default;

NamedHook::NamedHook(const std::string& contract_path, const HookOptions& opts)
    : mode_(mode_from_string(opts.mode)),
      on_error_(on_error_from_string(opts.on_error, mode_from_string(opts.mode))),
      contract_(Contract::from_yaml(contract_path)),
      max_fallbacks_(opts.max_fallbacks) {
  // The host was written against one site@version; anything else is refused,
  // even when off (a wrong contract file is a configuration error).
  if (!opts.expect.empty() && opts.expect != contract_.key())
    throw HookError("hook contract is " + contract_.key() + ", the host expects " + opts.expect);
  if (mode_ == Mode::Off) return; // nothing loaded, nothing allocated

  const auto& site = contract_.key();
  package_dir_ = opts.package;
  const fs::path pkg = fs::path(package_dir_) / "package.yaml";
  if (!fs::exists(pkg)) throw HookError(site + ": no package.yaml in '" + package_dir_ + "'");
  const auto p = YAML::LoadFile(pkg.string());
  auto str = [&](const char* k) {
    if (!p[k]) throw HookError(site + ": package.yaml has no '" + k + "'");
    return p[k].as<std::string>();
  };

  // 1. The package implements exactly this site and version.
  const auto implements = str("implements");
  if (implements != site)
    throw HookError(site + ": package implements '" + implements + "'");

  // 2. Units: the package states what it assumes for every field; no conversion.
  const auto units = p["units"];
  auto check_units = [&](const std::vector<FieldSpec>& v) {
    for (const auto& f : v) {
      if (!units || !units[f.name])
        throw HookError(site + ": package does not state units of '" + f.name + "'");
      const auto u = units[f.name].as<std::string>();
      if (u != f.units)
        throw HookError(site + ": '" + f.name + "' is " + f.units +
                        " in the contract but " + u + " in the package");
    }
  };
  check_units(contract_.inputs);
  check_units(contract_.params);
  check_units(contract_.outputs);

  // 2b. Params the package can be used with (e.g. the time step it was trained
  //     for): set_param refuses values outside these ranges.
  if (p["params"]) {
    for (const auto& kv : p["params"]) {
      const auto name = kv.first.as<std::string>();
      if (!contract_.find(contract_.params, name))
        throw HookError(site + ": package.yaml params: '" + name + "' is not a contract param");
      param_ranges_[name] = {get_number(kv.second, "min").value_or(-std::numeric_limits<double>::max()),
                             get_number(kv.second, "max").value_or(std::numeric_limits<double>::max())};
    }
  }

  // 3. Checksums of every listed file; the package's identity is the hash of
  //    package.yaml, which contains them.
  // Pinned = the files that compute (the model, and the python module if it is
  // in the package) are among the checksummed files.
  {
    std::vector<std::string> must;
    if (p["model"]) must.push_back(p["model"].as<std::string>());
    if (p["options"] && p["options"]["python_module"]) {
      const auto mod = p["options"]["python_module"].as<std::string>() + ".py";
      if (fs::exists(fs::path(package_dir_) / mod)) must.push_back(mod);
    }
    pinned_ = p["sha256"] && p["sha256"].size() > 0;
    for (const auto& f : must)
      if (!p["sha256"] || !p["sha256"][f]) pinned_ = false;
  }
  if (p["sha256"]) {
    for (const auto& kv : p["sha256"]) {
      const auto file = kv.first.as<std::string>();
      const auto want = kv.second.as<std::string>();
      const auto got = sha256_file((fs::path(package_dir_) / file).string());
      if (want != got)
        throw HookError(site + ": checksum mismatch for " + file);
    }
  }
  package_sha_ = sha256_file(pkg.string());
  // Replace mode commits the package's results to prognostics: it must be
  // identifiable. (shadow, and the stub backend, may run unpinned packages.)
  if (mode_ == Mode::Replace && !pinned_ && p["backend"] && p["backend"].as<std::string>() != "stub")
    throw HookError(site + ": replace mode needs a pinned package (the model and module files must be in sha256)");

  // 4. Backend.
  inf::InferenceConfig cfg;
  const auto backend = str("backend");
  if (p["model"])
    cfg.model_path = (fs::path(package_dir_) / p["model"].as<std::string>()).string();
  cfg.input_channels = static_cast<int>(contract_.inputs.size() + contract_.params.size());
  cfg.output_channels = static_cast<int>(contract_.outputs.size() + contract_.masks.size());
  if (p["options"])
    for (const auto& kv : p["options"])
      cfg.set(kv.first.as<std::string>(), kv.second.as<std::string>());
  std::string path = package_dir_;
  if (!cfg.get("python_path").empty()) {   // the package's own entries, relative to the package
    std::stringstream ss(cfg.get("python_path"));
    for (std::string e; std::getline(ss, e, ':');)
      if (!e.empty()) path += ":" + (fs::path(e).is_absolute() ? e : (fs::path(package_dir_) / e).string());
  }
  if (!opts.python_path.empty()) path += ":" + opts.python_path;
  cfg.set("python_path", path);
  inf::BackendType type = backend == "python"     ? inf::BackendType::PYTHON
                          : backend == "libtorch" ? inf::BackendType::LIBTORCH
                          : backend == "stub"     ? inf::BackendType::STUB
                                                  : throw HookError(site + ": unknown backend " + backend);
  if (type == inf::BackendType::PYTHON) {
    // Python caches modules by name: a second package with the same module name
    // would silently run the first one's code. Refuse instead.
    const auto mod = cfg.get("python_module");
    const auto here = fs::weakly_canonical(fs::path(package_dir_)).string();
    auto it = python_modules().find(mod);
    if (it != python_modules().end() && it->second != here)
      throw HookError(site + ": python module '" + mod + "' is already loaded from package " +
                      it->second + "; rename the module in one of the packages");
    stub_ = false;
    backend_ = inf::create_backend(type, cfg);   // reserve the name only once the import worked
    python_modules()[mod] = here;
  } else {
    stub_ = type == inf::BackendType::STUB;
    backend_ = inf::create_backend(type, cfg);
  }
}

std::string NamedHook::provenance() const {
  std::ostringstream s;
  s << contract_.key() << " mode=" << to_string(mode_);
  if (active()) s << " package=" << package_dir_ << " sha256=" << package_sha_
                  << (pinned_ ? "" : " (NOT pinned: model/module files missing from sha256)")
                  << " backend=" << backend_->name();
  return s.str();
}

void NamedHook::set_dims(const std::map<std::string, std::int64_t>& sizes) {
  for (const auto& d : contract_.batch)
    if (!sizes.count(d)) throw HookError(contract_.site + ": set_dims: no size for '" + d + "'");
  sizes_ = sizes;
}

// The array shape of a field: its dims (after set_dims), or the flat [n].
std::vector<std::int64_t> NamedHook::shape_of(const FieldSpec& f, std::int64_t n) const {
  if (!contract_.has_dims) return {n};
  if (sizes_.empty()) throw HookError(contract_.site + ": this contract has dims: call set_dims() first");
  std::vector<std::int64_t> s;
  for (const auto& d : f.dims.empty() ? contract_.batch : f.dims) {
    auto it = sizes_.find(d);
    if (it == sizes_.end()) throw HookError(contract_.site + ": dim '" + d + "' has no size (set_dims/hook_set_dim)");
    s.push_back(it->second);
  }
  return s;
}

std::span<double> NamedHook::input(const std::string& name, std::int64_t n) {
  const auto* f = contract_.find(contract_.inputs, name);
  if (!f) throw HookError(contract_.site + ": '" + name + "' is not an input");
  if (contract_.has_dims) {
    std::int64_t want = 1;
    for (auto s : shape_of(*f, 0)) want *= s;
    if (n >= 0 && n != want)
      throw HookError(contract_.site + ": input '" + name + "' has " + std::to_string(want) +
                      " points by its dims, the host gives " + std::to_string(n));
    n = want;
  }
  if (n < 0) throw HookError(contract_.site + ": input(name, n) needs n for a contract without dims");
  auto& v = in_[name];
  v.resize(static_cast<std::size_t>(n));
  return v;
}

void NamedHook::set_param(const std::string& name, double value) {
  if (!contract_.find(contract_.params, name))
    throw HookError(contract_.site + ": '" + name + "' is not a param");
  // Out of the package's range: not an exception here, so that on_error decides
  // (a shadow hook must never stop a run); the next run() fails with this reason.
  e3sm::emulator::inference::FpeGuard no_fpe; // a NaN param must not trap here
  param_refusals_.erase(name);
  if (auto r = param_ranges_.find(name); r != param_ranges_.end() &&
      !(value >= r->second.first && value <= r->second.second))
    param_refusals_[name] = "the package is valid for " + name + " in [" + std::to_string(r->second.first) +
                            ", " + std::to_string(r->second.second) + "], the host gives " + std::to_string(value);
  params_[name] = value;
}

std::span<const double> NamedHook::output(const std::string& name) const {
  auto it = out_.find(name);
  if (it == out_.end())
    throw HookError(contract_.site + ": no output '" + name + "' (run() first?)");
  if (!ready_) return {}; // rejected or failed: nothing to read
  return {it->second.data(), it->second.size()};
}

bool NamedHook::run() {
  ready_ = false;
  if (!contract_.has_dims) throw HookError(contract_.site + ": run() without n needs a contract with dims");
  return run_impl(-1);
}

bool NamedHook::run(std::int64_t n) {
  ready_ = false; // nothing from a previous call is readable once a new call starts
  if (contract_.has_dims && n >= 0) {
    // Fortran/C callers pass n; with dims it must agree with the batch size
    std::int64_t total = 1;
    for (const auto& d : contract_.batch) {
      if (!sizes_.count(d)) throw HookError(contract_.site + ": dim '" + d + "' has no size (set_dims/hook_set_dim)");
      total *= sizes_.at(d);
    }
    if (n != total)
      throw HookError(contract_.site + ": run(" + std::to_string(n) + ") but the batch dims give " + std::to_string(total));
    return run_impl(-1);
  }
  return run_impl(n);
}

bool NamedHook::run_impl(std::int64_t n) {
  if (!active()) throw HookError(contract_.site + ": run() on an inactive hook");
  ready_ = false; // outputs are unavailable until this call has passed its checks
  n_ = 0;
  inf::TensorMap in, out;
  auto count = [](const std::vector<std::int64_t>& s) {
    std::int64_t c = 1;
    for (auto x : s) c *= x;
    return c;
  };
  std::int64_t total = 0;
  for (const auto& f : contract_.inputs) {
    auto& v = in_[f.name];
    const auto shape = shape_of(f, n);
    if (static_cast<std::int64_t>(v.size()) != count(shape))
      throw HookError(contract_.site + ": input '" + f.name + "' has " +
                      std::to_string(v.size()) + " points, expected " + std::to_string(count(shape)));
    in.wrap(f.name, e3sm::emulator::ConstFieldView(std::span<const double>(v)), shape);
    total = std::max(total, count(shape));
  }
  std::vector<std::vector<double>> pbuf; // params as 1-element arrays
  pbuf.reserve(contract_.params.size());
  for (const auto& f : contract_.params) {
    auto it = params_.find(f.name);
    if (it == params_.end()) throw HookError(contract_.site + ": param '" + f.name + "' not set");
    pbuf.push_back({it->second});
    in.wrap(f.name, e3sm::emulator::ConstFieldView(std::span<const double>(pbuf.back())), {1});
  }
  auto outs = contract_.outputs;
  for (const auto& m : contract_.mask_specs) outs.push_back(m);
  // Outputs start as NaN, so an output the package forgets to write fails the
  // finite check instead of silently committing zeros (stub: zeros, by design).
  for (const auto& f : outs) {
    auto& v = out_[f.name];
    const auto shape = shape_of(f, n);
    v.assign(static_cast<std::size_t>(count(shape)), stub_ ? 0.0 : std::numeric_limits<double>::quiet_NaN());
    out.wrap(f.name, e3sm::emulator::FieldView(std::span<double>(v)), shape);
    total = std::max(total, count(shape));
  }
  if (n < 0) n = total;
  n_ = n;

  ++stats_.calls;
  stats_.points += n;
  if (total == 0) { ready_ = true; return true; } // empty batches are legal

  // Inputs with declared bounds (the package's training domain, or physical
  // limits) are checked before the backend runs: an out-of-range input fails
  // the batch like a bad output, under the same on_error policy.
  std::string why = param_refusals_.empty() ? std::string() : param_refusals_.begin()->second;
  if (why.empty()) {
    e3sm::emulator::inference::FpeGuard no_fpe;
    for (const auto& f : contract_.inputs) {
      if (!f.min && !f.max) continue;
      const auto& v = in_[f.name];
      const double lo = f.min.value_or(-std::numeric_limits<double>::max());
      const double hi = f.max.value_or(std::numeric_limits<double>::max());
      for (std::size_t i = 0; i < v.size(); ++i)
        if (!(v[i] >= lo && v[i] <= hi)) {
          why = "input " + f.name + " out of its contract range at point " + std::to_string(i) +
                " (value " + std::to_string(v[i]) + ")";
          break;
        }
      if (!why.empty()) break;
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  bool ok = false;
  if (why.empty()) {
    try {
      ok = backend_->infer(in, out);
    } catch (const std::exception& e) {
      why = std::string("backend raised: ") + e.what();
    }
  }
  stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  // Check every output before the host may commit anything. One branch-light
  // pass per output (a NaN fails both comparisons); only on failure a second
  // pass finds the first bad point for the message. Comparisons with NaN raise
  // FE_INVALID, so floating-point traps are masked here.
  e3sm::emulator::inference::FpeGuard no_fpe;
  for (const auto& f : outs) {
    if (!why.empty()) break;
    const auto& v = out_[f.name];
    const auto len = static_cast<std::int64_t>(v.size());
    const bool is_mask = std::find(contract_.masks.begin(), contract_.masks.end(), f.name) != contract_.masks.end();
    // bounds are clamped to finite values, so an infinite output fails even with max: .inf
    const double lo = std::max(f.min.value_or(-std::numeric_limits<double>::max()), -std::numeric_limits<double>::max());
    const double hi = std::min(f.max.value_or(std::numeric_limits<double>::max()), std::numeric_limits<double>::max());
    bool bad = false;
    if (is_mask) {
      for (std::int64_t i = 0; i < len; ++i) bad |= !(v[i] == 0.0 || v[i] == 1.0);
    } else {
      for (std::int64_t i = 0; i < len; ++i) bad |= !(v[i] >= lo && v[i] <= hi);
    }
    if (!bad) continue;
    for (std::int64_t i = 0; i < len; ++i) {
      const double x = v[i];
      if (!std::isfinite(x)) why = f.name + " is not finite";
      else if (is_mask && x != 0.0 && x != 1.0) why = f.name + " is not 0/1";
      else if (x < lo) why = f.name + " below min";
      else if (x > hi) why = f.name + " above max";
      if (!why.empty()) {
        why += " at point " + std::to_string(i) + " (value " + std::to_string(x) + ")";
        break;
      }
    }
  }
  if (!ok && why.empty()) why = "backend reported failure";
  if (why.empty()) { ready_ = true; return true; }

  // Zero every output (not only the masks), so that no NaN reaches host
  // arithmetic, even masked arithmetic under FPE traps.
  for (auto& [name, v] : out_) std::fill(v.begin(), v.end(), 0.0);
  if (on_error_ == OnError::Abort)
    throw HookError(contract_.site + ": " + why + " [on_error=abort]");
  ++stats_.fallbacks;
  if (mode_ == Mode::Replace && max_fallbacks_ >= 0 && stats_.fallbacks > max_fallbacks_)
    throw HookError(contract_.site + ": " + why + " [fallback " + std::to_string(stats_.fallbacks) +
                    " exceeds max_fallbacks=" + std::to_string(max_fallbacks_) + "]");
  ready_ = true; // zeroed outputs, masks 0: the host commits native
  return false;
}

} // namespace e3sm::hooks
