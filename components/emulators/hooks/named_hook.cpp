#include "named_hook.hpp"
#include "sha256.hpp"

#include <create_inference_backend.hpp>
#include <inference_backend.hpp>
#include <tensor.hpp>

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

OnError on_error_from_string(const std::string& s) {
  if (s == "abort") return OnError::Abort;
  if (s == "native") return OnError::Native;
  throw HookError("hook on_error '" + s + "' is not one of abort|native");
}

std::string to_string(Mode m) {
  return m == Mode::Off ? "off" : m == Mode::Shadow ? "shadow" : "replace";
}

namespace {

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
    for (const auto& kv : p["masks"]) c.masks.push_back(kv.first.as<std::string>());
  if (c.outputs.empty()) throw HookError(c.site + ": contract has no outputs");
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
      on_error_(on_error_from_string(opts.on_error)),
      contract_(Contract::from_yaml(contract_path)) {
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
  if (!opts.python_path.empty()) path += ":" + opts.python_path;
  if (!cfg.get("python_path").empty()) path += ":" + cfg.get("python_path");
  cfg.set("python_path", path);
  inf::BackendType type = backend == "python"     ? inf::BackendType::PYTHON
                          : backend == "libtorch" ? inf::BackendType::LIBTORCH
                          : backend == "stub"     ? inf::BackendType::STUB
                                                  : throw HookError(site + ": unknown backend " + backend);
  stub_ = type == inf::BackendType::STUB;
  backend_ = inf::create_backend(type, cfg);
}

std::string NamedHook::provenance() const {
  std::ostringstream s;
  s << contract_.key() << " mode=" << to_string(mode_);
  if (active()) s << " package=" << package_dir_ << " sha256=" << package_sha_
                  << " backend=" << backend_->name();
  return s.str();
}

std::span<double> NamedHook::input(const std::string& name, std::int64_t n) {
  if (!contract_.find(contract_.inputs, name))
    throw HookError(contract_.site + ": '" + name + "' is not an input");
  auto& v = in_[name];
  v.resize(static_cast<std::size_t>(n));
  return v;
}

void NamedHook::set_param(const std::string& name, double value) {
  if (!contract_.find(contract_.params, name))
    throw HookError(contract_.site + ": '" + name + "' is not a param");
  if (auto r = param_ranges_.find(name); r != param_ranges_.end() &&
      !(value >= r->second.first && value <= r->second.second))
    throw HookError(contract_.site + ": the package is valid for " + name + " in [" +
                    std::to_string(r->second.first) + ", " + std::to_string(r->second.second) +
                    "], the host gives " + std::to_string(value));
  params_[name] = value;
}

std::span<const double> NamedHook::output(const std::string& name) const {
  auto it = out_.find(name);
  if (it == out_.end())
    throw HookError(contract_.site + ": no output '" + name + "' (run() first?)");
  return {it->second.data(), static_cast<std::size_t>(n_)};
}

bool NamedHook::run(std::int64_t n) {
  if (!active()) throw HookError(contract_.site + ": run() on an inactive hook");
  n_ = 0; // outputs are unavailable until this call has checked its inputs
  inf::TensorMap in, out;
  const std::vector<std::int64_t> dims{n};
  for (const auto& f : contract_.inputs) {
    auto& v = in_[f.name];
    if (static_cast<std::int64_t>(v.size()) != n)
      throw HookError(contract_.site + ": input '" + f.name + "' has " +
                      std::to_string(v.size()) + " points, run() got " + std::to_string(n));
    in.wrap(f.name, e3sm::emulator::ConstFieldView(std::span<const double>(v)), dims);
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
  for (const auto& m : contract_.masks) outs.push_back({m, "1", 0.0, 1.0});
  // Outputs start as NaN, so an output the package forgets to write fails the
  // finite check instead of silently committing zeros (stub: zeros, by design).
  for (const auto& f : outs) {
    auto& v = out_[f.name];
    v.assign(static_cast<std::size_t>(n), stub_ ? 0.0 : std::numeric_limits<double>::quiet_NaN());
    out.wrap(f.name, e3sm::emulator::FieldView(std::span<double>(v)), dims);
  }
  n_ = n;

  ++stats_.calls;
  stats_.points += n;
  if (n == 0) return true; // empty batches are legal

  const auto t0 = std::chrono::steady_clock::now();
  bool ok = false;
  std::string why;
  try {
    ok = backend_->infer(in, out);
  } catch (const std::exception& e) {
    why = std::string("backend raised: ") + e.what();
  }
  stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  // Check every output before the host may commit anything. One branch-light
  // pass per output (a NaN fails both comparisons); only on failure a second
  // pass finds the first bad point for the message.
  for (const auto& f : outs) {
    if (!why.empty()) break;
    const auto& v = out_[f.name];
    const bool is_mask = std::find(contract_.masks.begin(), contract_.masks.end(), f.name) != contract_.masks.end();
    const double lo = f.min.value_or(-std::numeric_limits<double>::max());
    const double hi = f.max.value_or(std::numeric_limits<double>::max());
    bool bad = false;
    if (is_mask) {
      for (std::int64_t i = 0; i < n; ++i) bad |= !(v[i] == 0.0 || v[i] == 1.0);
    } else {
      for (std::int64_t i = 0; i < n; ++i) bad |= !(v[i] >= lo && v[i] <= hi);
    }
    if (!bad) continue;
    for (std::int64_t i = 0; i < n; ++i) {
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
  if (why.empty()) return true;

  if (on_error_ == OnError::Abort)
    throw HookError(contract_.site + ": " + why + " [on_error=abort]");
  ++stats_.fallbacks;
  // Zero every output (not only the masks), so that no NaN reaches host
  // arithmetic, even masked arithmetic under FPE traps.
  for (auto& [name, v] : out_) std::fill(v.begin(), v.end(), 0.0);
  return false;
}

} // namespace e3sm::hooks
