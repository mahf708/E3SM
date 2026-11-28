// C ABI for Fortran hosts (EAM, ELM). Every function returns 0 on success
// and nonzero on error; the message is in hook_last_error(). No C++
// exception crosses this boundary.
#include "named_hook.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>

using e3sm::hooks::HookOptions;
using e3sm::hooks::NamedHook;

namespace {
thread_local char g_err[1024] = "";
void set_err(const char* m) noexcept {
  std::strncpy(g_err, m, sizeof(g_err) - 1);
  g_err[sizeof(g_err) - 1] = '\0';
}
template <class F> int guard(F&& f) noexcept {
  try {
    f();
    return 0;
  } catch (const std::exception& e) {
    set_err(e.what());
  } catch (...) {
    set_err("unknown error");
  }
  return 1;
}
NamedHook* H(void* h) {
  if (!h) throw e3sm::hooks::HookError("null hook handle (hook_create failed?)");
  return static_cast<NamedHook*>(h);
}
} // namespace

extern "C" {

int hook_create(const char* contract, const char* mode, const char* package,
                const char* on_error, const char* python_path, void** handle) {
  *handle = nullptr;
  return guard([&] {
    HookOptions o{mode, package, on_error, python_path};
    *handle = new NamedHook(contract, o);
  });
}

// Same, with the host's expected site@version ("" for none) and max_fallbacks (-1: none).
int hook_create2(const char* contract, const char* mode, const char* package,
                 const char* on_error, const char* python_path, const char* expect,
                 std::int64_t max_fallbacks, void** handle) {
  *handle = nullptr;
  return guard([&] {
    HookOptions o{mode, package, on_error, python_path};
    o.expect = expect;
    o.max_fallbacks = max_fallbacks;
    *handle = new NamedHook(contract, o);
  });
}

void hook_destroy(void* h) { delete static_cast<NamedHook*>(h); } // null is fine

int hook_set_dim(void* h, const char* name, std::int64_t size) {
  return guard([&] {
    auto* k = H(h);
    std::map<std::string, std::int64_t> s = k->dims();
    s[name] = size;
    k->set_dims_partial(s);
  });
}

int hook_mode(void* h) { return h ? static_cast<int>(H(h)->mode()) : 0; }

int hook_set_input(void* h, const char* name, const double* x, std::int64_t n) {
  return guard([&] {
    auto buf = H(h)->input(name, n);
    std::copy(x, x + n, buf.begin());
  });
}

int hook_set_param(void* h, const char* name, double v) {
  return guard([&] { H(h)->set_param(name, v); });
}

// ok = 1 if outputs may be used, 0 if the batch fell back to native.
int hook_run(void* h, std::int64_t n, int* ok) {
  *ok = 0;
  return guard([&] { *ok = H(h)->run(n) ? 1 : 0; });
}

int hook_get_output(void* h, const char* name, double* y, std::int64_t n) {
  return guard([&] {
    auto out = H(h)->output(name);
    if (static_cast<std::int64_t>(out.size()) != n)
      throw e3sm::hooks::HookError(std::string(name) + ": size mismatch");
    std::copy(out.begin(), out.end(), y);
  });
}

// Copies the provenance string (truncated) into buf of length len.
void hook_provenance(void* h, char* buf, int len) {
  if (len <= 0) return;
  buf[0] = '\0';
  guard([&] {
    const auto s = H(h)->provenance();
    const int n = std::min<int>(len - 1, static_cast<int>(s.size()));
    std::memcpy(buf, s.data(), n);
    buf[n] = '\0';
  });
}

void hook_last_error(char* buf, int len) {
  if (len <= 0) return;
  std::strncpy(buf, g_err, len - 1);
  buf[len - 1] = '\0';
}
}
