// Cost of one NamedHook::run() (copy-in, backend, checks) vs batch size.
//   bench_named_hook <contract.yaml> <package> <reps> <n1> [n2 ...]
// Prints CSV: backend,n,seconds_per_call,ns_per_point. Inputs are synthetic:
// names starting with q -> ~1e-4 (mixing ratios), n -> ~1e8 (numbers), rho -> 1,
// anything else -> ~1. Params = 100 (e.g. dt). Values vary across points.
#include "named_hook.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace e3sm::hooks;

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s contract package reps n1 [n2 ...]\n", argv[0]);
    return 2;
  }
  HookOptions o;
  o.mode = "shadow";
  o.package = argv[2];
  if (const char* pp = std::getenv("HOOK_PYTHON_PATH")) o.python_path = pp;
  NamedHook h(argv[1], o);
  const int reps = std::atoi(argv[3]);
  const auto& c = h.contract();
  std::string backend = h.provenance();
  backend = backend.substr(backend.rfind("backend=") + 8);
  for (int a = 4; a < argc; ++a) {
    const std::int64_t n = std::atoll(argv[a]);
    auto fill = [&] {
      for (const auto& f : c.inputs) {
        auto b = h.input(f.name, n);
        const double base = f.name[0] == 'q' ? 1e-4 : f.name[0] == 'n' ? 1e8 : 1.0;
        for (std::int64_t i = 0; i < n; ++i) b[i] = base * (1.0 + 0.9 * std::sin(0.37 * i));
      }
      for (const auto& p : c.params) h.set_param(p.name, 100.0);
    };
    fill();   // inputs stay in the hook's buffers; only run() is timed
    h.run(n); // warm-up
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) h.run(n);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
    std::printf("%s,%lld,%.3e,%.2f\n", backend.c_str(), static_cast<long long>(n), s, 1e9 * s / n);
    std::fflush(stdout);
  }
  return 0;
}
