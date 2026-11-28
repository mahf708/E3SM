// Cost of one NamedHook::run() (copy-in, backend, checks) vs batch size.
//   bench_named_hook <contract.yaml> <package> <reps> <n1> [n2 ...]
// Prints CSV: backend,n,seconds_per_call(median),p10,p90,ns_per_point.
// Inputs: with HOOK_BENCH_DIST=p3, drawn like the P3 reference data (log-uniform
// qc in 1e-6..2e-3 with 20% clear, nc 1e7..3e8, qr 1e-8..3e-4 with 40% dry,
// nr 1e2..1e5, rho 0.7..1.25). Otherwise synthetic (q ~1e-4, n ~1e8, else ~1).
// Params = 100 (e.g. dt). Each call is timed separately.
#include "named_hook.hpp"

#include <algorithm>
#include <chrono>
#include <random>
#include <vector>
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
    const bool p3 = std::getenv("HOOK_BENCH_DIST") && std::string(std::getenv("HOOK_BENCH_DIST")) == "p3";
    auto fill = [&] {
      std::mt19937_64 rng(1);
      std::uniform_real_distribution<double> u(0.0, 1.0);
      auto logu = [&](double a, double b) { return std::pow(10.0, a + (b - a) * u(rng)); };
      std::vector<double> qc(n), qr(n);
      for (std::int64_t i = 0; i < n; ++i) {
        qc[i] = u(rng) < 0.2 ? 0.0 : logu(-6, -2.7);
        qr[i] = u(rng) < 0.4 ? 0.0 : logu(-8, -3.5);
      }
      for (const auto& f : c.inputs) {
        auto b = h.input(f.name, n);
        for (std::int64_t i = 0; i < n; ++i) {
          if (p3) {
            b[i] = f.name == "qc" ? qc[i] : f.name == "qr" ? qr[i]
                 : f.name == "nc" ? (qc[i] > 0 ? logu(7, 8.5) : 0.0)
                 : f.name == "nr" ? (qr[i] > 0 ? logu(2, 5) : 0.0)
                 : f.name == "rho" ? 0.7 + 0.55 * u(rng) : 1.0;
          } else {
            const double base = f.name[0] == 'q' ? 1e-4 : f.name[0] == 'n' ? 1e8 : 1.0;
            b[i] = base * (1.0 + 0.9 * std::sin(0.37 * i));
          }
        }
      }
      for (const auto& p : c.params) h.set_param(p.name, 100.0);
    };
    fill();   // inputs stay in the hook's buffers; only run() is timed
    h.run(n); // warm-up
    std::vector<double> t(reps);
    for (int r = 0; r < reps; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      h.run(n);
      t[r] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    std::sort(t.begin(), t.end());
    const double med = t[reps / 2], p10 = t[reps / 10], p90 = t[(9 * reps) / 10];
    std::printf("%s,%lld,%.4e,%.4e,%.4e,%.2f\n", backend.c_str(), static_cast<long long>(n), med, p10, p90, 1e9 * med / n);
    std::fflush(stdout);
  }
  return 0;
}
