// Several named hooks in one process, called one after another per "step", as a host
// with several emulated processes would; and the single-hook case (K = 1) for rank
// scaling (one process per core, launched by srun).
//
//   bench_multi_hook <n> <contract>:<package> [<contract>:<package> ...]
//
// Environment (all optional):
//   HOOK_BENCH_TAG      label of the CSV rows                                  (run)
//   HOOK_BENCH_WARMUP   warm-up steps                                           (20)
//   HOOK_BENCH_STEPS    timed steps                                             (200)
//   HOOK_BENCH_START    unix time (s) at which step 0 starts: a common start for
//                       concurrent processes (they wait for it after their init)
//   HOOK_BENCH_PERIOD   seconds between step starts; steps are released on this
//                       clock, so concurrent processes burst together like model
//                       steps (0: back to back)                                 (0)
//   HOOK_BENCH_HOLD     seconds to keep running untimed steps afterwards, so that
//                       slower processes still see the load                     (0)
//   HOOK_BENCH_EVICT_MB touch a buffer of this size between steps (cold caches) (0)
//   HOOK_BENCH_THREADS  1: each hook in its own host thread within a step       (0)
//   HOOK_BENCH_DUMP     directory: write <tag>.<pid>.steps with every step's time
// cpus = <allowed CPU count>@<first CPU>; threads = the process's threads at the end.
// Rows: tag,K,hook,backend,n,init_s,median_s,p90_s,p99_s,max_s,rss_mb,hwm_mb,threads,cpus,isolated
// (hook = "step" for the whole step). Hook rows end with h=<FNV-1a of all outputs> nz=<non-zero values>,
// to compare a hook with its solo run. isolated: hook 0's outputs, computed alone
// before any other hook existed, are bit-identical after all hooks have run.
#include "named_hook.hpp"

#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace e3sm::hooks;
using clk = std::chrono::steady_clock;

static double env_d(const char* k, double d) { const char* v = std::getenv(k); return v ? std::atof(v) : d; }

static double status(const char* key) {   // VmRSS, VmHWM (MB) or Threads from /proc/self/status
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind(key, 0) == 0) {
      const double v = std::atof(line.c_str() + std::strlen(key));
      return std::string(key) == "Threads:" ? v : v / 1024.0;
    }
  return -1;
}

static std::string cpus() {               // CPUs this process may run on: "<count>@<first>"
  cpu_set_t s;
  CPU_ZERO(&s);
  sched_getaffinity(0, sizeof(s), &s);
  int first = -1;
  for (int c = 0; c < CPU_SETSIZE && first < 0; ++c)
    if (CPU_ISSET(c, &s)) first = c;
  return std::to_string(CPU_COUNT(&s)) + "@" + std::to_string(first);
}

static void fill(NamedHook& h, std::int64_t n) {
  const auto& c = h.contract();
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
      if (f.name == "qc") b[i] = qc[i];
      else if (f.name == "qr") b[i] = qr[i];
      else if (f.name == "nc") b[i] = qc[i] > 0 ? logu(7, 8.5) : 0.0;
      else if (f.name == "nr") b[i] = qr[i] > 0 ? logu(2, 5) : 0.0;
      else if (f.name == "rho") b[i] = 0.7 + 0.55 * u(rng);
      else {   // other sites: inside the contract's range
        const double lo = f.min ? *f.min : 0.0, hi = f.max ? *f.max : lo + 1.0;
        b[i] = lo + (std::isfinite(hi - lo) ? hi - lo : 1.0) * (0.25 + 0.5 * u(rng));
      }
    }
  }
  for (const auto& p : c.params)
    h.set_param(p.name, (p.min || p.max) ? 0.5 * ((p.min ? *p.min : 100.0) + (p.max ? *p.max : 100.0)) : 100.0);
}

static std::vector<double> outputs(const NamedHook& h) {
  std::vector<double> o;
  for (const auto& f : h.contract().outputs) {
    auto s = h.output(f.name);
    o.insert(o.end(), s.begin(), s.end());
  }
  return o;
}

// FNV-1a over the bytes of every output: compare a hook's outputs across runs (solo vs with others)
static std::string hash_outputs(const std::vector<double>& o) {
  std::uint64_t h = 1469598103934665603ULL;
  const auto* b = reinterpret_cast<const unsigned char*>(o.data());
  for (std::size_t i = 0; i < o.size() * sizeof(double); ++i) { h ^= b[i]; h *= 1099511628211ULL; }
  std::size_t nz = 0;
  for (double x : o) nz += x != 0.0;
  char buf[64];
  std::snprintf(buf, sizeof(buf), "h=%016llx nz=%zu", static_cast<unsigned long long>(h), nz);
  return buf;
}

struct Stat { double med, p90, p99, max; };
static Stat stats(std::vector<double> t) {
  std::sort(t.begin(), t.end());
  const std::size_t r = t.size();
  return {t[r / 2], t[(9 * r) / 10], t[std::min(r - 1, (99 * r) / 100)], t.back()};
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s n contract:package [contract:package ...]\n", argv[0]);
    return 2;
  }
  const std::int64_t n = std::atoll(argv[1]);
  const std::string tag = std::getenv("HOOK_BENCH_TAG") ? std::getenv("HOOK_BENCH_TAG") : "run";
  const int warmup = static_cast<int>(env_d("HOOK_BENCH_WARMUP", 20));
  const int steps = static_cast<int>(env_d("HOOK_BENCH_STEPS", 200));
  const double period = env_d("HOOK_BENCH_PERIOD", 0), hold = env_d("HOOK_BENCH_HOLD", 0);
  const bool threaded = env_d("HOOK_BENCH_THREADS", 0) > 0;
  std::vector<char> evict(static_cast<std::size_t>(env_d("HOOK_BENCH_EVICT_MB", 0) * 1048576.0));

  HookOptions o;
  o.mode = "shadow";
  if (const char* pp = std::getenv("HOOK_PYTHON_PATH")) o.python_path = pp;
  const int K = argc - 2;
  std::vector<NamedHook> hooks;
  hooks.reserve(K);
  std::vector<double> init_s;
  std::vector<std::string> backend;
  std::vector<double> ref0;
  for (int k = 0; k < K; ++k) {
    const std::string arg = argv[2 + k];
    const auto colon = arg.find(':');
    o.package = arg.substr(colon + 1);
    const auto t0 = clk::now();
    hooks.emplace_back(arg.substr(0, colon), o);
    auto& h = hooks.back();
    fill(h, n);
    h.run(n);   // first call (lazy init, CUDA context) counts as init
    init_s.push_back(std::chrono::duration<double>(clk::now() - t0).count());
    const std::string b = h.provenance();
    backend.push_back(b.substr(b.rfind("backend=") + 8));
    if (k == 0) ref0 = outputs(h);   // hook 0 alone
  }
  const double rss = status("VmRSS:");

  auto one_step = [&](std::vector<double>* tk) {
    if (threaded && K > 1) {
      std::vector<std::thread> th;
      for (int k = 0; k < K; ++k)
        th.emplace_back([&, k] {
          const auto t0 = clk::now();
          hooks[k].run(n);
          if (tk) (*tk)[k] = std::chrono::duration<double>(clk::now() - t0).count();
        });
      for (auto& t : th) t.join();
    } else {
      for (int k = 0; k < K; ++k) {
        const auto t0 = clk::now();
        hooks[k].run(n);
        if (tk) (*tk)[k] = std::chrono::duration<double>(clk::now() - t0).count();
      }
    }
  };
  auto thrash = [&] { for (std::size_t i = 0; i < evict.size(); i += 64) evict[i] = static_cast<char>(evict[i] + 1); };

  for (int w = 0; w < warmup; ++w) one_step(nullptr);
  // Common start, then steps released on the period clock
  const double start = env_d("HOOK_BENCH_START", 0);
  auto wall = [] { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); };
  if (start > 0) {
    const double wait = start - wall();
    if (wait > 0) std::this_thread::sleep_for(std::chrono::duration<double>(wait));
  }
  const double t_start = wall();
  std::vector<std::vector<double>> t(K, std::vector<double>(steps));
  std::vector<double> step(steps), tk(K);
  int late = 0;
  for (int r = 0; r < steps; ++r) {
    if (period > 0) {
      const double wait = t_start + r * period - wall();
      if (wait > 0) std::this_thread::sleep_for(std::chrono::duration<double>(wait));
      else ++late;
    }
    thrash();
    const auto s0 = clk::now();
    one_step(&tk);
    step[r] = std::chrono::duration<double>(clk::now() - s0).count();
    for (int k = 0; k < K; ++k) t[k][r] = tk[k];
  }
  const double t_end = wall();
  while (wall() < t_end + hold) { thrash(); one_step(nullptr); }

  const bool isolated = std::memcmp(ref0.data(), outputs(hooks[0]).data(), ref0.size() * sizeof(double)) == 0;
  const double hwm = status("VmHWM:"), nthreads = status("Threads:");
  const std::string cpu = cpus();
  for (int k = 0; k < K; ++k) {
    const auto s = stats(t[k]);
    const std::string iso = (k == 0 ? (isolated ? "yes " : "NO ") : "") + hash_outputs(outputs(hooks[k])) +
                            " fb=" + std::to_string(hooks[k].stats().fallbacks);   // rejected batches (shadow: silent)
    std::printf("%s,%d,%d,%s,%lld,%.4e,%.4e,%.4e,%.4e,%.4e,%.0f,%.0f,%.0f,%s,%s\n", tag.c_str(), K, k,
                backend[k].c_str(), static_cast<long long>(n), init_s[k], s.med, s.p90, s.p99, s.max, rss, hwm,
                nthreads, cpu.c_str(), iso.c_str());
  }
  const auto s = stats(step);
  std::printf("%s,%d,step,all,%lld,,%.4e,%.4e,%.4e,%.4e,%.0f,%.0f,%.0f,%s,%s%s\n", tag.c_str(), K,
              static_cast<long long>(n), s.med, s.p90, s.p99, s.max, rss, hwm, nthreads, cpu.c_str(),
              isolated ? "yes" : "NO", late ? (" late=" + std::to_string(late)).c_str() : "");
  if (const char* d = std::getenv("HOOK_BENCH_DUMP")) {
    std::ofstream f(std::string(d) + "/" + tag + "." + std::to_string(getpid()) + ".steps");
    f.precision(6);
    f << t_start << "\n";
    for (double x : step) f << x << "\n";
  }
  std::fflush(stdout);
  return isolated ? 0 : 1;
}
