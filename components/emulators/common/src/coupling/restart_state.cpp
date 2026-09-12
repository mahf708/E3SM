/**
 * @file restart_state.cpp
 * @brief Implementation of the restart seam.
 */

#include "restart_state.hpp"

#include <algorithm>
#include <stdexcept>

#include "emulator_clock.hpp"
#include "flux_accumulator.hpp"
#include "state_interpolator.hpp"

namespace emulator {

// --------------------------------------------------- MemoryRestartStore ----

void MemoryRestartStore::write_array(const std::string &name,
                                     const double *data, std::size_t n) {
  m_arrays[name].assign(data, data + n);
}

void MemoryRestartStore::write_int(const std::string &name, int value) {
  m_ints[name] = value;
}

bool MemoryRestartStore::read_array(const std::string &name, double *data,
                                    std::size_t n) {
  const auto it = m_arrays.find(name);
  if (it == m_arrays.end()) {
    return false;
  }
  if (it->second.size() != n) {
    throw std::runtime_error("restart: '" + name + "' holds " +
                             std::to_string(it->second.size()) +
                             " values, expected " + std::to_string(n));
  }
  std::copy(it->second.begin(), it->second.end(), data);
  return true;
}

bool MemoryRestartStore::read_int(const std::string &name, int &value) {
  const auto it = m_ints.find(name);
  if (it == m_ints.end()) {
    return false;
  }
  value = it->second;
  return true;
}

bool MemoryRestartStore::has(const std::string &name) const {
  return m_arrays.count(name) > 0 || m_ints.count(name) > 0;
}

std::vector<std::string> MemoryRestartStore::names() const {
  std::vector<std::string> out;
  for (const auto &[k, _] : m_arrays) {
    out.push_back(k);
  }
  for (const auto &[k, _] : m_ints) {
    out.push_back(k);
  }
  return out;
}

void MemoryRestartStore::erase(const std::string &name) {
  m_arrays.erase(name);
  m_ints.erase(name);
}

// ----------------------------------------------------------------- clock ----

void save_clock(RestartStore &store, const std::string &prefix,
                const EmulatorClock &clock) {
  store.write_int(prefix + "elapsed", clock.elapsed());
  store.write_int(prefix + "last_advance_ymd", clock.last_advance_ymd());
  store.write_int(prefix + "last_advance_tod", clock.last_advance_tod());
}

void load_clock(RestartStore &store, const std::string &prefix,
                EmulatorClock &clock, RestartNotes &notes) {
  int elapsed = 0;
  if (store.read_int(prefix + "elapsed", elapsed)) {
    clock.set_elapsed(elapsed);
  } else {
    notes.push_back(prefix + "elapsed");
  }
  int ymd = -1;
  int tod = -1;
  const bool have_ymd = store.read_int(prefix + "last_advance_ymd", ymd);
  const bool have_tod = store.read_int(prefix + "last_advance_tod", tod);
  if (have_ymd && have_tod) {
    clock.set_last_advance(ymd, tod);
  } else {
    // Losing the guard is not fatal -- it costs at most one extra emulator
    // step, on the first call after the restart -- but it is worth a note.
    notes.push_back(prefix + "last_advance");
  }
}

// ---------------------------------------------------------- interpolator ----

void save_interpolator(RestartStore &store, const std::string &prefix,
                       const StateInterpolator &state) {
  store.write_int(prefix + "n_channels", state.n_channels());
  // Both brackets.  Keeping only the newest restarts the interpolation from
  // one state, and the coupler sees a different surface for the rest of the
  // interval.
  store.write_array(prefix + "lower", state.lower(), state.size());
  store.write_array(prefix + "upper", state.upper(), state.size());
}

void load_interpolator(RestartStore &store, const std::string &prefix,
                       StateInterpolator &state, RestartNotes &notes) {
  int n_channels = 0;
  if (store.read_int(prefix + "n_channels", n_channels) &&
      n_channels != state.n_channels()) {
    throw std::runtime_error(
        "restart: '" + prefix + "' was written by a " +
        std::to_string(n_channels) + "-channel emulator, this one has " +
        std::to_string(state.n_channels()) +
        ".  The checkpoint has changed; this restart cannot be continued.");
  }
  if (!store.read_array(prefix + "lower", state.lower(), state.size())) {
    notes.push_back(prefix + "lower");
  }
  if (!store.read_array(prefix + "upper", state.upper(), state.size())) {
    notes.push_back(prefix + "upper");
  }
}

// ----------------------------------------------------------- accumulator ----

void save_accumulator(RestartStore &store, const std::string &prefix,
                      const FluxAccumulator &acc) {
  store.write_int(prefix + "samples", acc.samples());
  for (int c = 0; c < acc.n_channels(); ++c) {
    store.write_array(prefix + acc.names()[c], acc.sum(c), acc.npts());
  }
}

void load_accumulator(RestartStore &store, const std::string &prefix,
                      FluxAccumulator &acc, RestartTolerance tolerance,
                      RestartNotes &notes) {
  int samples = 0;
  const bool have_samples = store.read_int(prefix + "samples", samples);

  for (int c = 0; c < acc.n_channels(); ++c) {
    const std::string name = prefix + acc.names()[c];
    if (store.read_array(name, acc.sum(c), acc.npts())) {
      continue;
    }
    if (tolerance == RestartTolerance::REQUIRED) {
      throw std::runtime_error("restart: '" + name + "' is missing from " +
                               store.description());
    }
    // Zero-fill.  Self-consistent, because a restart that lacks the sums
    // lacks the sample count too, so the accumulator reads as empty rather
    // than as a partially filled interval.
    std::fill(acc.sum(c), acc.sum(c) + acc.npts(), 0.0);
    notes.push_back(name);
  }

  if (have_samples) {
    acc.set_samples(samples);
  } else {
    acc.set_samples(0);
    if (tolerance == RestartTolerance::REQUIRED) {
      throw std::runtime_error("restart: '" + prefix +
                               "samples' is missing from " +
                               store.description());
    }
    notes.push_back(prefix + "samples");
  }
}

} // namespace emulator
