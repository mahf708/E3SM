/**
 * @file ocn_f2c.cpp
 * @brief The ocean-specific half of the Fortran/C seam.
 *
 * `common/src/emulator_c_api.cpp` carries everything that is the same for
 * every emulator -- create, grid, coupling buffers, init/run/finalize.  What
 * is left is the handful of calls the *ocean's* MCT shim has to make and no
 * other component does: hand over one coupler step of merged fluxes, set the
 * model time the idempotence guard reads, and read back the surface state and
 * the ocean mask.  Those live here rather than in the generic API because
 * putting an ocean's ten flux channels into a generic header would oblige
 * every future component to have them.
 *
 * Three rules hold for everything in this file.
 *
 *  - **The handle is an `EmulatorOcn*`.**  `emulator_create_ocn` (ocn_factory.cpp)
 *    returns the derived pointer, so casting the `void*` straight back to
 *    `EmulatorOcn*` is the inverse of what produced it.  Do not route it
 *    through `Emulator*` first.
 *  - **Nothing throws across the boundary.**  A C++ exception unwinding into
 *    Fortran is undefined behaviour and in practice a bare `std::terminate`
 *    with no message.  Every entry point catches, reports to stderr with the
 *    C++ message intact, and returns a status; the Fortran side turns a
 *    non-zero status into `shr_sys_abort`, which is the only way the failure
 *    reaches the case's log with a traceback.
 *  - **Lengths are passed and checked.**  `EmulatorOcn::accumulate_coupler_forcing`
 *    trusts its ten pointers to be `npts` long, and a Fortran array that is
 *    not is a silent out-of-bounds read.  Every call here carries `n` and
 *    refuses a mismatch, naming both sizes -- which is what tells you the
 *    SCRIP mesh and the initial condition disagree about the grid, rather
 *    than letting it surface as a garbage sea surface temperature.
 */

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <vector>

#include "ocean_export.hpp"
#include "ocn.hpp"

namespace {

/// The handle, or nullptr.  A null handle is a programming error in the shim
/// (a call before emulator_create_ocn), so it is reported like any other.
emulator::EmulatorOcn *as_ocn(void *handle) {
  return static_cast<emulator::EmulatorOcn *>(handle);
}

int fail(const char *what, const char *msg) {
  std::fprintf(stderr, "(emulatorocn) ERROR in %s: %s\n", what, msg);
  std::fflush(stderr);
  return 1;
}

/// Refuse a length the C++ side cannot honour, naming both numbers.
int check_npts(const char *what, const emulator::EmulatorOcn *ocn, int n) {
  const long long want =
      static_cast<long long>(ocn->get_nx()) * ocn->get_ny();
  if (static_cast<long long>(n) != want) {
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "the caller offered %d points but this ocean is %d x %d = "
                  "%lld; the SCRIP mesh and the component disagree about the "
                  "grid",
                  n, ocn->get_nx(), ocn->get_ny(), want);
    return fail(what, msg);
  }
  return 0;
}

} // namespace

extern "C" {

/**
 * @brief Set the model time the advance guard compares against.
 *
 * Must be called before every `emulator_run`.  The guard in
 * `EmulatorOcn::run_impl` is what stops the emulator advancing twice when the
 * driver calls run() twice at one model time -- and an emulator that advances
 * twice is permanently a step ahead of the coupler for the rest of the run.
 * With the time left at its initial value the guard compares every step
 * against the same date and suppresses every advance after the first, so this
 * is not optional.
 */
void emulatorocn_set_model_time(void *handle, int ymd, int tod) {
  if (!handle) {
    fail("emulatorocn_set_model_time", "null handle");
    return;
  }
  as_ocn(handle)->set_model_time(ymd, tod);
}

/**
 * @brief Accumulate one coupler step of merged fluxes.
 *
 * Every array is `n` doubles in the *coupler's* own convention: fluxes
 * positive into the surface, stress on the ocean, precipitation in kg/m2/s.
 * The six sign flips and the precipitation clip are applied on the way out of
 * `CouplerForcingSource::interval_mean`, so the shim must not pre-apply them
 * -- doing it in both places is a double negation that leaves the forcing
 * finite, plausible and exactly backwards.
 *
 * @return 0 on success, non-zero on failure (the Fortran aborts)
 */
int emulatorocn_accumulate_coupler_forcing(
    void *handle, int n, const double *taux, const double *tauy,
    const double *prec, const double *snow, const double *flus,
    const double *fsus, const double *flds, const double *fsds,
    const double *lhflx, const double *shflx) {
  const char *what = "emulatorocn_accumulate_coupler_forcing";
  if (!handle) {
    return fail(what, "null handle");
  }
  auto *ocn = as_ocn(handle);
  if (check_npts(what, ocn, n) != 0) {
    return 1;
  }
  try {
    ocn->accumulate_coupler_forcing(taux, tauy, prec, snow, flus, fsus, flds,
                                    fsds, lhflx, shflx);
  } catch (const std::exception &e) {
    return fail(what, e.what());
  } catch (...) {
    return fail(what, "unknown exception");
  }
  return 0;
}

/**
 * @brief Copy the surface state the coupler is to be handed.
 *
 * Each output array is `n` doubles indexed `j*nx + i` -- longitude fastest,
 * which is the emulator tensor's memory order and the Fortran component's
 * loop order, so the shim's own `n = n + 1` over `j` then `i` lines up with
 * it element for element.
 *
 * @return 0 on success, non-zero on failure
 */
int emulatorocn_get_surface(void *handle, int n, double *sst, double *sss,
                            double *u, double *v, double *ssh, double *dhdx,
                            double *dhdy, double *ifrac) {
  const char *what = "emulatorocn_get_surface";
  if (!handle) {
    return fail(what, "null handle");
  }
  auto *ocn = as_ocn(handle);
  if (check_npts(what, ocn, n) != 0) {
    return 1;
  }
  try {
    const emulator::ocn::OceanSurfaceFields &s = ocn->surface();
    if (static_cast<int>(s.size()) != n) {
      char msg[192];
      std::snprintf(msg, sizeof(msg),
                    "the surface holds %d points, not %d; initialize() has "
                    "not run",
                    static_cast<int>(s.size()), n);
      return fail(what, msg);
    }
    const std::size_t np = static_cast<std::size_t>(n);
    std::copy(s.sst.begin(), s.sst.begin() + np, sst);
    std::copy(s.sss.begin(), s.sss.begin() + np, sss);
    std::copy(s.u.begin(), s.u.begin() + np, u);
    std::copy(s.v.begin(), s.v.begin() + np, v);
    std::copy(s.ssh.begin(), s.ssh.begin() + np, ssh);
    std::copy(s.dhdx.begin(), s.dhdx.begin() + np, dhdx);
    std::copy(s.dhdy.begin(), s.dhdy.begin() + np, dhdy);
    std::copy(s.ifrac.begin(), s.ifrac.begin() + np, ifrac);
  } catch (const std::exception &e) {
    return fail(what, e.what());
  } catch (...) {
    return fail(what, "unknown exception");
  }
  return 0;
}

/**
 * @brief Copy the emulator's ocean mask.
 *
 * The MCT domain's `mask` and `frac` come from here rather than from the SCRIP
 * file's own `grid_imask`, because the coupler's ocean fraction has to be the
 * footprint the *checkpoint* was trained on.  The two are not the same object:
 * `grid_imask` describes the mesh, this describes where the network's state
 * means anything.  Only available after `emulator_init`, which is where the
 * initial condition is read.
 *
 * @return 0 on success, non-zero if absent or the wrong length
 */
int emulatorocn_get_ocean_mask(void *handle, int n, double *mask) {
  const char *what = "emulatorocn_get_ocean_mask";
  if (!handle) {
    return fail(what, "null handle");
  }
  auto *ocn = as_ocn(handle);
  if (check_npts(what, ocn, n) != 0) {
    return 1;
  }
  try {
    const std::vector<double> &m =
        ocn->masks().get(emulator::ocn::OCEAN_MASK_NAME());
    if (static_cast<int>(m.size()) != n) {
      return fail(what, "the ocean mask is not npts long");
    }
    std::copy(m.begin(), m.end(), mask);
  } catch (const std::exception &e) {
    return fail(what, e.what());
  } catch (...) {
    return fail(what, "unknown exception");
  }
  return 0;
}

/// @brief Emulator advances performed so far, for a log line.
int emulatorocn_inference_count(void *handle) {
  if (!handle) {
    return -1;
  }
  return as_ocn(handle)->inference_count();
}

} // extern "C"
