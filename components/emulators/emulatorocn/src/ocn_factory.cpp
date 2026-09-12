/**
 * @file ocn_factory.cpp
 * @brief Component-local emulator_create for the ocean.
 *
 * In the integrated E3SM build the MCT layer calls emulator_create through
 * the interop interface in emulator_f2c_api.F90.  Providing the symbol here,
 * inside libemulatorocn, avoids a circular static-library dependency on
 * emulator_driver -- the same arrangement emulatoratm uses.
 */

#include <cstring>
#include <string>

#include "emulator_c_api.hpp"
#include "ocn.hpp"

extern "C" {

/**
 * @brief Create an OCN emulator instance.
 * @param kind Must be "ocn"; anything else returns nullptr.
 */
void *emulator_create_ocn(const char *kind, const EmulatorCreateConfig *cfg) {
  if (!kind || std::strcmp(kind, "ocn") != 0) {
    return nullptr;
  }

  auto *ocean = new emulator::EmulatorOcn();
  ocean->create_instance(cfg->f_comm, cfg->comp_id,
                         cfg->input_file ? cfg->input_file : "",
                         cfg->log_file ? cfg->log_file : "", cfg->run_type,
                         cfg->start_ymd, cfg->start_tod);
  return static_cast<void *>(ocean);
}

} // extern "C"
