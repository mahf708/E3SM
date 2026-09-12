/**
 * @file atm.cpp
 * @brief Atmosphere emulator component implementation.
 *
 * Stub implementation — fill in details for AI/ML inference,
 * coupling, and I/O.
 */

#include "atm.hpp"
#include "emulator_c_api.hpp"
#include "scrip_reader.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <mpi.h>

namespace emulator {

EmulatorAtm::EmulatorAtm()
    : Emulator(EmulatorType::ATM, MPI_COMM_SELF, -1, "emulatoratm") {}

void EmulatorAtm::create_instance(int comm, int comp_id,
                                  const std::string &input_file,
                                  const std::string &log_file,
                                  int run_type, int start_ymd,
                                  int start_tod) {
  m_comm = comm;
  m_component_id = comp_id;  // set base class ID
  m_input_file = input_file;
  m_log_file = log_file;
  m_run_type = run_type;
  (void)start_ymd;
  (void)start_tod;

  std::map<std::string, std::string> config;
  if (!input_file.empty()) {
    std::ifstream ifs(input_file);
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.empty() || line[0] == '#')
        continue;
      size_t pos = line.find(':');
      if (pos != std::string::npos) {
        std::string key = line.substr(0, pos);
        std::string val = line.substr(pos + 1);
        // trim whitespace
        key.erase(0, key.find_first_not_of(" \t"));
        key.erase(key.find_last_not_of(" \t") + 1);
        val.erase(0, val.find_first_not_of(" \t"));
        val.erase(val.find_last_not_of(" \t") + 1);
        config[key] = val;
      }
    }
  }

  const auto grid_file = config.find("grid_file");
  if (grid_file == config.end()) {
    if (config.count("nx") || config.count("ny")) {
      throw std::invalid_argument(
          "emulatoratm: " + input_file +
          " sets nx/ny but no grid_file. Grid dimensions without "
          "coordinates put every column at latitude 0, which the coupler's "
          "domain check rejects; name the SCRIP file with `grid_file:`.");
    }
    return; // a caller will provide the grid with set_grid_data()
  }

  const auto g = grid::read_scrip(grid_file->second);
  int rank = 0;
  int size = 1;
  MPI_Comm c_comm = MPI_Comm_f2c(m_comm);
  MPI_Comm_rank(c_comm, &rank);
  MPI_Comm_size(c_comm, &size);
  const auto decomp = grid::Decomposition::contiguous_blocks(g.size(), size,
                                                             rank);
  set_domain(grid::Domain::full(g, decomp), g.nx, g.ny, g.size());
}

// =========================================================================
// Lifecycle implementations
// =========================================================================

void EmulatorAtm::init_impl() {
  // TODO: Load YAML configuration from m_input_file
  // TODO: Create inference backend
  // TODO: Read initial conditions
  // TODO: Set up diagnostic output manager

  // TODO: Allocate field storage
  // TODO: Export initial values to coupler
}

void EmulatorAtm::run_impl(int dt) {
  (void)dt;

  // Imports were pulled from the coupler before this call, and exports are
  // pushed after it returns (Emulator::run).

  // 1. Prepare AI model inputs
  prepare_inputs();

  // 2. TODO: Run AI inference
  // run_inference(m_fields.net_inputs, m_fields.net_outputs);

  // 3. Process AI outputs
  process_outputs();

  // 4. TODO: Diagnostic output
}

void EmulatorAtm::final_impl() {
  // TODO: Write final restart files
  // TODO: Finalize output manager
  // TODO: Finalize inference backend

  // TODO: Deallocate field storage
  std::cout << "emulatoratm c++ side ... bye!" << std::endl;
}

// =========================================================================
// Inference helpers
// =========================================================================

void EmulatorAtm::prepare_inputs() {
  // TODO: Pack field data into m_fields.net_inputs tensor
  // for inference. Handle spatial_mode vs pointwise layout.
}

void EmulatorAtm::process_outputs() {
  // TODO: Unpack m_fields.net_outputs tensor into field
  // vectors. Handle spatial_mode vs pointwise layout.
}

} // namespace emulator
