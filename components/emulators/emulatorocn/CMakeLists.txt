cmake_minimum_required(VERSION 3.16)

# The ocean emulator component.  Everything here is C++; the Fortran MCT
# shim is added in the integrated build only, the same way emulatoratm does
# it, because the standalone project declares CXX alone.
set(EMULATOROCN_CXX_SOURCES
  src/ocn.cpp
  src/ocean_forcing.cpp
  src/ocean_export.cpp
  src/ocean_state_source.cpp
  src/samudra_channels.cpp
  src/ocn_factory.cpp
  src/ocn_f2c.cpp
)

set(EMULATOROCN_CXX_HEADERS
  src/ocn.hpp
  src/ocean_forcing.hpp
  src/ocean_export.hpp
  src/ocean_state_source.hpp
)

# The netCDF initial-condition reader is the one optional source here: with
# EMULATOR_ENABLE_NETCDF=OFF (the default) it is not compiled, the component
# still builds, and its tests still run off a MemoryStateSource.  Same shape as
# the optional inference backends in common/src/CMakeLists.txt.
if(EMULATOR_ENABLE_NETCDF)
  list(APPEND EMULATOROCN_CXX_SOURCES src/netcdf_state_source.cpp)
  list(APPEND EMULATOROCN_CXX_HEADERS src/netcdf_state_source.hpp)
endif()

# The Fortran MCT cap.  Non-standalone only: the standalone project declares
# CXX alone, and none of this is reachable without a coupler.  Order matters
# for the module dependencies, but CMake's Fortran scanner works it out --
# ocn_comp_mct uses both of the others.
#
# ocn_f2c.cpp is in the CXX list above rather than here on purpose: it is
# plain C++ with no Fortran in it, so the standalone build compiles it too
# and a signature mistake in it is caught by the ten-second loop instead of
# by a full E3SM link.
set(EMULATOROCN_F90_SOURCES
  src/ocn_cpl_indices.F90
  src/ocn_f2c.F90
  src/ocn_comp_mct.F90
)

if(STANDALONE_MODE)
  add_library(emulatorocn ${EMULATOROCN_CXX_SOURCES})
else()
  add_library(emulatorocn ${EMULATOROCN_CXX_SOURCES} ${EMULATOROCN_F90_SOURCES})

  find_package(CsmShare REQUIRED)
  target_link_libraries(emulatorocn PUBLIC csm_share)

  # ocn_comp_mct.F90 reads the SCRIP mesh with serial netCDF-Fortran (one
  # small file, once, on a component that is serial anyway -- see the header
  # of that file).  csm_share brings in spio but not netcdf.mod or
  # libnetcdff, so ask for them explicitly; FindNETCDF is beside
  # FindCsmShare in components/cmake/modules and puts the Fortran include
  # directory on the target.
  #
  # Note this is independent of EMULATOR_ENABLE_NETCDF, which is about the
  # C++ initial-condition reader and defaults OFF.  The cap needs netCDF in
  # a coupled build whatever that option says.
  find_package(NETCDF REQUIRED)
  target_link_libraries(emulatorocn PUBLIC netcdf)

  set_target_properties(emulatorocn PROPERTIES
    Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/modules)
  target_include_directories(emulatorocn PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/modules)
endif()

target_include_directories(emulatorocn PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/../common/src
)

target_link_libraries(emulatorocn PUBLIC emulator_common)

if(EMULATOR_ENABLE_NETCDF)
  # PUBLIC: a caller that constructs a NetcdfStateSource includes its header,
  # and the definition is what tells that caller the class was built at all.
  target_compile_definitions(emulatorocn PUBLIC EMULATOR_ENABLE_NETCDF)
  target_link_libraries(emulatorocn PUBLIC emulator_netcdf)
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
target_link_libraries(emulatorocn PUBLIC MPI::MPI_CXX)
if(NOT STANDALONE_MODE)
  find_package(MPI REQUIRED COMPONENTS Fortran)
  target_link_libraries(emulatorocn PUBLIC MPI::MPI_Fortran)
endif()

target_compile_features(emulatorocn PUBLIC cxx_std_17)

if(BUILD_EMULATOR_TESTS)
  add_subdirectory(tests)
endif()
