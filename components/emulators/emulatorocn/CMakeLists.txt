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

# set(EMULATOROCN_F90_SOURCES
#   src/ocn_comp_mct.F90
# )

if(STANDALONE_MODE)
  add_library(emulatorocn ${EMULATOROCN_CXX_SOURCES})
else()
  add_library(emulatorocn ${EMULATOROCN_CXX_SOURCES} ${EMULATOROCN_F90_SOURCES})

  find_package(CsmShare REQUIRED)
  target_link_libraries(emulatorocn PUBLIC csm_share)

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
