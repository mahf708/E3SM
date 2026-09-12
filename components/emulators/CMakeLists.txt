cmake_minimum_required(VERSION 3.18)
project(emulators LANGUAGES C CXX Fortran)

include(FetchContent)
set(
    FETCHCONTENT_BASE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/downloads"
    CACHE PATH "FetchContent dependency cache"
    FORCE
)
option(BUILD_EMULATOR_TESTS "Build emulator unit tests" OFF)

# ------------------------------------------------------------------------------
# EKAT
# ------------------------------------------------------------------------------

# Build only EKAT Core + YAML parser.
#
# Core is always enabled. All other optional EKAT packages default to OFF,
# so we only need to explicitly enable the YAML parser.
set(EKAT_ENABLE_ALL_PACKAGES OFF CACHE BOOL "" FORCE)
set(EKAT_ENABLE_YAML_PARSER ON CACHE BOOL "" FORCE)

set(EKAT_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(EKAT_ENABLE_FORTRAN OFF CACHE BOOL "" FORCE)
set(EKAT_ENABLE_MPI OFF CACHE BOOL "" FORCE) # unexpected ekat is not parser mpi.h correctly?

FetchContent_Declare(
    ekat
    GIT_REPOSITORY https://github.com/E3SM-Project/EKAT.git
    GIT_TAG master
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(ekat)


# ------------------------------------------------------------------------------
# Inference layer options
# ------------------------------------------------------------------------------

# MPI is what turns InferenceContext from a serial stub into a real
# description of the component's ranks.  Without it everything still builds
# and the unit tests still run; the context just reports rank 0 of 1.
set(EMULATOR_ENABLE_MPI AUTO CACHE STRING
  "Use MPI in the inference context: AUTO, ON or OFF")

if(EMULATOR_ENABLE_MPI STREQUAL "AUTO")
  find_package(MPI QUIET COMPONENTS CXX)
  set(EMULATOR_HAVE_MPI ${MPI_CXX_FOUND})
elseif(EMULATOR_ENABLE_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  set(EMULATOR_HAVE_MPI TRUE)
else()
  set(EMULATOR_HAVE_MPI FALSE)
endif()

# The embedded-Python backend is opt-in: emulator_common builds, and its
# tests pass, with no ML dependency installed at all.
option(EMULATOR_ENABLE_PYTHON
  "Build the embedded-Python inference backend (needs the Python dev headers, \
plus numpy at run time)" OFF)

if(EMULATOR_ENABLE_PYTHON)
  # Development is the embedding half: headers and libpython.
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
endif()

# The LibTorch backend is the other opt-in: it runs a TorchScript module
# directly, which is what the traced ACE / Samudra checkpoints are.  Point
# CMAKE_PREFIX_PATH (or Torch_DIR) at a libtorch install to enable it.
option(EMULATOR_ENABLE_LIBTORCH
  "Build the LibTorch inference backend (needs a libtorch install)" OFF)

if(EMULATOR_ENABLE_LIBTORCH)
  find_package(Torch REQUIRED)
endif()

# ------------------------------------------------------------------------------
# netCDF
# ------------------------------------------------------------------------------

# The netCDF initial-condition reader is opt-in for the same reason the two ML
# backends are: everything in emulatorocn, and every one of its unit tests,
# runs off a MemoryStateSource with no I/O library present, and that has to
# stay true so the unit-test loop needs nothing but a compiler.  With this OFF
# netcdf_state_source.cpp is simply not compiled.
#
# Serial netCDF-C is all that is wanted here -- one small global field at a
# time, on one rank, during initialization.  (Parallel, decomposed I/O is
# SCORPIO's job and belongs to the restart writer, not to this.)
# Off by default standalone, so the unit-test loop needs no netCDF at all.
# On by default in the integrated build, where E3SM has netCDF as a hard
# dependency and the reader is the only way a component gets its initial
# condition -- without it a real case configures and builds happily and then
# aborts in init saying the build has no reader, which is a poor way to find
# out.
if (STANDALONE_MODE)
  set(_emulator_netcdf_default OFF)
else()
  set(_emulator_netcdf_default ON)
endif()

option(EMULATOR_ENABLE_NETCDF
  "Build the netCDF initial-condition reader (needs a serial netCDF-C install)"
  ${_emulator_netcdf_default})

if(EMULATOR_ENABLE_NETCDF)
  # Three ways to be told where netCDF is, in decreasing order of how much the
  # install tells us about itself:
  #
  #   1. a CMake package config (netCDF-C >= 4.7 installs netCDFConfig.cmake)
  #   2. nc-config on PATH or under NETCDF_ROOT / $NETCDF_DIR
  #   3. a plain header + library search
  #
  # A Cray machine lands on (2) or (3): /opt/cray/pe/netcdf/<ver>/<compiler>
  # ships no CMake config, and its nc-config is a wrapper that refuses to run
  # unless NETCDF_DIR is set -- so we set it for the probe.  Point the build at
  # one with either
  #
  #   -DNETCDF_ROOT=/opt/cray/pe/netcdf/4.9.2.3/gnu/12.3
  #   -DCMAKE_PREFIX_PATH=...   (for an install that has a CMake config)
  set(NETCDF_ROOT "" CACHE PATH
    "Root of a serial netCDF-C install, if it is not findable automatically")

  set(EMULATOR_NETCDF_INCLUDE_DIRS "")
  set(EMULATOR_NETCDF_LIBRARIES "")
  set(EMULATOR_NETCDF_HOW "")

  # In the integrated build E3SM has already found netCDF and exported
  # NETCDF_PATH from the machine config.  Prefer that over probing: it is the
  # netCDF the rest of the executable is linked against, and a second one
  # found independently could be a different library version.
  if (NOT STANDALONE_MODE AND NOT NETCDF_ROOT)
    if (DEFINED ENV{NETCDF_PATH})
      set(NETCDF_ROOT "$ENV{NETCDF_PATH}" CACHE PATH "" FORCE)
    elseif (DEFINED ENV{NETCDF_DIR})
      set(NETCDF_ROOT "$ENV{NETCDF_DIR}" CACHE PATH "" FORCE)
    endif()
    if (NETCDF_ROOT)
      message(STATUS "Emulator netCDF: using E3SM's ${NETCDF_ROOT}")
    endif()
  endif()

  # So find_package(netCDF) takes NETCDF_ROOT as a search prefix rather than
  # warning that it is ignoring it.
  if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)
  endif()

  find_package(netCDF QUIET CONFIG)
  if(netCDF_FOUND)
    if(TARGET netCDF::netcdf)
      set(EMULATOR_NETCDF_LIBRARIES netCDF::netcdf)
    else()
      set(EMULATOR_NETCDF_INCLUDE_DIRS "${netCDF_INCLUDE_DIR}")
      set(EMULATOR_NETCDF_LIBRARIES "${netCDF_LIBRARIES}")
    endif()
    set(EMULATOR_NETCDF_HOW "netCDFConfig.cmake (${netCDF_VERSION})")
  endif()

  if(NOT EMULATOR_NETCDF_LIBRARIES)
    find_program(EMULATOR_NC_CONFIG nc-config
      HINTS "${NETCDF_ROOT}/bin" "$ENV{NETCDF_DIR}/bin" "$ENV{NETCDF_ROOT}/bin")
    if(EMULATOR_NC_CONFIG)
      get_filename_component(_nc_bin "${EMULATOR_NC_CONFIG}" DIRECTORY)
      get_filename_component(_nc_prefix "${_nc_bin}" DIRECTORY)
      # NETCDF_DIR is what the Cray wrapper insists on; harmless elsewhere.
      execute_process(
        COMMAND ${CMAKE_COMMAND} -E env "NETCDF_DIR=${_nc_prefix}"
                ${EMULATOR_NC_CONFIG} --includedir
        OUTPUT_VARIABLE _nc_incdir OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _nc_inc_failed ERROR_QUIET)
      execute_process(
        COMMAND ${CMAKE_COMMAND} -E env "NETCDF_DIR=${_nc_prefix}"
                ${EMULATOR_NC_CONFIG} --libdir
        OUTPUT_VARIABLE _nc_libdir OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _nc_lib_failed ERROR_QUIET)
      if(NOT _nc_inc_failed AND NOT _nc_lib_failed
         AND EXISTS "${_nc_incdir}/netcdf.h")
        find_library(EMULATOR_NETCDF_LIBRARY netcdf
          HINTS "${_nc_libdir}" NO_DEFAULT_PATH)
        if(EMULATOR_NETCDF_LIBRARY)
          set(EMULATOR_NETCDF_INCLUDE_DIRS "${_nc_incdir}")
          set(EMULATOR_NETCDF_LIBRARIES "${EMULATOR_NETCDF_LIBRARY}")
          set(EMULATOR_NETCDF_HOW "${EMULATOR_NC_CONFIG}")
        endif()
      endif()
    endif()
  endif()

  if(NOT EMULATOR_NETCDF_LIBRARIES)
    find_path(EMULATOR_NETCDF_INCLUDE_DIR netcdf.h
      HINTS "${NETCDF_ROOT}/include" "$ENV{NETCDF_DIR}/include"
            "$ENV{NETCDF_ROOT}/include")
    find_library(EMULATOR_NETCDF_LIBRARY netcdf
      HINTS "${NETCDF_ROOT}/lib" "${NETCDF_ROOT}/lib64"
            "$ENV{NETCDF_DIR}/lib" "$ENV{NETCDF_ROOT}/lib")
    if(EMULATOR_NETCDF_INCLUDE_DIR AND EMULATOR_NETCDF_LIBRARY)
      set(EMULATOR_NETCDF_INCLUDE_DIRS "${EMULATOR_NETCDF_INCLUDE_DIR}")
      set(EMULATOR_NETCDF_LIBRARIES "${EMULATOR_NETCDF_LIBRARY}")
      set(EMULATOR_NETCDF_HOW "${EMULATOR_NETCDF_LIBRARY}")
    endif()
  endif()

  if(NOT EMULATOR_NETCDF_LIBRARIES)
    message(FATAL_ERROR
      "EMULATOR_ENABLE_NETCDF=ON but no serial netCDF-C was found.  Pass "
      "-DNETCDF_ROOT=/path/to/netcdf (a prefix with include/netcdf.h and "
      "lib/libnetcdf), or -DCMAKE_PREFIX_PATH=... for an install that ships "
      "netCDFConfig.cmake.  On Perlmutter: "
      "-DNETCDF_ROOT=/opt/cray/pe/netcdf/4.9.2.3/gnu/12.3")
  endif()

  # One interface target so the components do not each repeat the search.
  add_library(emulator_netcdf INTERFACE)
  if(EMULATOR_NETCDF_INCLUDE_DIRS)
    target_include_directories(emulator_netcdf SYSTEM INTERFACE
      ${EMULATOR_NETCDF_INCLUDE_DIRS})
  endif()
  target_link_libraries(emulator_netcdf INTERFACE ${EMULATOR_NETCDF_LIBRARIES})

  message(STATUS "Emulator netCDF: ${EMULATOR_NETCDF_HOW}")
endif()

# The python emulators that ship with E3SM.  Baked into the backend as a
# sys.path entry so a run does not have to set PYTHONPATH.
set(EMULATOR_PYTHON_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/common/python")

message(STATUS "Emulator inference: MPI=${EMULATOR_HAVE_MPI} "
  "python=${EMULATOR_ENABLE_PYTHON} libtorch=${EMULATOR_ENABLE_LIBTORCH}")

# The python package's own unit tests need an interpreter with numpy and
# nothing else, whether or not the embedded backend was built.
if(BUILD_EMULATOR_TESTS)
  if(NOT Python3_EXECUTABLE)
    find_package(Python3 QUIET COMPONENTS Interpreter)
  endif()
  if(Python3_EXECUTABLE)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
      RESULT_VARIABLE EMULATOR_NUMPY_MISSING OUTPUT_QUIET ERROR_QUIET)
    if(EMULATOR_NUMPY_MISSING)
      message(STATUS "Emulator inference: no numpy in ${Python3_EXECUTABLE}, "
        "skipping the python package tests")
    endif()
  endif()
endif()

if(BUILD_EMULATOR_TESTS)
  # Catch2, as the v2 single header the tests include.  EKAT vendors it, so
  # prefer whatever EKAT we are building against -- the FetchContent copy
  # above, or E3SM's own submodule -- and only fall back to downloading the
  # one header we use.  Set CATCH2_INCLUDE_DIR to short-circuit all of this
  # on a machine with no network access from the build node.
  if(NOT CATCH2_INCLUDE_DIR)
    foreach(_c2_candidate
        "${ekat_SOURCE_DIR}/extern/Catch2/single_include"
        "${EXTERNALS_ROOT}/ekat/extern/Catch2/single_include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../externals/ekat/extern/Catch2/single_include")
      if(EXISTS "${_c2_candidate}/catch2/catch.hpp")
        set(CATCH2_INCLUDE_DIR "${_c2_candidate}")
        break()
      endif()
    endforeach()
  endif()

  if(NOT CATCH2_INCLUDE_DIR)
    set(CATCH2_INCLUDE_DIR "${CMAKE_BINARY_DIR}/catch2")
    if(NOT EXISTS "${CATCH2_INCLUDE_DIR}/catch2/catch.hpp")
      message(STATUS "Emulator tests: downloading Catch2 v2.13.10")
      file(DOWNLOAD
        "https://raw.githubusercontent.com/catchorg/Catch2/v2.13.10/single_include/catch2/catch.hpp"
        "${CATCH2_INCLUDE_DIR}/catch2/catch.hpp"
        EXPECTED_HASH
          SHA256=3725c0f0a75f376a5005dde31ead0feb8f7da7507644c201b814443de8355170
        TLS_VERIFY ON
        STATUS EMULATOR_CATCH2_DOWNLOAD)
      list(GET EMULATOR_CATCH2_DOWNLOAD 0 EMULATOR_CATCH2_FAILED)
      if(EMULATOR_CATCH2_FAILED)
        list(GET EMULATOR_CATCH2_DOWNLOAD 1 EMULATOR_CATCH2_ERROR)
        message(FATAL_ERROR "Could not download Catch2: "
          "${EMULATOR_CATCH2_ERROR}.  Point CATCH2_INCLUDE_DIR at a "
          "directory containing catch2/catch.hpp instead.")
      endif()
    endif()
  endif()

  if(NOT EXISTS "${CATCH2_INCLUDE_DIR}/catch2/catch.hpp")
    message(FATAL_ERROR
      "No catch2/catch.hpp under CATCH2_INCLUDE_DIR (${CATCH2_INCLUDE_DIR}).")
  endif()

  # Enable testing at the top level
  enable_testing()
endif()

# MOAB is how a component publishes its mesh to the coupler.  It is also a
# long build in standalone mode, and nothing in the inference layer, the
# channel tables or the coupling accumulators touches it -- so it can be
# switched off to get a unit-test loop that takes seconds.
option(EMULATOR_ENABLE_MOAB "Build against MOAB" ON)

if (STANDALONE_MODE)
  # Standalone fetches and builds its own MOAB, so the option decides.
  set(EMULATOR_HAVE_MOAB ${EMULATOR_ENABLE_MOAB})
else()
  # In the integrated build MOAB comes from E3SM, and only when E3SM
  # actually has it: USE_MOAB is false for an MCT-driver case, and
  # unconditionally including moab/iMOAB.h there fails with "No such file
  # or directory" long before anything needs a mesh.
  if (EMULATOR_ENABLE_MOAB AND USE_MOAB)
    set(EMULATOR_HAVE_MOAB TRUE)
  else()
    set(EMULATOR_HAVE_MOAB FALSE)
  endif()
endif()

message(STATUS "Emulator MOAB: requested=${EMULATOR_ENABLE_MOAB} "
  "standalone=${STANDALONE_MODE} USE_MOAB=${USE_MOAB} "
  "-> EMULATOR_HAVE_MOAB=${EMULATOR_HAVE_MOAB}")

if (STANDALONE_MODE)
  find_package(MPI COMPONENTS C)
  if (NOT MPI_FOUND)
    message(FATAL_ERROR "MPI is required for Standalone Mode, but it couldn't be found!")
  endif()
  link_libraries(MPI::MPI_C)

  # Fetch MOAB so we don't have to have it preinstalled
  if (EMULATOR_ENABLE_MOAB)
  add_library(MOAB STATIC IMPORTED GLOBAL)
  set_target_properties(MOAB PROPERTIES IMPORTED_LOCATION ${PROJECT_BINARY_DIR}/lib/libMOAB.a)
  include(ExternalProject)
  set(MOAB_OPTIONS -G ${CMAKE_GENERATOR})
  set(MOAB_OPTIONS ${MOAB_OPTIONS} -DCMAKE_INSTALL_PREFIX=${PROJECT_BINARY_DIR})
  set(MOAB_OPTIONS ${MOAB_OPTIONS} -DBUILD_SHARED_LIBS=OFF)
  set(MOAB_OPTIONS ${MOAB_OPTIONS} -DENABLE_MPI=ON)
  set(MOAB_OPTIONS ${MOAB_OPTIONS} -DENABLE_FORTRAN=OFF)
  set(MOAB_OPTIONS ${MOAB_OPTIONS} -DENABLE_PYMOAB=OFF)
  set(MOAB_OPTIONS ${MOAB_OPTIONS} -DENABLE_TESTING=OFF)
  ExternalProject_Add(MOAB_proj
    URL https://bitbucket.org/fathomteam/moab/get/3fa8ae9e8025e0c1349792dee1f39b82ad8c1a33.tar.gz # 5.6.0
    URL_MD5 640aced62afe329596ca5953df57e79c
    DOWNLOAD_NAME moab.tar.gz
    DOWNLOAD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/downloads
    DOWNLOAD_EXTRACT_TIMESTAMP OFF
    PREFIX ${CMAKE_CURRENT_BINARY_DIR}/moab
    CMAKE_ARGS ${MOAB_OPTIONS}
    LOG_CONFIGURE TRUE
    LOG_BUILD TRUE
    LOG_INSTALL TRUE
    BUILD_BYPRODUCTS ${PROJECT_BINARY_DIR}/lib/libMOAB.a
  )
  add_dependencies(MOAB MOAB_proj)

  include_directories(${PROJECT_BINARY_DIR}/include)
  link_directories(${PROJECT_BINARY_DIR}/lib)
  endif()
endif()

# Add subdirectories
add_subdirectory(common)
add_subdirectory(emulatoratm)
add_subdirectory(emulatorocn)
add_subdirectory(driver)
