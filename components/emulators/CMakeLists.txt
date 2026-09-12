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

# The python emulators that ship with E3SM.  Baked into the backend as a
# sys.path entry so a run does not have to set PYTHONPATH.
set(EMULATOR_PYTHON_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/common/python")

# The LibTorch backend is the other opt-in: it runs a TorchScript module
# directly, which is what the traced ACE / Samudra checkpoints are.  Point
# CMAKE_PREFIX_PATH (or Torch_DIR) at a libtorch install to enable it.
option(EMULATOR_ENABLE_LIBTORCH
  "Build the LibTorch inference backend (needs a libtorch install)" OFF)

if(EMULATOR_ENABLE_LIBTORCH)
  find_package(Torch REQUIRED)
endif()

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

  # Enable testing at the top level
  enable_testing()
endif()

if (STANDALONE_MODE)
  find_package(MPI COMPONENTS C)
  if (NOT MPI_FOUND)
    message(FATAL_ERROR "MPI is required for Standalone Mode, but it couldn't be found!")
  endif()
  link_libraries(MPI::MPI_C)

  # Fetch MOAB so we don't have to have it preinstalled
  add_library(MOAB STATIC IMPORTED GLOBAL)
  set_target_properties(MOAB PROPERTIES IMPORTED_LOCATION ${PROJECT_BINARY_DIR}/lib/libMOAB.a)
  include(ExternalProject)
  set(MOAB_OPTIONS -G ${CMAKE_GENERATOR})
  set(MOAB_OPTIONS ${MOAB_OPTIONS} -DCMAKE_INSTALL_PREFIX=${PROJECT_BINARY_DIR})
  # Pin the library directory.  MOAB uses GNUInstallDirs, which installs to
  # lib64 on SUSE-family systems (Perlmutter among them), while the imported
  # target above and link_directories below both expect lib.  Without this the
  # build finishes MOAB and then fails every test target with "No rule to make
  # target 'lib/libMOAB.a'" -- deterministically, however often it is rerun.
  set(MOAB_OPTIONS ${MOAB_OPTIONS} -DCMAKE_INSTALL_LIBDIR=lib)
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

# Add subdirectories
add_subdirectory(common)
add_subdirectory(emulatoratm)
add_subdirectory(driver)
