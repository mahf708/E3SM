# Ocean emulator component tests.
#
# Every one of these runs with no model file, no netCDF and no MPI launcher:
# the coupling logic takes its state from a MemoryStateSource and its model
# from the stub backend, which is what makes it testable in CI at all.

add_executable(test_ocean_forcing test_ocean_forcing.cpp)
target_link_libraries(test_ocean_forcing PRIVATE emulatorocn)
target_include_directories(test_ocean_forcing PRIVATE ${CATCH2_INCLUDE_DIR})
add_test(NAME ocean_forcing_tests COMMAND test_ocean_forcing)

add_executable(test_ocean_export test_ocean_export.cpp)
target_link_libraries(test_ocean_export PRIVATE emulatorocn)
target_include_directories(test_ocean_export PRIVATE ${CATCH2_INCLUDE_DIR})
add_test(NAME ocean_export_tests COMMAND test_ocean_export)

add_executable(test_ocean_component test_ocean_component.cpp)
target_link_libraries(test_ocean_component PRIVATE emulatorocn)
target_include_directories(test_ocean_component PRIVATE ${CATCH2_INCLUDE_DIR})
add_test(NAME ocean_component_tests COMMAND test_ocean_component)

# Test for the netCDF initial-condition reader
#
# The fixtures are netCDF files, and nothing in this component can write one --
# the reader opens NC_NOWRITE -- so they are generated at build time by an
# interpreter that has netCDF4.  That interpreter is not necessarily
# the one E3SM was configured with, so it can be named explicitly:
#
#   -DEMULATOR_NETCDF_PYTHON=/path/to/venv/bin/python
#
# If no such interpreter turns up the test is simply not registered, the same
# way the libtorch fixture generator is handled in common/tests/CMakeLists.txt:
# a missing test-fixture generator must not break somebody's build.  Nothing
# about the *reader* needs python; only its fixtures do.
if(EMULATOR_ENABLE_NETCDF)
  set(EMULATOR_NETCDF_PYTHON "" CACHE FILEPATH
    "Python interpreter with netCDF4, used to write the netCDF test fixtures")

  set(EMULATOR_NETCDF_PYTHON_FOUND "")
  foreach(_nc_py_candidate
      "${EMULATOR_NETCDF_PYTHON}"
      "${Python3_EXECUTABLE}"
      "python3")
    if(_nc_py_candidate AND NOT EMULATOR_NETCDF_PYTHON_FOUND)
      execute_process(COMMAND ${_nc_py_candidate} -c
          "import netCDF4; print(netCDF4.__version__)"
        RESULT_VARIABLE _nc_py_failed
        OUTPUT_VARIABLE _nc_py_version
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
      if(NOT _nc_py_failed)
        set(EMULATOR_NETCDF_PYTHON_FOUND "${_nc_py_candidate}")
        set(EMULATOR_NETCDF_PYTHON_VERSION "${_nc_py_version}")
      endif()
    endif()
  endforeach()

  if(NOT EMULATOR_NETCDF_PYTHON_FOUND)
    message(STATUS "Emulator tests: no python with netCDF4 found, skipping the "
      "netCDF state-source test (it needs one to write its fixtures). Set "
      "-DEMULATOR_NETCDF_PYTHON=/path/to/python to enable it.")
  else()
    message(STATUS "Emulator tests: writing the netCDF fixtures with "
      "${EMULATOR_NETCDF_PYTHON_FOUND} (netCDF4 "
      "${EMULATOR_NETCDF_PYTHON_VERSION})")

    set(EMULATOR_NETCDF_FIXTURE_DIR ${CMAKE_CURRENT_BINARY_DIR}/netcdf_fixtures)
    set(EMULATOR_NETCDF_FIXTURES
      ${EMULATOR_NETCDF_FIXTURE_DIR}/ic_good.nc
      ${EMULATOR_NETCDF_FIXTURE_DIR}/ic_xy.nc
      ${EMULATOR_NETCDF_FIXTURE_DIR}/ic_nodimnames.nc)

    add_custom_command(
      OUTPUT ${EMULATOR_NETCDF_FIXTURES}
      COMMAND ${EMULATOR_NETCDF_PYTHON_FOUND}
              ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/make_netcdf_fixture.py
              ${EMULATOR_NETCDF_FIXTURE_DIR}
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/make_netcdf_fixture.py
      COMMENT "Writing the netCDF test fixtures"
      VERBATIM)
    add_custom_target(netcdf_test_fixtures DEPENDS ${EMULATOR_NETCDF_FIXTURES})

    add_executable(test_netcdf_state_source test_netcdf_state_source.cpp)
    add_dependencies(test_netcdf_state_source netcdf_test_fixtures)
    target_link_libraries(test_netcdf_state_source PRIVATE emulatorocn)
    target_include_directories(test_netcdf_state_source PRIVATE
      ${CATCH2_INCLUDE_DIR})
    target_compile_definitions(test_netcdf_state_source PRIVATE
      EMULATOR_TEST_NETCDF_FIXTURE_DIR="${EMULATOR_NETCDF_FIXTURE_DIR}")
    add_test(NAME netcdf_state_source_tests COMMAND test_netcdf_state_source)
  endif()
endif()
