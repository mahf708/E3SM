# Emulator Components build configuration
# Handles the emulator framework and component shims.
#
# Important design point:
#   CMake should only decide whether the emulator framework is built.
#   It should not decide which emulator implementation is active.
#   Runtime configuration and the emulator factory decide that.

# Capture this file's directory at include-time.
# CMAKE_CURRENT_LIST_DIR inside a function body is evaluated at call time.
set(_EMULATOR_BUILD_COMPS_DIR ${CMAKE_CURRENT_LIST_DIR})

function(build_emulator_comps)

  # Detect whether any emulator component was requested.
  set(EMULATOR_ENABLED FALSE)
  set(_EMULATOR_COMP_NAMES "")

  foreach(_comp IN LISTS COMP_NAMES)
    if(_comp MATCHES "^emulator")
      set(EMULATOR_ENABLED TRUE)
      list(APPEND _EMULATOR_COMP_NAMES "${_comp}")
    endif()
  endforeach()

  if(NOT EMULATOR_ENABLED)
    return()
  endif()

  message(STATUS "")
  message(STATUS "=================================================================")
  message(STATUS "  Building Emulator Components Framework")
  message(STATUS "=================================================================")
  message(STATUS "  Emulator component requests: ${_EMULATOR_COMP_NAMES}")

  include(${_EMULATOR_BUILD_COMPS_DIR}/common_setup.cmake)

  # ---------------------------------------------------------------------------
  # Python backend. The case names the virtual environment its emulators'
  # Python models run in (EMULATOR_PYTHON_VENV, passed by the components'
  # buildlib_cmake); the embedded interpreter is built against that
  # environment's Python, so the two always match.
  # ---------------------------------------------------------------------------
  if(EMULATOR_PYTHON_VENV AND NOT EMULATOR_PYTHON_VENV STREQUAL "UNSET")
    if(NOT EXISTS ${EMULATOR_PYTHON_VENV}/bin/python)
      message(FATAL_ERROR "EMULATOR_PYTHON_VENV=${EMULATOR_PYTHON_VENV} has no bin/python")
    endif()
    set(ENV{VIRTUAL_ENV} ${EMULATOR_PYTHON_VENV})
    set(Python3_FIND_VIRTUALENV ONLY)
    set(Python3_EXECUTABLE ${EMULATOR_PYTHON_VENV}/bin/python CACHE FILEPATH "" FORCE)
    set(EMULATOR_ENABLE_PYTHON ON CACHE BOOL "" FORCE)
    message(STATUS "  Python backend: ${EMULATOR_PYTHON_VENV}")
  endif()

  # ---------------------------------------------------------------------------
  # MOAB. The coupler API's MOAB exchange links it. E3SM finds MOAB only for
  # the MOAB driver (USE_MOAB); with the MCT driver, use the machine's
  # MOAB_ROOT, which config_machines.xml sets on the supported machines.
  # ---------------------------------------------------------------------------
  if(NOT TARGET MOAB)
    if(NOT MOAB_FOUND)
      if(DEFINED ENV{MOAB_ROOT})
        find_package(MOAB REQUIRED CONFIG PATHS $ENV{MOAB_ROOT}/lib/cmake/MOAB NO_DEFAULT_PATH)
      else()
        message(FATAL_ERROR "The emulator components need MOAB: set MOAB_ROOT for this machine")
      endif()
    endif()
    add_library(MOAB INTERFACE IMPORTED GLOBAL)
    separate_arguments(_moab_libs UNIX_COMMAND "${MOAB_LIBRARIES}")
    target_link_libraries(MOAB INTERFACE ${_moab_libs})
    target_include_directories(MOAB INTERFACE ${MOAB_INCLUDE_DIRS})
    message(STATUS "  MOAB: ${MOAB_INCLUDE_DIRS}")
  endif()

  # ---------------------------------------------------------------------------
  # Build the complete emulator framework.
  # ---------------------------------------------------------------------------
  set(EMULATOR_COMPS_DIR ${_EMULATOR_BUILD_COMPS_DIR}/../emulators)

  if(EXISTS ${EMULATOR_COMPS_DIR}/CMakeLists.txt)
    message(STATUS "  Including emulator components from:")
    message(STATUS "    ${EMULATOR_COMPS_DIR}")
    add_subdirectory(${EMULATOR_COMPS_DIR} ${CMAKE_BINARY_DIR}/emulators)
  else()
    message(FATAL_ERROR
      "Emulator components directory not found!\n"
      "  Expected: ${EMULATOR_COMPS_DIR}/CMakeLists.txt\n"
      "  Current source dir: ${CMAKE_SOURCE_DIR}\n"
      "Please ensure the emulator components are present in the source tree.")
  endif()

  # ---------------------------------------------------------------------------
  # Export variables for build_model.cmake.
  #
  # These are framework/build integration variables only. Runtime configuration
  # chooses the actual emulator behavior through the emulator factory.
  # ---------------------------------------------------------------------------
  set(EMULATOR_COMPS_BUILT TRUE CACHE INTERNAL "Emulator components were built")
  set(EMULATOR_COMMON_LIB emulator_common CACHE INTERNAL "Common emulator library")

  # ---------------------------------------------------------------------------
  # Component aliases: build_model.cmake links each component class by its
  # class name, so each emulated component's library stands in for that class.
  # ---------------------------------------------------------------------------
  foreach(_comp IN LISTS _EMULATOR_COMP_NAMES)
    string(REGEX REPLACE "^emulator" "" _class ${_comp})
    if(NOT TARGET ${_comp})
      message(FATAL_ERROR "The case selects ${_comp}, but the emulator package "
                          "defines no ${_comp} target")
    endif()
    add_library(${_class} ALIAS ${_comp})
  endforeach()

  # ---------------------------------------------------------------------------
  # Export emulator component names so the normal component build can skip them.
  # ---------------------------------------------------------------------------
  set(EMULATOR_COMP_NAMES ${_EMULATOR_COMP_NAMES} PARENT_SCOPE)
  set(EMULATOR_COMP_NAMES ${_EMULATOR_COMP_NAMES} CACHE INTERNAL "List of emulator component names")

  message(STATUS "  Emulator components to skip in build_model: ${_EMULATOR_COMP_NAMES}")
  message(STATUS "=================================================================")
  message(STATUS "  Emulator Components configuration complete")
  message(STATUS "=================================================================")
  message(STATUS "")

endfunction()
