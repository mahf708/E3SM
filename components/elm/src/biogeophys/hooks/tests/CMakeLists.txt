# Standalone test of the ELM site adapter for elm.photosynthesis.stomatal_conductance@1.
# Builds the hook runtime from components/emulators and ELM's StomatalHookMod.F90 as is.
#
#   cmake <this dir> -DSTOMATAL_PACKAGE_DIR=<package dir> -DPython3_EXECUTABLE=<python with numpy> \
#         -DCMAKE_C_COMPILER=cc -DCMAKE_CXX_COMPILER=CC -DCMAKE_Fortran_COMPILER=ftn
cmake_minimum_required(VERSION 3.20)
project(elm_stomatal_hook_test C CXX Fortran)
enable_testing()

set(E3SM_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../..)
set(STOMATAL_PACKAGE_DIR "" CACHE PATH "package implementing elm.photosynthesis.stomatal_conductance@1")
if(NOT EXISTS ${STOMATAL_PACKAGE_DIR}/package.yaml)
  message(FATAL_ERROR "set -DSTOMATAL_PACKAGE_DIR to a package directory")
endif()

set(STANDALONE_MODE ON CACHE BOOL "")
set(EMULATOR_ENABLE_PYTHON ON CACHE BOOL "")
set(EMULATOR_ENABLE_TESTS OFF CACHE BOOL "")
set(BUILD_EMULATOR_TESTS OFF CACHE BOOL "")
add_subdirectory(${E3SM_ROOT}/components/emulators emulators)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_paths()['purelib'])"
  OUTPUT_VARIABLE _site OUTPUT_STRIP_TRAILING_WHITESPACE)
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import sys; print(sys.base_prefix)"
  OUTPUT_VARIABLE _home OUTPUT_STRIP_TRAILING_WHITESPACE)

add_executable(test_stomatal_hook
  test_stomatal_hook.F90
  ${CMAKE_CURRENT_SOURCE_DIR}/../../StomatalHookMod.F90       # the ELM source file, unmodified
  ${E3SM_ROOT}/share/util/shr_kind_mod.F90)
target_compile_definitions(test_stomatal_hook PRIVATE ELM_NAMED_HOOKS
  "CONTRACT=\"${CMAKE_CURRENT_SOURCE_DIR}/../stomatal_conductance.yaml\""
  "PACKAGE=\"${STOMATAL_PACKAGE_DIR}\""
  "SITE_PACKAGES=\"${_site}\"")
target_compile_options(test_stomatal_hook PRIVATE -ffree-line-length-none)
target_link_libraries(test_stomatal_hook PRIVATE emulator_hooks)
set_target_properties(test_stomatal_hook PROPERTIES LINKER_LANGUAGE Fortran)
add_test(NAME elm_stomatal_hook COMMAND test_stomatal_hook)
set_tests_properties(elm_stomatal_hook PROPERTIES ENVIRONMENT "PYTHONHOME=${_home}")
