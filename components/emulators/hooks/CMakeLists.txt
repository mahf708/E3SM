# Named hooks (RFC 0001): contract-checked, mode-aware wrapper over the
# inference backends, plus a C ABI and Fortran module for Fortran hosts.
# Depends only on emulator_inference and yaml-cpp, so a component can link it
# without the coupler.
add_library(emulator_hooks named_hook.cpp hook_c_api.cpp named_hooks_mod.F90)
target_compile_features(emulator_hooks PUBLIC cxx_std_20)
target_include_directories(emulator_hooks PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_BINARY_DIR}/modules)
set_target_properties(emulator_hooks PROPERTIES
  Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/modules)
if(TARGET yaml-cpp::yaml-cpp)
  set(_yaml yaml-cpp::yaml-cpp)
else()
  set(_yaml yaml-cpp)
endif()
target_link_libraries(emulator_hooks PUBLIC emulator_inference PRIVATE ${_yaml})

if(EMULATOR_ENABLE_TESTS)
  set(_fix ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures)
  add_executable(test_named_hook tests/test_named_hook.cpp)
  target_link_libraries(test_named_hook PRIVATE emulator_hooks Catch2)
  target_compile_definitions(test_named_hook PRIVATE HOOKS_FIXTURE_DIR="${_fix}"
    HOOKS_SITE_PACKAGES="${EMULATOR_PYTHON_SITE_PACKAGES}")
  add_test(NAME named_hook_tests COMMAND test_named_hook)

  if(EMULATOR_ENABLE_PYTHON AND NOT EMULATOR_NUMPY_MISSING)
  add_executable(test_hook_fortran tests/test_hook_fortran.F90)
  set_source_files_properties(tests/test_hook_fortran.F90 PROPERTIES
    COMPILE_DEFINITIONS "HOOKS_FIXTURE_DIR=\"${_fix}\";HOOKS_SITE_PACKAGES=\"${EMULATOR_PYTHON_SITE_PACKAGES}\"")
  target_link_libraries(test_hook_fortran PRIVATE emulator_hooks)
  set_target_properties(test_hook_fortran PROPERTIES LINKER_LANGUAGE Fortran)
  add_test(NAME named_hook_fortran_tests COMMAND test_hook_fortran)
  endif()

  if(EMULATOR_ENABLE_PYTHON AND NOT EMULATOR_NUMPY_MISSING)
    target_compile_definitions(test_named_hook PRIVATE HOOKS_HAVE_PYTHON)
    set_tests_properties(named_hook_tests named_hook_fortran_tests PROPERTIES
      ENVIRONMENT "PYTHONHOME=${EMULATOR_PYTHON_HOME}")
  endif()
endif()
