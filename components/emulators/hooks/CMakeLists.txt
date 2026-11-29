# Named hooks (RFC 0001): contract-checked, mode-aware wrapper over the
# inference backends, plus a C ABI and Fortran module for Fortran hosts.
# Depends only on emulator_inference and yaml-cpp, so a component can link it
# without the coupler.
# emulator_hooks_core: C++ only (C++ hosts: EAMxx, Omega).
# emulator_hooks: core + the Fortran module named_hooks_mod (Fortran hosts: EAM, ELM),
# or just the core when the project has no Fortran compiler.
add_library(emulator_hooks_core named_hook.cpp hook_c_api.cpp)
target_compile_features(emulator_hooks_core PUBLIC cxx_std_20)
target_include_directories(emulator_hooks_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
if(TARGET yaml-cpp::yaml-cpp)
  set(_yaml yaml-cpp::yaml-cpp)
else()
  set(_yaml yaml-cpp)
endif()
target_link_libraries(emulator_hooks_core PUBLIC emulator_inference PRIVATE ${_yaml})

if(CMAKE_Fortran_COMPILER_LOADED)
  add_library(emulator_hooks named_hooks_mod.F90)
  set_target_properties(emulator_hooks PROPERTIES
    Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/modules)
  target_include_directories(emulator_hooks PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/modules)
  target_link_libraries(emulator_hooks PUBLIC emulator_hooks_core)
else()
  add_library(emulator_hooks INTERFACE)
  target_link_libraries(emulator_hooks INTERFACE emulator_hooks_core)
endif()

if(EMULATOR_ENABLE_TESTS)
  set(_fix ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures)
  add_executable(test_named_hook tests/test_named_hook.cpp)
  target_link_libraries(test_named_hook PRIVATE emulator_hooks_core Catch2)
  target_compile_definitions(test_named_hook PRIVATE HOOKS_FIXTURE_DIR="${_fix}"
    HOOKS_SITE_PACKAGES="${EMULATOR_PYTHON_SITE_PACKAGES}")
  add_test(NAME named_hook_tests COMMAND test_named_hook)
  add_executable(bench_named_hook tests/bench_named_hook.cpp)   # not a test: run by hand
  target_link_libraries(bench_named_hook PRIVATE emulator_hooks_core)
  add_executable(bench_multi_hook tests/bench_multi_hook.cpp)   # several hooks per process; run by hand
  target_link_libraries(bench_multi_hook PRIVATE emulator_hooks_core)

  if(EMULATOR_ENABLE_PYTHON AND NOT EMULATOR_NUMPY_MISSING AND CMAKE_Fortran_COMPILER_LOADED)
  add_executable(test_hook_fortran tests/test_hook_fortran.F90)
  set_source_files_properties(tests/test_hook_fortran.F90 PROPERTIES
    COMPILE_DEFINITIONS "HOOKS_FIXTURE_DIR=\"${_fix}\";HOOKS_SITE_PACKAGES=\"${EMULATOR_PYTHON_SITE_PACKAGES}\"")
  target_link_libraries(test_hook_fortran PRIVATE emulator_hooks)
  set_target_properties(test_hook_fortran PROPERTIES LINKER_LANGUAGE Fortran)
  add_test(NAME named_hook_fortran_tests COMMAND test_hook_fortran)
  set_tests_properties(named_hook_fortran_tests PROPERTIES ENVIRONMENT "PYTHONHOME=${EMULATOR_PYTHON_HOME}")
  endif()

  if(EMULATOR_ENABLE_PYTHON AND NOT EMULATOR_NUMPY_MISSING)
    target_compile_definitions(test_named_hook PRIVATE HOOKS_HAVE_PYTHON)
    set_tests_properties(named_hook_tests PROPERTIES
      ENVIRONMENT "PYTHONHOME=${EMULATOR_PYTHON_HOME}")
  endif()
endif()
