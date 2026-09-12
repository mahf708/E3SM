# Common tests
# Test for emulator_registry
add_executable(test_emulator_registry test_emulator_registry.cpp)
target_link_libraries(test_emulator_registry PRIVATE emulator_common Catch2)
add_test(NAME emulator_registry_tests COMMAND test_emulator_registry)

# Test for emulator
add_executable(test_emulator test_emulator.cpp)
target_link_libraries(test_emulator PRIVATE emulator_common Catch2)
add_test(NAME emulator_tests COMMAND test_emulator)

# Test for InferenceConfig and utilities
add_executable(test_inference_config test_inference_config.cpp)
target_link_libraries(test_inference_config PRIVATE emulator_common Catch2)
add_test(NAME inference_config_tests COMMAND test_inference_config)

# Test for Tensor / TensorMap
add_executable(test_inference_tensor test_inference_tensor.cpp)
target_link_libraries(test_inference_tensor PRIVATE emulator_common)
target_include_directories(test_inference_tensor PRIVATE ${CATCH2_INCLUDE_DIR})
add_test(NAME inference_tensor_tests COMMAND test_inference_tensor)

# Test for StubBackend
add_executable(test_inference_stub_backend test_inference_stub_backend.cpp)
target_link_libraries(test_inference_stub_backend PRIVATE emulator_common Catch2)
add_test(NAME inference_stub_backend_tests COMMAND test_inference_stub_backend)

# Test for InferenceContext
add_executable(test_inference_context test_inference_context.cpp)
target_link_libraries(test_inference_context PRIVATE emulator_common)
target_include_directories(test_inference_context PRIVATE ${CATCH2_INCLUDE_DIR})
add_test(NAME inference_context_tests COMMAND test_inference_context)

# Test for the channel table and its registry
add_executable(test_channel_table test_channel_table.cpp)
target_link_libraries(test_channel_table PRIVATE emulator_common)
target_include_directories(test_channel_table PRIVATE ${CATCH2_INCLUDE_DIR})
add_test(NAME channel_table_tests COMMAND test_channel_table)

# Test for the coupling window: clock, accumulator, interpolator, masks
add_executable(test_coupling_window test_coupling_window.cpp)
target_link_libraries(test_coupling_window PRIVATE emulator_common)
target_include_directories(test_coupling_window PRIVATE ${CATCH2_INCLUDE_DIR})
add_test(NAME coupling_window_tests COMMAND test_coupling_window)

# Test for the in-process side channels
add_executable(test_side_channel test_side_channel.cpp)
target_link_libraries(test_side_channel PRIVATE emulator_common)
target_include_directories(test_side_channel PRIVATE ${CATCH2_INCLUDE_DIR})
add_test(NAME side_channel_tests COMMAND test_side_channel)

# Test for the restart seam
add_executable(test_restart_state test_restart_state.cpp)
target_link_libraries(test_restart_state PRIVATE emulator_common)
target_include_directories(test_restart_state PRIVATE ${CATCH2_INCLUDE_DIR})
add_test(NAME restart_state_tests COMMAND test_restart_state)

# Test for the embedded-Python backend
if(EMULATOR_ENABLE_PYTHON)
  add_executable(test_inference_python_backend test_inference_python_backend.cpp)
  target_link_libraries(test_inference_python_backend PRIVATE emulator_common)
  target_include_directories(test_inference_python_backend PRIVATE ${CATCH2_INCLUDE_DIR})
  target_compile_definitions(test_inference_python_backend PRIVATE
    EMULATOR_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
  add_test(NAME inference_python_backend_tests COMMAND test_inference_python_backend)
endif()

# The python package is pure numpy, so it is tested where it is written
# rather than through the C++ bridge: this runs with no MPI, no launcher and
# no torch, which is what makes it worth having in CI.
if(Python3_EXECUTABLE AND NOT EMULATOR_NUMPY_MISSING)
  add_test(NAME inference_python_package_tests
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/test_e3sm_emulator.py)
  set_tests_properties(inference_python_package_tests PROPERTIES
    ENVIRONMENT
      "PYTHONPATH=${EMULATOR_PYTHON_PACKAGE_DIR}:${CMAKE_CURRENT_SOURCE_DIR}/python")
endif()

if(Python3_EXECUTABLE AND NOT EMULATOR_NUMPY_MISSING)
  add_test(NAME inference_example_tests
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/test_example.py)
  set_tests_properties(inference_example_tests PROPERTIES
    ENVIRONMENT
      "PYTHONPATH=${EMULATOR_PYTHON_PACKAGE_DIR}:${CMAKE_CURRENT_SOURCE_DIR}/python")
endif()

# Test for the LibTorch backend
#
# The fixtures are TorchScript archives, and only Python can write one
# (torch.jit.save has no C++ equivalent), so they are generated at build time
# by an interpreter that has torch.  That interpreter is not necessarily the
# one E3SM was configured with -- on a cluster it is usually a venv -- so it
# can be named explicitly:
#
#   -DEMULATOR_TORCH_PYTHON=/path/to/venv/bin/python
#
# If no such interpreter turns up, the test is simply not registered: a
# missing test-fixture generator must not break somebody's build.
#
# The saving interpreter's torch and the libtorch this links against do not
# have to be the same release, but they do have to agree: a TorchScript
# archive from a much newer torch uses bytecode an older libtorch refuses to
# load, and that shows up as a load failure in this test rather than as
# anything subtle.  Matching the two is the easiest way to be sure.
if(EMULATOR_ENABLE_LIBTORCH)
  set(EMULATOR_TORCH_PYTHON "" CACHE FILEPATH
    "Python interpreter with torch, used to write the TorchScript test fixtures")

  set(EMULATOR_TORCH_PYTHON_FOUND "")
  foreach(_torch_py_candidate
      "${EMULATOR_TORCH_PYTHON}"
      "${Python3_EXECUTABLE}"
      "python3")
    if(_torch_py_candidate AND NOT EMULATOR_TORCH_PYTHON_FOUND)
      execute_process(COMMAND ${_torch_py_candidate} -c
          "import torch; print(torch.__version__)"
        RESULT_VARIABLE _torch_py_failed
        OUTPUT_VARIABLE _torch_py_version
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
      if(NOT _torch_py_failed)
        set(EMULATOR_TORCH_PYTHON_FOUND "${_torch_py_candidate}")
        set(EMULATOR_TORCH_PYTHON_VERSION "${_torch_py_version}")
      endif()
    endif()
  endforeach()

  if(NOT EMULATOR_TORCH_PYTHON_FOUND)
    message(STATUS "Emulator tests: no python with torch found, skipping the "
      "libtorch backend test (it needs torch.jit.save to write its "
      "fixtures). Set -DEMULATOR_TORCH_PYTHON=/path/to/python to enable it.")
  else()
    message(STATUS "Emulator tests: writing the TorchScript fixtures with "
      "${EMULATOR_TORCH_PYTHON_FOUND} (torch ${EMULATOR_TORCH_PYTHON_VERSION}); "
      "libtorch ${Torch_VERSION} has to be able to load what it saves")

    set(EMULATOR_TORCH_FIXTURE_DIR ${CMAKE_CURRENT_BINARY_DIR}/torch_fixtures)
    set(EMULATOR_TORCH_FIXTURES
      ${EMULATOR_TORCH_FIXTURE_DIR}/libtorch_affine.pt
      ${EMULATOR_TORCH_FIXTURE_DIR}/libtorch_tuple.pt
      ${EMULATOR_TORCH_FIXTURE_DIR}/libtorch_channels.pt)

    add_custom_command(
      OUTPUT ${EMULATOR_TORCH_FIXTURES}
      COMMAND ${EMULATOR_TORCH_PYTHON_FOUND}
              ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/make_libtorch_fixture.py
              ${EMULATOR_TORCH_FIXTURE_DIR}
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/make_libtorch_fixture.py
      COMMENT "Writing the TorchScript test fixtures"
      VERBATIM)
    add_custom_target(libtorch_test_fixtures DEPENDS ${EMULATOR_TORCH_FIXTURES})

    add_executable(test_inference_libtorch_backend
      test_inference_libtorch_backend.cpp)
    add_dependencies(test_inference_libtorch_backend libtorch_test_fixtures)
    target_link_libraries(test_inference_libtorch_backend PRIVATE emulator_common)
    target_include_directories(test_inference_libtorch_backend PRIVATE
      ${CATCH2_INCLUDE_DIR})
    target_compile_definitions(test_inference_libtorch_backend PRIVATE
      EMULATOR_TEST_TORCH_FIXTURE_DIR="${EMULATOR_TORCH_FIXTURE_DIR}")
    add_test(NAME inference_libtorch_backend_tests
      COMMAND test_inference_libtorch_backend)
  endif()
endif()
