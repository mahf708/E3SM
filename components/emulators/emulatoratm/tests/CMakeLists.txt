# EmulatorAtm tests

add_executable(test_emulator_atm test_emulator_atm.cpp)
target_link_libraries(test_emulator_atm PRIVATE emulatoratm Catch2)

# One rank by default, so the test runs wherever ctest does.
add_test(NAME emulator_atm_tests COMMAND test_emulator_atm)
set_tests_properties(emulator_atm_tests PROPERTIES
  ENVIRONMENT "MPICH_GPU_SUPPORT_ENABLED=0")

# The decomposition is only really exercised on several ranks, and that needs
# a launcher that works where ctest runs (inside an allocation, on a cluster).
set(EMULATOR_TEST_MPI_RANKS 0 CACHE STRING
  "If greater than 1, also run MPI tests on this many ranks via MPIEXEC")
if(EMULATOR_TEST_MPI_RANKS GREATER 1)
  add_test(NAME emulator_atm_tests_np${EMULATOR_TEST_MPI_RANKS}
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}
            ${EMULATOR_TEST_MPI_RANKS} ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:test_emulator_atm> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(emulator_atm_tests_np${EMULATOR_TEST_MPI_RANKS}
    PROPERTIES ENVIRONMENT "MPICH_GPU_SUPPORT_ENABLED=0")
endif()
