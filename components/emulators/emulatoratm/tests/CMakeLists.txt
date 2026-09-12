# EmulatorAtm tests

add_executable(test_emulator_atm test_emulator_atm.cpp)
target_link_libraries(test_emulator_atm PRIVATE emulatoratm Catch2)

emulator_add_mpi_test(emulator_atm_tests test_emulator_atm)
