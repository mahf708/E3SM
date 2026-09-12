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
