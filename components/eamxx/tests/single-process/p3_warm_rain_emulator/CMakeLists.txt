include (ScreamUtils)

# P3's warm-rain emulator is a python module, run through the python inference
# backend of components/emulators
if (NOT EAMXX_ENABLE_INFERENCE)
  return()
endif()

# The SDM-trained emulator needs torch in the python the backend embeds
execute_process(COMMAND ${EAMXX_INFERENCE_PYTHON} -c "import numpy, torch"
  RESULT_VARIABLE NO_TORCH OUTPUT_QUIET ERROR_QUIET)
if (NO_TORCH)
  # (an error, not a skip: the test must not go missing unnoticed)
  message(FATAL_ERROR "Test p3_warm_rain_emulator needs numpy and torch, but '${EAMXX_INFERENCE_PYTHON}' "
    "cannot import them. Set -DPython3_EXECUTABLE=/path/to/python.")
endif()

set (TEST_BASE_NAME p3_warm_rain_emulator)
set (ATM_TIME_STEP 100)
set (NUM_STEPS 6)
set (RUN_T0 2021-10-12-45000)

CreateADUnitTestExec(${TEST_BASE_NAME}
  LIBS p3)

GetInputFile(scream/init/${EAMxx_tests_IC_FILE_72lev})

# The packages: synthetic ones (synthetic_emulators.py), and the SDM-trained one
set (SDM_PACKAGE ${SCREAM_SRC_DIR}/physics/p3/warm_rain_emulator)
file(SHA256 ${CMAKE_CURRENT_SOURCE_DIR}/synthetic_emulators.py SYNTH_SHA)   # replace mode needs pinned packages
foreach (KIND nowhere no_rain drain nan)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/package.yaml.in
                 ${CMAKE_CURRENT_BINARY_DIR}/packages/${KIND}/package.yaml)
endforeach()

# Creates test p3_warm_rain_emulator_${CASE}, on RANKS MPI ranks, with the named
# hook p3.warm_rain in MODE (off, shadow, replace) and PACKAGE (a synthetic kind,
# sdm, or none). Optional: SKIP_NATIVE (false), ON_ERROR (abort).
macro (CreateCase CASE MODE PACKAGE FALLBACK_SCALE RANKS)
  set (CASE ${CASE})
  set (HOOK_MODE ${MODE})
  # raw hook outputs on history, when the hook runs
  set (HOOK_FIELDS "")
  if (NOT "${MODE}" STREQUAL "off")
    set (HOOK_FIELDS "  - p3_hook_qc2qr_autoconv_tend\n  - p3_hook_qc2qr_accret_tend\n  - p3_hook_use_cloud")
  endif()
  if ("${PACKAGE}" STREQUAL "sdm")
    set (PACKAGE ${SDM_PACKAGE})
  elseif ("${PACKAGE}" STREQUAL "native")
    set (PACKAGE ${CMAKE_CURRENT_SOURCE_DIR}/p3_native)
  elseif ("${PACKAGE}" STREQUAL "native_v2")
    set (PACKAGE ${CMAKE_CURRENT_SOURCE_DIR}/p3_native_v2)
  elseif ("${PACKAGE}" STREQUAL "none")
    set (PACKAGE "")
  else ()
    set (PACKAGE ${CMAKE_CURRENT_BINARY_DIR}/packages/${PACKAGE})
  endif()
  set (FALLBACK_SCALE ${FALLBACK_SCALE})
  set (REPLACES_P3 false)
  set (ON_ERROR abort)
  if (${ARGC} GREATER 5)
    set (REPLACES_P3 ${ARGV5})
  endif()
  if (${ARGC} GREATER 6)
    set (ON_ERROR ${ARGV6})
  endif()
  set (HOOK_VERSION 1)
  if (${ARGC} GREATER 7)
    set (HOOK_VERSION ${ARGV7})
  endif()
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/input.yaml ${CMAKE_CURRENT_BINARY_DIR}/input_${CASE}.yaml)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/output.yaml ${CMAKE_CURRENT_BINARY_DIR}/output_${CASE}.yaml)
  CreateUnitTestFromExec(${TEST_BASE_NAME}_${CASE} ${TEST_BASE_NAME}
    EXE_ARGS "--args -ifile=input_${CASE}.yaml"
    MPI_RANKS ${RANKS}
    LABELS p3 physics
    FIXTURES_SETUP_INDIVIDUAL ${TEST_BASE_NAME}_${CASE})
endmacro()

# Compares the outputs of two cases, within the optional tolerance (default 0: BFB)
macro (CompareCases NAME CASE1 RANKS1 CASE2 RANKS2)
  set (TOL 0)
  if (${ARGC} GREATER 5)
    set (TOL ${ARGV5})
  endif()
  add_test (NAME ${TEST_BASE_NAME}_${NAME}
    COMMAND ${SCREAM_BASE_DIR}/scripts/compare-nc-files
    -s ${TEST_BASE_NAME}_${CASE1}.INSTANT.nsteps_x1.np${RANKS1}.${RUN_T0}.nc
    -t ${TEST_BASE_NAME}_${CASE2}.INSTANT.nsteps_x1.np${RANKS2}.${RUN_T0}.nc --tol ${TOL}
    -c T_mid=T_mid qv=qv qc=qc qr=qr qi=qi qm=qm nc=nc nr=nr ni=ni bm=bm
       precip_liq_surf_mass=precip_liq_surf_mass precip_ice_surf_mass=precip_ice_surf_mass
       qc2qr_autoconv=qc2qr_autoconv qc2qr_accret=qc2qr_accret
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(${TEST_BASE_NAME}_${NAME} PROPERTIES
    LABELS "p3;physics"
    FIXTURES_REQUIRED "${TEST_BASE_NAME}_${CASE1}_np${RANKS1}_omp1;${TEST_BASE_NAME}_${CASE2}_np${RANKS2}_omp1")
endmacro()

# P3 with the hook off
CreateCase(stock off none 1.0 1)

# RFC 0001 §5: shadow never touches prognostics. A package that would drain all
# cloud water, in shadow mode, must leave P3 bit-for-bit P3.
CreateCase(shadow_drain shadow drain 1.0 1)
CompareCases(shadow_drain_vs_stock shadow_drain 1 stock 1)

# A package that never applies, in replace mode: the whole path runs (inputs,
# model, merge), and P3 must be BFB with P3 without it
CreateCase(nowhere replace nowhere 1.0 1)
CompareCases(nowhere_vs_stock nowhere 1 stock 1)

# on_error: a NaN in one cell. With native, the step falls back to P3 (masks 0),
# so the run is BFB with stock; with abort, the run must stop.
CreateCase(nan_native replace nan 1.0 1 false native)
CompareCases(nan_native_vs_stock nan_native 1 stock 1)
# ... also with a fallback scale: a rejected batch is not merged at all (no scaling)
CreateCase(nan_native_scaled replace nan 0.5 1 false native)
CompareCases(nan_native_scaled_vs_stock nan_native_scaled 1 stock 1)
CreateCase(nan_abort replace nan 1.0 1)
# (passes only if the run stops for the right reason, not merely if it fails)
set_tests_properties(${TEST_BASE_NAME}_nan_abort PROPERTIES
  PASS_REGULAR_EXPRESSION "qc2qr_autoconv_tend is not finite.*on_error=abort")

# What the emulator returns is what P3 uses, and what P3 gives it is its state:
# - an emulator of zero rates that applies everywhere: no autoconversion, no accretion;
# - an emulator that converts all the cloud water it is given to rain: no cloud water left.
macro (CreateCheckedCase CASE MODEL CHECK)
  CreateCase(${CASE} replace ${MODEL} 1.0 1 ${ARGN})
  add_test (NAME ${TEST_BASE_NAME}_${CASE}_check
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/check_synthetic.py ${CHECK}
            ${TEST_BASE_NAME}_${CASE}.INSTANT.nsteps_x1.np1.${RUN_T0}.nc
            ${TEST_BASE_NAME}_stock.INSTANT.nsteps_x1.np1.${RUN_T0}.nc
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(${TEST_BASE_NAME}_${CASE}_check PROPERTIES
    LABELS "p3;physics"
    FIXTURES_REQUIRED "${TEST_BASE_NAME}_${CASE}_np1_omp1;${TEST_BASE_NAME}_stock_np1_omp1")
endmacro()
CreateCheckedCase(no_rain no_rain no_rain)
CreateCheckedCase(drain drain drain)

# An emulator that replaces P3's rates is used in every cell, whatever its masks
# say: the one that never applies (and returns large rates) leaves no cloud water
CreateCheckedCase(replace nowhere drain true)

# A package that re-implements P3's own warm-rain formulas, in shadow: its raw rates
# should equal native P3's wherever the contract's inputs determine them (call.stage).
# check_native.py reports the agreement, split by liquid cloud fraction: the contract
# passes cell averages and no cloud fraction, so where cldfrac_liq < 1 no package can match.
CreateCase(native_shadow shadow native 1.0 1)
CompareCases(native_shadow_vs_stock native_shadow 1 stock 1)
add_test (NAME ${TEST_BASE_NAME}_native_shadow_report
  COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/check_native.py
          ${TEST_BASE_NAME}_native_shadow.INSTANT.nsteps_x1.np1.${RUN_T0}.nc
          ${SCREAM_DATA_DIR}/init/${EAMxx_tests_IC_FILE_72lev}
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(${TEST_BASE_NAME}_native_shadow_report PROPERTIES
  LABELS "p3;physics" FIXTURES_REQUIRED "${TEST_BASE_NAME}_native_shadow_np1_omp1")

# The same with contract @2, which adds cloud and rain fractions: the replica can now
# compute in-cloud rates as P3 does. What remains is P3's in-step adjustments.
CreateCase(native_v2_shadow shadow native_v2 1.0 1 false abort 2)
CompareCases(native_v2_shadow_vs_stock native_v2_shadow 1 stock 1)
add_test (NAME ${TEST_BASE_NAME}_native_v2_shadow_report
  COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/check_native.py
          ${TEST_BASE_NAME}_native_v2_shadow.INSTANT.nsteps_x1.np1.${RUN_T0}.nc
          ${SCREAM_DATA_DIR}/init/${EAMxx_tests_IC_FILE_72lev}
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(${TEST_BASE_NAME}_native_v2_shadow_report PROPERTIES
  LABELS "p3;physics" FIXTURES_REQUIRED "${TEST_BASE_NAME}_native_v2_shadow_np1_omp1")
# A @1 package is refused by a @2 host (versioning in practice)
CreateCase(v1_pkg_v2_host shadow native 1.0 1 false abort 2)
set_tests_properties(${TEST_BASE_NAME}_v1_pkg_v2_host PROPERTIES
  PASS_REGULAR_EXPRESSION "p3.warm_rain@2: package implements")

# The SDM package as TorchScript through the libtorch backend (optional: give the
# package directory, e.g. named-hooks examples/01-p3-warm-rain/package/sdm_warm_rain_v1_libtorch).
# It must give the same answers as the python package.
set (EAMXX_P3_HOOK_TS_PACKAGE "" CACHE PATH "TorchScript package for p3.warm_rain@1 (optional test)")
if (EMULATOR_ENABLE_LIBTORCH AND EAMXX_P3_HOOK_TS_PACKAGE)
  CreateCase(sdm_py replace sdm 0.36 1)
  set (SDM_PACKAGE_SAVE ${SDM_PACKAGE})
  set (SDM_PACKAGE ${EAMXX_P3_HOOK_TS_PACKAGE})
  CreateCase(sdm_ts replace sdm 0.36 1)
  set (SDM_PACKAGE ${SDM_PACKAGE_SAVE})
  CompareCases(sdm_ts_vs_py sdm_ts 1 sdm_py 1)
endif()

# The SDM-trained emulator, with the autoconversion fallback its authors suggest.
# torch does not always compute a grid point in exactly the same way in batches of
# different sizes, so runs on different numbers of ranks agree to round-off of the
# (single precision) network only.
set (RANKS 1)
if (TEST_RANK_END GREATER 1)
  list (APPEND RANKS ${TEST_RANK_END})
endif()
CreateCase(sdm replace sdm 0.36 "${RANKS}")
# and in shadow mode: BFB with stock, with the SDM rates on history
CreateCase(sdm_shadow shadow sdm 1.0 1)
CompareCases(sdm_shadow_vs_stock sdm_shadow 1 stock 1)
if (TEST_RANK_END GREATER 1)
  CompareCases(sdm_np1_vs_np${TEST_RANK_END} sdm 1 sdm ${TEST_RANK_END} 1e-4)
endif()
