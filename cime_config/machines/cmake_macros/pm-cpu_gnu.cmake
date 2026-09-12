string(APPEND CONFIG_ARGS " --host=cray")
if (COMP_NAME STREQUAL gptl)
  string(APPEND CPPDEFS " -DHAVE_NANOTIME -DBIT64 -DHAVE_SLASHPROC -DHAVE_GETTIMEOFDAY")
endif()
# NCCL from the NERSC pytorch install: libtorch/FTorch-linked executables (the
# emulator components live in the cpl exe) need it at link time.
#
# NOTE ON THIS FILE'S NAME: this block arrived from the eocn/add-samudra branch,
# where it lived in gnu_pm-cpu.cmake.  Do not move it back to that spelling.
# Macros.cmake includes only ${MACH}_${COMPILER}.cmake, and cime's case_setup.py
# lists "{compiler}_{mach}.cmake" explicitly as `deprecated`, so a
# gnu_pm-cpu.cmake would be copied into the case but never included -- i.e.
# silently dead.  pm-cpu_gnu.cmake is the live path.
if (COMP_NAME MATCHES "cpl")
    string(APPEND CMAKE_EXE_LINKER_FLAGS " -L/global/common/software/nersc9/pytorch/2.8.0/lib/python3.12/site-packages/nvidia/nccl/lib ")
endif()
string(APPEND CMAKE_C_FLAGS_RELEASE " -O2 -g")
string(APPEND CMAKE_Fortran_FLAGS_RELEASE " -O2 -g")

set(MPICC "cc")
set(MPICXX "CC")
set(MPIFC "ftn")
set(SCC "gcc")
set(SCXX "g++")
set(SFC "gfortran")
