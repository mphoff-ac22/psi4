list(APPEND sources
  frozen_natural_orbitals.cc
  triples.cc
  ccsd.cc
  lowmemory_triples.cc
  sortintegrals.cc
  coupled_pair.cc
  mp2.cc
  blas.cc
  df_cc_residual.cc
  df_t1_transformation.cc
  df_ccsd.cc
  opdm.cc
  quadratic.cc
  diis.cc
  df_scs.cc
  fnocc.cc
  linear.cc
  )
psi4_add_module(bin fnocc sources)
if (psi4_ENABLE_PRECOMPILE_HEADERS)
    target_precompile_headers(fnocc REUSE_FROM psio)
endif()
if(NOT DEFINED PSI4_DFCCSD_ARCH_FLAGS)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang|IntelLLVM")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
      set(PSI4_DFCCSD_ARCH_FLAGS "-march=native" CACHE STRING "Target architecture flags for optimized DF-CCSD(T) kernels")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
      set(PSI4_DFCCSD_ARCH_FLAGS "-mcpu=native" CACHE STRING "Target architecture flags for optimized DF-CCSD(T) kernels")
    else()
      set(PSI4_DFCCSD_ARCH_FLAGS "" CACHE STRING "Target architecture flags for optimized DF-CCSD(T) kernels")
    endif()
  else()
    set(PSI4_DFCCSD_ARCH_FLAGS "" CACHE STRING "Target architecture flags for optimized DF-CCSD(T) kernels")
  endif()
endif()
if(PSI4_DFCCSD_ARCH_FLAGS)
  separate_arguments(_psi4_fnocc_arch_flags NATIVE_COMMAND "${PSI4_DFCCSD_ARCH_FLAGS}")
  target_compile_options(fnocc PRIVATE ${_psi4_fnocc_arch_flags})
endif()
if(DEFINED PSI4_TRIPLES_BV)
  target_compile_definitions(fnocc PRIVATE PSI4_TRIPLES_BV=${PSI4_TRIPLES_BV})
endif()
