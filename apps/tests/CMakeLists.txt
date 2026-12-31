set(_tests "test_hdf5;test_mpi_allgather;test_mpi_bcast;test_mpi_allreduce;test_mpi_alltoall;\
read_atom;test_mdarray;test_hloc;test_vector_calculus;test_gvec_distr;test_pstdout;test_wf_write;\
test_mpi_grid;test_enu;test_eigen;test_gemm;test_wf_inner;test_memop;test_gvec_send_recv;\
test_mem_pool;test_mem_alloc;test_examples;test_mpi_p2p_cyclic;test_pw_sph_exp;test_mpi_p2p;\
test_wf_ortho;test_mixer;test_davidson;test_lapw_xc;test_phase;test_fp;test_pppw_xc;\
test_atomic_orbital_index;test_sym;test_blacs;test_reduce;test_mpi_comm_split;test_wf_trans;\
test_wf_fft;test_potrf;test_lr_solver;test_radial_solver;test_radial_dirac;test_radial_schroed;test_iter_gvec;\
test_max_mem;test_alm_copy;test_radial_solver_v2;test_bspline;test_stacked_backend;test_stacked_bands;test_xc_pbe;test_symmetric_sums;\
test_compact_mixer")

foreach(_test ${_tests})
  add_executable(${_test} ${_test}.cpp)
  target_link_libraries(${_test} PRIVATE sirius_cxx)
  install(TARGETS ${_test} RUNTIME DESTINATION "${CMAKE_INSTALL_PREFIX}/bin")
endforeach()

add_test(NAME "test_eigen" COMMAND "test_eigen")
add_test(NAME "test_xc_pbe" COMMAND "test_xc_pbe")
# cubic with PAW, antiferromagnetic with 12 operations, trigonal
foreach(_t test04 test25 test27)
  add_test(NAME "test_symmetric_sums_${_t}" COMMAND "test_symmetric_sums"
           WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/verification/${_t}")
endforeach()
# PAW without and with magnetization, two spins with one PAW type, ultrasoft
foreach(_t test04 test03 test29 test25)
  add_test(NAME "test_compact_mixer_${_t}" COMMAND "test_compact_mixer"
           WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/verification/${_t}")
endforeach()
add_test(NAME "test_stacked_backend_cpu" COMMAND "test_stacked_backend" "--backend=cpu")
if(SIRIUS_USE_CUDA)
  add_test(NAME "test_stacked_backend_cuda" COMMAND "test_stacked_backend" "--backend=cuda")
endif()
if(SIRIUS_STACKED_CUDA_STANDIN)
  # the same program on the CPU stand-in for CUDA: orders of threads, library paths, failures, little memory
  set(_check "SIRIUS_STACKED_CHECK=1;CUDA_STANDIN_CHECK=1;CUDA_STANDIN_MEMORY=1024;OMP_NUM_THREADS=1")
  set(_variant_default "")
  set(_variant_reverse "CUDA_STANDIN_ORDER=reverse")
  set(_variant_shuffle "CUDA_STANDIN_ORDER=shuffle")
  # the device goes on at random moments: work which does not wait for its input is found
  set(_variant_progress "CUDA_STANDIN_PROGRESS=3;SIRIUS_STACKED_GEMM_LARGE=1;SIRIUS_STACKED_GEMM_STREAMS=3")
  set(_variant_libraries "SIRIUS_STACKED_FFT=cufft;SIRIUS_STACKED_GEMM=cublas;SIRIUS_STACKED_EIG=single")
  set(_variant_eig_not_merged "SIRIUS_STACKED_EIG_MERGE=0")
  set(_variant_priority "SIRIUS_STACKED_PRIORITY=1;CUDA_STANDIN_PROGRESS=3")
  set(_variant_eig_fails "CUDA_STANDIN_SYEV_FAIL=2")
  set(_variant_eig_fails_twice "CUDA_STANDIN_SYEV_FAIL=2;CUDA_STANDIN_SYEVD_FAIL=1")
  set(_variant_eig_refuses "CUDA_STANDIN_SYEV_REFUSE=1")
  set(_variant_eig_disorder "CUDA_STANDIN_SYEV_DISORDER=1")
  set(_variant_little_memory
      "SIRIUS_STACKED_FFT_CHUNK=1;SIRIUS_STACKED_GPU_MEMORY=160;SIRIUS_STACKED_GPU_WORK=30")
  set(_variant_other_kernels "SIRIUS_STACKED_FFT=lines;SIRIUS_STACKED_GEMM_LARGE=1;SIRIUS_STACKED_GEMM_TILE=64x64x32")
  set(_variant_tensor "SIRIUS_STACKED_GEMM_TILE=tensor64x64;CUDA_STANDIN_ORDER=shuffle")
  set(_variant_tensor_little_memory
      "SIRIUS_STACKED_GEMM_TILE=tensor64x32;SIRIUS_STACKED_GPU_MEMORY=160;SIRIUS_STACKED_GPU_WORK=30")
  set(_variant_general_planes "SIRIUS_STACKED_FFT=planes_general")
  foreach(_v default reverse shuffle progress other_kernels general_planes libraries eig_not_merged priority
             eig_fails eig_fails_twice eig_refuses eig_disorder little_memory tensor tensor_little_memory)
    add_test(NAME "test_stacked_backend_standin_${_v}" COMMAND "test_stacked_backend" "--backend=cuda")
    set_tests_properties("test_stacked_backend_standin_${_v}" PROPERTIES ENVIRONMENT "${_check};${_variant_${_v}}")
  endforeach()
endif()

if(SIRIUS_CREATE_FORTRAN_BINDINGS)
  add_executable(test_fortran_api test_fortran_api.f90)
  target_link_libraries(test_fortran_api PRIVATE sirius MPI::MPI_Fortran)
  install(TARGETS test_fortran_api RUNTIME DESTINATION "${CMAKE_INSTALL_PREFIX}/bin")

  add_executable(test_srvo3_pwpp test_srvo3_pwpp.f90)
  target_link_libraries(test_srvo3_pwpp PRIVATE sirius MPI::MPI_Fortran)
  install(TARGETS test_srvo3_pwpp RUNTIME DESTINATION "${CMAKE_INSTALL_PREFIX}/bin")
endif(SIRIUS_CREATE_FORTRAN_BINDINGS)
