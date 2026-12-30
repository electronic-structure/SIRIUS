if(SIRIUS_USE_VCSQNM)
  find_package (Eigen3 REQUIRED NO_MODULE)
endif()
add_executable(sirius.scf sirius.scf.cpp)
target_link_libraries(sirius.scf PRIVATE sirius_cxx)
if(SIRIUS_USE_VCSQNM)
  target_link_libraries (sirius.scf PRIVATE Eigen3::Eigen)
endif()
install(TARGETS sirius.scf RUNTIME DESTINATION "${CMAKE_INSTALL_PREFIX}/bin")

# Register verification tests as well
set(SIRIUS_SCF_LABELS cpu_serial cpu_band_parallel)
if(SIRIUS_USE_CUDA OR SIRIUS_USE_ROCM)
    set(SIRIUS_SCF_LABELS ${SIRIUS_SCF_LABELS} gpu_serial gpu_band_parallel gpu_k_point_parallel)
endif()
if(SIRIUS_USE_ROCM)
    set(SIRIUS_GPU_EVP_SOLVER rocsolver)
else()
    set(SIRIUS_GPU_EVP_SOLVER cusolver)
endif()
set(SIRIUS_SCF_FLAGS_gpu_serial           --control.processing_unit=gpu --control.std_evp_solver_name=${SIRIUS_GPU_EVP_SOLVER} --control.gen_evp_solver_name=${SIRIUS_GPU_EVP_SOLVER})
# skip compilation of magma
set(SIRIUS_SCF_FLAGS_gpu_band_parallel    --control.processing_unit=gpu --control.mpi_grid_dims=2:2 --control.std_evp_solver_name=scalapack --control.gen_evp_solver_name=scalapack)
set(SIRIUS_SCF_FLAGS_gpu_k_point_parallel --control.processing_unit=gpu --control.std_evp_solver_name=${SIRIUS_GPU_EVP_SOLVER} --control.gen_evp_solver_name=${SIRIUS_GPU_EVP_SOLVER})
set(SIRIUS_SCF_FLAGS_cpu_serial           --control.processing_unit=cpu)
set(SIRIUS_SCF_FLAGS_cpu_band_parallel    --control.processing_unit=cpu --control.mpi_grid_dims=2:2 --control.std_evp_solver_name=scalapack --control.gen_evp_solver_name=scalapack)

# todo: Add OMP_NUM_THREADS + srun / mpiexec flags here too?

# Add a verification test in the directory verification/${dir} for each label; the remaining arguments are passed to sirius.scf
function(sirius_add_verification_test name dir ref_file)
    foreach(label ${SIRIUS_SCF_LABELS})
        set(full_test_name "sirius.scf_${name}_${label}")
        set(_TEST_COMMAND $<TARGET_FILE:sirius.scf> --test_against=${ref_file} ${ARGN} ${SIRIUS_SCF_FLAGS_${label}})
        if(${label} MATCHES "parallel")
            if(MPIRUN)
                string(REPLACE " " ";" _MPIRUN ${MPIRUN})
            else()
                set(_MPIRUN "")
            endif()
            set(_TEST_COMMAND ${_MPIRUN} ${CMAKE_SOURCE_DIR}/ci/mpi-ctest.sh ${_TEST_COMMAND})
        endif()
        add_test(NAME "${full_test_name}" COMMAND ${_TEST_COMMAND}
                 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}/verification/${dir}")
        set_tests_properties("${full_test_name}" PROPERTIES LABELS "integration_test ${label}")
    endforeach()
endfunction()

if(BUILD_TESTING)
    set(CTEST_OUTPUT_ON_FAILURE 1)
    file(GLOB dirs LIST_DIRECTORIES true "${CMAKE_SOURCE_DIR}/verification/test*")

    foreach(full_path ${dirs})
        get_filename_component(test_name "${full_path}" NAME)
        sirius_add_verification_test(${test_name} ${test_name} output_ref.json)
    endforeach()

    # extrapolation of wave-functions and density between molecular dynamics steps
    set(SIRIUS_MD_FLAGS --task=9 --num_md_steps=5 --dt2_over_m=0.2)
    sirius_add_verification_test(md01_wf md01 output_ref_wf.json ${SIRIUS_MD_FLAGS} --extrapolate=wf)
    sirius_add_verification_test(md01_wf_rho md01 output_ref_wf_rho.json ${SIRIUS_MD_FLAGS} --extrapolate=wf+rho)
endif()
