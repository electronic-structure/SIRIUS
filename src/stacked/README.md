# Stacked engine

Solves many small crystals together. Bands, k-points and crystals are packed into the same device calls.

- `backend.hpp`: the batched kernels. `cpu` is the reference and also a fast engine for many-core CPUs; `cuda` runs
  on GPUs.
- `crystal_bands.hpp`: band problem of one crystal on the device, and the block Davidson solver and valence density
  that advance all crystals together.
- Everything else of an SCF step (potential, XC, PAW, augmentation, symmetry, mixing) runs on the host, one crystal
  per thread, with the normal SIRIUS classes on serial CPU contexts.
- `stream`: takes crystals from a queue, admits as many as fit into the device memory, relaxes them, lets finished
  ones leave and new ones enter. A failing crystal is reported and removed; the others never notice.

Rules: a crystal gives the same answer alone, in any batch and in any order; energies, forces and stresses agree with
`sirius.scf` to 1e-6 at tight convergence.

## Band solver

`band_solver.cpp` is a block Davidson method with the same convergence criteria and the same parameters
(`iterative_solver`) as the normal solver; it needs the same number of applications of H, so self-consistent loops
behave in the same way. `S|phi>` is never computed: `H` and `S` are written with one set of projectors, and only
`phi`, the local part of `H|phi>` and `<p|phi>` are stored.

- Problems (crystal, k-point, spin) which do not fit into the device memory wait until others are finished. The result
  does not depend on it. `Crystal_bands::device_bytes()` is what a crystal needs if nothing has to wait.
- Errors (NaN, S-operator which is not positive definite, too few plane-waves, not enough memory for one k-point) are
  returned in `Band_request::error` and `Density_request::error` of that crystal only.
- After `diagonalize()` the wave-functions are on the device. Call `wave_functions_to_host()` before forces and
  stress, and `wave_functions_to_device()` if they were changed on the host. `update_geometry()` and then
  `set_potential()` must be called when atoms or the lattice have moved; wave-functions are kept.
- Not supported: full potential, meta-GGA, the "exact" solver, `gamma_point = true` (set it to false: the results are
  the same), Hubbard correction with non-collinear magnetism.

`test_stacked_bands --input=a.json,b.json` compares with the normal code, `--scf` runs self-consistent loops alone and
in a batch, `--hard_cases` checks little memory, NaNs, dependent functions and a very small basis.

## CUDA backend

`backend_cuda.cu` with the kernels in `gpu/` needs only cudart, cuBLAS, cuFFT and cuSOLVER. The settings
(environment variables `SIRIUS_STACKED_*`) are described in `backend_cuda.hpp`.

Without a GPU, `-DSIRIUS_STACKED_CUDA_STANDIN=ON` builds the same source as plain C++ on top of
`apps/tests/cuda_standin`. It is for finding mistakes only and says nothing about speed.

`test_stacked_backend --backend=cuda` checks the backend, `--bench` prints timings of job lists of crystals with about
10 atoms. The program can be built on the GPU machine without the rest of SIRIUS:

    nvcc -O3 -std=c++17 -arch=sm_90 -DSTACKED_STANDALONE -I src src/stacked/backend_cuda.cu \
         apps/tests/test_stacked_backend.cpp src/core/cmd_args.cpp -lcublas -lcufft -lcusolver -o test_stacked_backend
    ./test_stacked_backend --bench
    SIRIUS_STACKED_FFT=cufft SIRIUS_STACKED_GEMM=cublas ./test_stacked_backend --no_tests --bench
