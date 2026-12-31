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

Rules: a crystal gives the same answer alone, in any batch and in any order, apart from rounding errors; energies, forces
and stresses agree with `sirius.scf` to 1e-6 at tight convergence. Rounding errors depend on the other crystals because the
eigen-solver of the device pads matrices of different size to one size (see "CUDA backend").

## Band solver

`band_solver.cpp` is a block Davidson method with the same convergence criteria and the same parameters
(`iterative_solver`) as the normal solver; it needs the same number of applications of H, so self-consistent loops
behave in the same way. `S|phi>` is never computed: `H` and `S` are written with one set of projectors, and only
`phi`, the local part of `H|phi>` and `<p|phi>` are stored.

- Problems (crystal, k-point, spin) which do not fit into the device memory wait until others are finished. The result
  does not depend on it. `Crystal_bands::device_memory()` tells what a crystal stores between two calls (wave-functions,
  parts of the projectors) and the work space for all its problems. The stream lets all active crystals share one work
  space of a quarter of the device memory. `test_stacked_bands --memory=GB` prints these numbers for an input, checks them
  against real allocations and tells how many such crystals fit.
- Errors (NaN, S-operator which is not positive definite, too few plane-waves, not enough memory for one k-point) are
  returned in `Band_request::error` and `Density_request::error` of that crystal only.
- After `diagonalize()` the wave-functions are on the device. Call `wave_functions_to_host()` before forces and
  stress, and `wave_functions_to_device()` if they were changed on the host. `update_geometry()` and then
  `set_potential()` must be called when atoms or the lattice have moved; wave-functions are kept.
- These functions have two halves: `prepare_...()`, `unpack_...()` and `finish_valence()` work on the host only and may
  run in any thread; `upload()`, `fetch_wave_functions()` and `to_device()` use the backend. The stream calls the first
  ones in the worker threads, so that the thread of the device does not compute anything.
- Projectors are not stored: the device keeps the functions of each atom type and the phase factors of each atom, and
  `make_projectors()` multiplies them for the k-points which are in work.
- Not supported: full potential, meta-GGA, the "exact" solver, `gamma_point = true` (set it to false: the results are
  the same), Hubbard correction with non-collinear magnetism.

`test_stacked_bands --input=a.json,b.json` compares with the normal code, `--scf` runs self-consistent loops alone and
in a batch, `--hard_cases` checks little memory, NaNs, dependent functions and a very small basis.

## Stream

`apps/stacked/sirius.stream` is the program (`--help` describes input and output), `stream.hpp` the queue,
`crystal.hpp` the state machine of one crystal: host stages run in worker threads, device stages in one thread.

- Physics and tolerances of the SCF loop are those of `DFT_ground_state::find()`.
- Stacks: bands are computed when a quarter of the active crystals is ready (`--min_stack`), density when all crystals
  of the last band stage are back. The device waits at most `--max_wait` seconds if host threads are idle and not at all if
  nothing else can come. Results do not depend on it. The summary prints the average stack in band problems.
- `--reserve_cores=yes` gives each device thread a core of its own and starts as many host threads less. The summary
  prints how long the device threads were ready but had no core; the option can only win this time.
- `--stacks=2` (the default) keeps two stacks in work: two device threads, each with its own backend (CUDA stream) and
  half of the device memory. A crystal stays with one of them. While the device works on one stack the thread of the other
  one prepares launches. A crystal gets the same answer with one and with two stacks
  (checked on the CPU stand-in, with `SIRIUS_STACKED_EIG_MERGE=0` to the last bit). If a crystal needs more than half of the device, no other one enters, and
  when the device is empty a single stack gets all of it for the rest of the run ("one stack after" in the summary).
- Measured on one GH200 with 72 host threads, crystals of 1 to 5 atoms, SCF, forces and stress, steady state:

  | `--max_active` | `--min_stack` | `--stacks` | crystals per hour | SM active, % |
  |---:|---:|---:|---:|---:|
  | 256 | 0.5 | 1 | 136 000 | 45 |
  | 512 | 0.25 | 1 | 161 000 | 54 |
  | 512 | 0.25 | 2 | 196 000 | 71 |
  | 512 | 0.125 | 2 | 196 000 | 72 |
  | 1024 | 0.25 | 2 | 201 000 | 74 |

  The third line has the default values. The last one needs 124 GB of host memory, the others 62 to 72 GB.
- `--open_stack=yes` (off): crystals enter and leave a stack before each step of the band solver. Band problems need 1
  to 3 steps and a few up to 20; without this option a stack makes most of its steps with a few problems and all its
  crystals wait for the last one. On a node with four GH200 a list of 16384 crystals of 1 to 5 atoms (a part of them
  with relaxation) gave 6% more crystals per hour in the steady state. Not yet measured for larger cells. It stays off
  until three crystals (of 16384) with energies more than 1e-6 Ha away from the run without it are explained. That log
  did not name them; the largest difference, 4.9e-4 Ha, is the one between the two possible ends of a relaxation of LiF.
  `gh200_node.sh` names them now. A crystal makes the same steps and gets the same answer (checked on the CPU and on the
  stand-in to the last bit). The stack keeps its work space, about a quarter of its memory, while it is not empty. After
  an error of the device the crystals of the stack are repeated one by one, as always. `gh200_node.sh` compares both
  ways with the same list.
- Free memory of the host is kept and given back only if it becomes short (three quarters of the limit). The limit is 80%
  of the memory of the NUMA nodes of the program, one crystal of 1 to 5 atoms takes 0.05 to 0.2 GB. If there are more
  crystals than memory, fewer of them are in work at once: see "host memory" in the summary.
- The memory of a crystal is known only after its setup, which takes longest for the large ones: the first known crystals
  are the small ones. How many can be started follows from the first crystals of the list without a gap and from their
  spread. Before 16 of them are known each could need 1/8 of the limit.
- Wave-functions are on the host only at the start of a crystal and for forces, stress and a new basis. With hundreds of
  k-points they are as large as everything else (7 atoms, 640 k-points and spins: 1.9 GB all the time, 1.8 GB for them), and
  crystals which were started together want them together. There is always room for a quarter of the crystals, the others
  wait on the device until memory is given back.
- Large crystals (24 to 60 atoms) have 10 to 130 k-points: one of them already fills a stack. Several must still be in work,
  because the device would wait for the host part of a single one. Estimates, not yet measured on a GPU: the device is the
  limit and not the host, two stacks help if only 4 to 16 crystals fit, and one crystal takes about 5 to 20 GB on the
  host and 1 to 18 GB on the device.
  Cores without work help with the host part of large crystals: one thread for each 100000 points of the fine grid, at most
  16, and one core is left for each device thread. Small crystals always have one thread. `--omp_threads=1` switches this
  off, results then have the same bits in each run; the summary prints the threads by the number of atoms.
- The summary splits the time of the device thread: "idle" means that no crystal was ready (more host threads or more
  active crystals help), "waiting for the device" that the device is the limit, "own work" is lost for both.
- Relaxation: BFGS with a Hessian from springs or from `relax_hint` of the input. Steps keep the symmetry of the start.
  The basis is renewed after a strain of 10%, and at every new cell after the crystal was relaxed once. The last point
  always has the basis, symmetry and k-points of a new calculation. The SCF loops have the tolerances of the input at each
  geometry and start from the last potential and wave-functions, as in `sirius.scf`.
  `next_shell` in the result is the isotropic strain which brings the next shell of G+k into the sphere (`outside`,
  expansion) or takes the last one out (`inside`, compression): if one is small, a relaxation of the same crystal can also
  end on the other side of this shell, with the energy of the other basis.
- The entry `relax_start` of the input makes these loops shorter, everything is off by default: `loose_scf` (tolerances
  follow the forces far from the minimum), `move_density` (the density of atoms moves with them), `extrapolate_density`,
  `mixer_history`, and `saved_density` (LDA/GGA pseudopotential calculations by the normal code start in the last basis
  from the relaxed density).
- A `relax_hint` is not used for metals with more than 0.2 1/bohr between k-points (their energy is not smooth, the
  curvature of a model tells nothing), and it is replaced by springs if the curvature along the first step differs by
  more than a factor of 2.5. `"always": true` inside the hint switches these checks off. The result has `relax_hint`
  ("used", "not used: ...", "dropped ...") and `relax_hint_ratio`, the measured curvature divided by the one of the hint.
- LAPW, meta-GGA and other cases which the band solver refuses are computed by the normal code in a worker
  (`"engine": "single"` and `"engine_reason"` in the result).
- `iterative_solver.residual_tolerance` (default 1e-6) limits the accuracy of forces, here and in `sirius.scf`: errors up
  to 2e-6 Ha/bohr were seen however small `density_tol` is. Use 1e-8 if forces must be better; it costs about 10-20%
  more applications of H. With `loose_scf` a relaxation uses a small value always.

Checks: `apps/stacked/check_stream.py --help`.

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
    SIRIUS_STACKED_PROFILE=1 ./test_stacked_backend --no_tests --bench --crystals=32
    ./test_stacked_backend --no_tests --scan

The third line adds the time of each kernel, the last one compares the versions of the matrix product and of the
transforms for many sizes.

The complete program needs SIRIUS with `-DSIRIUS_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DSIRIUS_USE_FP32=OFF`, target
`sirius.stream`; SpFFT and SPLA must have been built with CUDA, but the engine does not use them on the device.

`apps/stacked/gh200_first_run.sh` does all of this on a machine with a GPU: test, benchmark, comparison with the CPU and
the stream with a long list of crystals and several values of `--max_active`, `--min_stack` and `--stacks`.
It writes one log file (`--help`).

At the end `sirius.stream` prints a table for start, steady state and end of the run. The start lasts until two times
as many crystals are finished as were in work at once, the end begins when there is nothing left to replace finished crystals.
Only the steady state tells the speed for a long list. The table also says why the device had no work.

The table before it has the time on the device for each kind of call (from CUDA events, `SIRIUS_STACKED_TIMES=0` switches them
off). `between` is the time without any call in the queue. Two stacks share the device: a call takes longer then, and what one
kind of call costs is only seen with `--stacks=1`.

In a step of the band solver each k-point has another number of new bands, so there are many matrices, but few of the same
size. cuSOLVER needs matrices of one size, and a batch of 16 takes hardly longer than one of 4 (n = 800 on a GH200: 65 and
40 ms). Therefore neighbours are padded to one size and solved together where measured times (`eig_time()`) say that this is
faster. A crystal then has other rounding errors in another stack, and degenerate levels can get other eigen-vectors.
`SIRIUS_STACKED_EIG_MERGE=0` switches this off. The summary of `sirius.stream` lists the batches.

The eigen-solver and `potrf` make many small launches, one after the other. If another stack has large kernels in the queue,
each of these launches may have to wait. `SIRIUS_STACKED_PRIORITY=1` gives them a CUDA stream of high priority; if it helps
is not known yet, the comparison of versions (`--scan`) measures it.

Our kernel for matrix products uses the ordinary units for double precision (34 TFlop/s on H100). Batched calls of cuBLAS
reach 43 to 56 TFlop/s, so they must use the tensor cores (67 TFlop/s), but they want products of one shape: the k-points
have different numbers of plane waves, and the last digits then depend on the batch. `SIRIUS_STACKED_GEMM_TILE=tensor64x64`
selects a kernel of our own with tensor cores (`gpu/tensor.hpp`) for products of any shape in one launch; a result does not
depend on the other products. It has other rounding errors than the default kernel. The backend compares both kernels at the
start and refuses to work if the new one is wrong; the test does the same with many more shapes. It is off until its speed
has been measured: see the comparison of versions (`--scan`) and the line `tensor cores` in the tables of `gh200_large.sh`.

cuSOLVER does not converge for some matrices of crystals with high symmetry. Such a matrix is solved again alone with
`Xsyevd`, with its rows and columns in reversed order (in the same order 49 of 134 matrices failed again; eight of
them were tried in reversed order, all were solved), and, if this fails too, with LAPACK on the host (`heevd_host`; the test without SIRIUS has its own solver for this).
Nothing is wrong with the result then; the line `EIGEN-SOLVER` of `sirius.stream` has the numbers. With
`SIRIUS_STACKED_DUMP=folder` up to 10 of these matrices are saved.

`apps/stacked/gh200_stress.sh` looks for rare failures: large stacks again and again for 3 minutes, all results are compared.
If the host can not solve an eigen-value problem of the subspace either, the message of the crystal tells the method,
the size, the batch, what is not finite, and what happens if the matrix is solved again alone, in the same stack and on
the host. With `SIRIUS_STACKED_DUMP=folder` this matrix is saved, too; `test_stacked_backend --no_tests --matrix=FILE`
repeats it. The bands of such a crystal are computed once more alone; this is counted, printed and written into its
result (`repeated`).

`apps/stacked/gh200_compare.sh` compares the speed with `sirius.scf` on the same GPU, host cores and list of crystals: 1
process, and 4, 8, 16 and 32 processes which share the GPU through NVIDIA MPS. For each of them it takes the fastest of
several settings. The log has the crystals per hour, the use of the GPU and the largest differences of the results.
`sirius.scf` relaxes a cell with the plane waves of the first cell; the script starts it again until the cell does not
change, otherwise the volumes differ by some percent.
