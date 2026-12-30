# Stand-in for CUDA (test only)

The few functions of the CUDA runtime, cuBLAS, cuFFT and cuSOLVER which `src/stacked/backend_cuda.cu` uses, written
for the CPU. The backend is compiled against it as plain C++ and then runs completely on a machine without a GPU.
It is for finding mistakes and says nothing about speed. Switch it on with `-DSIRIUS_STACKED_CUDA_STANDIN=ON`
(not together with `SIRIUS_USE_CUDA`); the backend `cuda` is then this one.

What is checked, because the real thing would fail or be undefined:

- device memory has its own address ranges, closed for the host (a wrong access is a segmentation fault) and open only
  while queued work runs; directions of copies and pointers given to libraries are checked;
- work is queued and runs only when the host waits, as late as possible: host buffers which are reused too early show;
  with `CUDA_STANDIN_PROGRESS=seed` a random part of the queue is executed at random moments;
- host memory of a queued copy must not change before the copy is done, and the target of a queued copy to the host is
  filled with NaN until then; two queued eigen-value solvers must not share their work space on the host;
- shared memory and thread variables start with NaN, there is a guard behind shared memory;
- threads and blocks can run in different orders (`CUDA_STANDIN_ORDER=forward|reverse|shuffle`): a race between threads
  changes the result;
- limits of a launch: shared memory above 48 KB only after `cudaFuncSetAttribute`, at most 227 KB, 4 KB of arguments;
- `cudaGetLastError` also returns what earlier calls have left, for example "not ready" from `cudaEventQuery`;
- memory and plans are not released while work is queued, pinned memory is filled with NaN;
- results of `gemm` do not overlap with each other or with the factors; batched products have other rounding errors than
  single ones, because the library does not promise the same bits;
- leading dimensions, null pointers, sizes of work areas; work areas are overwritten with NaN;
- NaN must never reach an eigen-value solver.

Other variables: `CUDA_STANDIN_MEMORY` (size of the device in MB, default 2048), `CUDA_STANDIN_CHECK=1` (look for host
pointers in kernel arguments and descriptors), `CUDA_STANDIN_SYEV_FAIL=n` (every n-th matrix of a batched solver fails),
`CUDA_STANDIN_LAUNCH_FAIL=n` (one of n launches fails, at random: the engine then repeats the work for each crystal
alone), `CUDA_STANDIN_SYEVD_FAIL=n` (every n-th call of the solver for one matrix fails), `CUDA_STANDIN_SYEV_REFUSE=1` (the
batched solver returns an error code), `CUDA_STANDIN_SYEV_DISORDER=1` (degenerate eigen-values are in the wrong order by a
rounding error, as cuSOLVER returns them sometimes). `CUDA_STANDIN_SYEV_FAIL=2 CUDA_STANDIN_SYEVD_FAIL=1` sends half of the
matrices to the host.
