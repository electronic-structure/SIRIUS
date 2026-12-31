/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file backend_cuda.hpp
 *
 *  \brief Factory of the CUDA backend of the stacked engine.
 */

#ifndef __STACKED_BACKEND_CUDA_HPP__
#define __STACKED_BACKEND_CUDA_HPP__

#include <memory>
#include "stacked/backend.hpp"

namespace sirius::stacked {

/// True if there is a device which can be used.
bool
have_cuda_device() noexcept;

/// Create the CUDA backend on the current device. Throws std::runtime_error if there is no usable device.
/** Needs only the CUDA toolkit libraries; the GPU state of src/core/acc is not used. One device memory block is
 *  reserved at once. Several backends can work on the same device from different threads, each of them has its own CUDA
 *  stream; share__ is the part of the memory for this one. Environment variables:
 *
 *  - SIRIUS_STACKED_GPU_MEMORY: size of the reserved blocks of all backends in MB (default: 85% of the free memory);
 *  - SIRIUS_STACKED_GPU_WORK: part of it which is kept for the work space of the kernels in MB (default: a quarter,
 *    but not more than 4096); everything else is available for allocate();
 *  - SIRIUS_STACKED_FFT_CHUNK: size of the FFT buffers filled by one set of launches in MB (default: 2048);
 *  - SIRIUS_STACKED_FFT: native (default: whole planes in shared memory if they fit), planes, lines, cufft or
 *    planes_general (planes without the short kernels of gpu/fft_plane.hpp, for comparison: the same operations, the
 *    last digits can differ);
 *  - SIRIUS_STACKED_FFT_ROWS: distance of the rows of a plane in shared memory: 1 - odd (default), 2 or 4 - this number
 *    modulo 8. Then 2 or 4 threads want the same bank at once, for a measurement of what the shared memory costs;
 *  - SIRIUS_STACKED_GEMM: auto (default: our kernel for small products, cuBLAS one by one for large ones), native,
 *    cublas or cublas_batched (the results may then depend on the other jobs in the same call);
 *  - SIRIUS_STACKED_GEMM_LARGE: from how many million operations on a product is large (default: 100, with tensor cores
 *    400);
 *  - SIRIUS_STACKED_GEMM_STREAMS: number of CUDA streams for the large products of one call (default: 4);
 *  - SIRIUS_STACKED_GEMM_TILE: tile of the result and terms of the sum per step in our kernel: 32x32x32 (default),
 *    64x32x32, 64x64x32, 64x64x32r8, 64x64x16, 32x32x64 or 32x32x32simple (elements in the plain order, for comparison:
 *    the same results, but the banks of the shared memory are in the way). tensor64x64 or tensor64x32 - the kernel with
 *    tensor cores of gpu/tensor.hpp, for devices of compute capability 8.0 and newer;
 *  - SIRIUS_STACKED_EIG: auto (default: by size, batched from 33 to 1536), jacobi, batched or single;
 *  - SIRIUS_STACKED_EIG_MERGE: 1 (default) - matrices of different size are padded to one size and solved together if
 *    this is faster. The last digits of a result then depend on the other matrices in the same call. 0 - only matrices
 *    which have nearly the same size, as before;
 *  - SIRIUS_STACKED_PRIORITY: 1 - the eigen-solver and potrf, which make many small launches one after the other, use a
 *    CUDA stream of high priority. Their kernels then go before the large ones of the other stacks. Default: 0;
 *  - SIRIUS_STACKED_CHECK: 1 - check that all pointers belong to live allocations and fill new memory with NaN;
 *  - SIRIUS_STACKED_TIMES: 0 - do not measure the time of each kind of calls on the device (Backend_stats::work), which
 *    needs two events for each call;
 *  - SIRIUS_STACKED_PROFILE: 1 - print the time of each kernel at the end. The device is emptied before and after each
 *    launch, the program gets slower.
 */
std::unique_ptr<Backend>
make_backend_cuda(double share__ = 1);

} // namespace sirius::stacked

#endif
