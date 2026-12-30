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
 *  reserved at once. Environment variables:
 *
 *  - SIRIUS_STACKED_GPU_MEMORY: size of the reserved block in MB (default: 85% of the free memory);
 *  - SIRIUS_STACKED_GPU_WORK: part of it which is kept for the work space of the kernels in MB (default: a quarter,
 *    but not more than 4096); everything else is available for allocate();
 *  - SIRIUS_STACKED_FFT_CHUNK: size of the FFT buffers filled by one set of launches in MB (default: 2048);
 *  - SIRIUS_STACKED_FFT: native (default) or cufft;
 *  - SIRIUS_STACKED_GEMM: auto (default: cuBLAS only for single large products), native or cublas;
 *  - SIRIUS_STACKED_EIG: auto (default), jacobi, batched or single;
 *  - SIRIUS_STACKED_CHECK: 1 - check that all pointers belong to live allocations and fill new memory with NaN.
 */
std::unique_ptr<Backend>
make_backend_cuda();

} // namespace sirius::stacked

#endif
