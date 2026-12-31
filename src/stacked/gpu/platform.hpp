/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file platform.hpp
 *
 *  \brief The few things which depend on the compiler: device qualifiers and the launch of a kernel.
 *
 *  A kernel is a trivially copyable object K with
 *   - K::num_threads            threads per block;
 *   - K::State                  variables of a thread that survive a barrier;
 *   - begin(block, state)       find the work of this block, return the number of phases (same for all threads);
 *   - phase(p, tid, state, shm) what thread tid does between two barriers;
 *   - K::min_blocks             optional: so many blocks should fit into the registers of one processor.
 *  There is no other communication between threads than shared memory, so that the same source also runs as plain
 *  loops over blocks, phases and threads. This is how the kernels are tested on machines without a GPU, see
 *  apps/tests/cuda_standin.
 */

#ifndef __STACKED_GPU_PLATFORM_HPP__
#define __STACKED_GPU_PLATFORM_HPP__

#include <atomic>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <cuda_runtime.h>

#if defined(__CUDACC__)
#define STACKED_DEVICE __device__ __forceinline__
#define STACKED_CONSTEXPR __host__ __device__ constexpr
#define STACKED_UNROLL _Pragma("unroll")
#else
#define STACKED_DEVICE inline
#define STACKED_CONSTEXPR constexpr
#define STACKED_UNROLL
#endif

namespace sirius::stacked::gpu {

/// Double complex number with 16 bytes alignment (one load or store on the device).
struct alignas(16) zc
{
    double x;
    double y;
};

STACKED_DEVICE zc
operator+(zc a, zc b)
{
    return zc{a.x + b.x, a.y + b.y};
}

STACKED_DEVICE zc
operator-(zc a, zc b)
{
    return zc{a.x - b.x, a.y - b.y};
}

STACKED_DEVICE zc
operator*(zc a, zc b)
{
    return zc{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

STACKED_DEVICE zc
operator*(double a, zc b)
{
    return zc{a * b.x, a * b.y};
}

STACKED_DEVICE zc
conj(zc a)
{
    return zc{a.x, -a.y};
}

STACKED_DEVICE double
norm2(zc a)
{
    return a.x * a.x + a.y * a.y;
}

STACKED_DEVICE zc
inverse(zc a)
{
    double d = 1.0 / (a.x * a.x + a.y * a.y);
    return zc{a.x * d, -a.y * d};
}

/// c += a * b
STACKED_DEVICE void
add_mul(zc& c, zc a, zc b)
{
    c.x += a.x * b.x;
    c.x -= a.y * b.y;
    c.y += a.x * b.y;
    c.y += a.y * b.x;
}

/// True for a normal number which is not NaN or infinity.
STACKED_DEVICE bool
is_finite(double x)
{
    return x - x == 0.0;
}

/// Find the last i with prefix[i] <= block. Entries without blocks are skipped.
STACKED_DEVICE int
find_job(int const* prefix, int n, int block)
{
    int lo = 0;
    int hi = n;
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (prefix[mid] <= block) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

inline zc const*
dev(std::complex<double> const* p)
{
    return reinterpret_cast<zc const*>(p);
}

inline zc*
dev(std::complex<double>* p)
{
    return reinterpret_cast<zc*>(p);
}

#if defined(__CUDACC__)
template <typename K>
__device__ __forceinline__ void
run_phases(K const& k, zc* shm)
{
    typename K::State s;
    int np = k.begin(static_cast<int>(blockIdx.x), s);
    for (int p = 0; p < np; p++) {
        k.phase(p, static_cast<int>(threadIdx.x), s, shm);
        if (p + 1 < np) {
            __syncthreads();
        }
    }
}

template <typename K>
__global__ void
__launch_bounds__(K::num_threads) run_kernel(K const k)
{
    extern __shared__ zc shm[];
    run_phases(k, shm);
}

/// The same for kernels with min_blocks: the compiler takes no more registers than this allows.
template <typename K>
__global__ void
__launch_bounds__(K::num_threads, K::min_blocks) run_kernel_dense(K const k)
{
    extern __shared__ zc shm[];
    run_phases(k, shm);
}

template <typename K, typename = void>
struct Kernel_function
{
    static constexpr void (*value)(K const) = run_kernel<K>;
};

template <typename K>
struct Kernel_function<K, std::void_t<decltype(K::min_blocks)>>
{
    static constexpr void (*value)(K const) = run_kernel_dense<K>;
};
#endif

/// Queue a kernel in the stream. Shared memory is given in complex numbers per block.
template <typename K>
inline void
launch(cudaStream_t stream__, K const& k__, int num_blocks__, int num_shared__)
{
    static_assert(std::is_trivially_copyable<K>::value, "kernel arguments are copied as bytes");
    if (num_blocks__ <= 0) {
        return;
    }
    size_t shared_bytes = sizeof(zc) * num_shared__;
    /* a block gets more than 48 KB only if this was requested for the kernel */
    static std::atomic<size_t> allowed{48 * 1024};
    if (shared_bytes > allowed) {
#if defined(__CUDACC__)
        cudaError_t err = cudaFuncSetAttribute(Kernel_function<K>::value, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(shared_bytes));
#else
        cudaError_t err = cuda_standin::allow_shared_memory<K>(shared_bytes);
#endif
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("stacked engine: a kernel can't get its shared memory: ") +
                                     cudaGetErrorString(err));
        }
        allowed = shared_bytes;
    }
    /* forget what earlier calls have left: an event which was not ready, a failed allocation somewhere else */
    cudaGetLastError();
#if defined(__CUDACC__)
    Kernel_function<K>::value<<<num_blocks__, K::num_threads, shared_bytes, stream__>>>(k__);
#else
    cuda_standin::launch(stream__, k__, num_blocks__, shared_bytes);
#endif
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("stacked engine: launch of a kernel failed: ") + cudaGetErrorString(err));
    }
}

} // namespace sirius::stacked::gpu

#endif
