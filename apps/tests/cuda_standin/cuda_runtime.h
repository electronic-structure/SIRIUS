/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* TEST ONLY. Stand-in for a header of the CUDA toolkit, see README.md in this folder. */

#ifndef __CUDA_STANDIN_RUNTIME_H__
#define __CUDA_STANDIN_RUNTIME_H__

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define __CUDA_STANDIN__

enum cudaError_t
{
    cudaSuccess                   = 0,
    cudaErrorInvalidValue         = 1,
    cudaErrorMemoryAllocation     = 2,
    cudaErrorInvalidConfiguration = 9,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorNotReady             = 600,
    cudaErrorUnknown              = 999
};

enum cudaMemcpyKind
{
    cudaMemcpyHostToHost     = 0,
    cudaMemcpyHostToDevice   = 1,
    cudaMemcpyDeviceToHost   = 2,
    cudaMemcpyDeviceToDevice = 3
};

enum cudaDeviceAttr
{
    cudaDevAttrComputeCapabilityMajor       = 75,
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97
};

#define cudaStreamNonBlocking 0x01
#define cudaEventDefault 0x00
#define cudaEventDisableTiming 0x02

namespace cuda_standin {
struct Stream;
struct Event;
} // namespace cuda_standin

typedef cuda_standin::Stream* cudaStream_t;
typedef cuda_standin::Event* cudaEvent_t;

struct alignas(16) cuDoubleComplex
{
    double x, y;
};

inline cuDoubleComplex
make_cuDoubleComplex(double x, double y)
{
    return cuDoubleComplex{x, y};
}

typedef enum
{
    CUDA_R_64F = 1,
    CUDA_C_64F = 5
} cudaDataType;

char const* cudaGetErrorString(cudaError_t);
cudaError_t
cudaGetLastError();
cudaError_t
cudaGetDeviceCount(int*);
cudaError_t
cudaGetDevice(int*);
cudaError_t
cudaSetDevice(int);
cudaError_t
cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);
cudaError_t
cudaMemGetInfo(size_t* free, size_t* total);
cudaError_t
cudaMalloc(void**, size_t);
cudaError_t
cudaFree(void*);
cudaError_t
cudaMallocHost(void**, size_t);
cudaError_t
cudaFreeHost(void*);
cudaError_t
cudaMemcpyAsync(void* dst, void const* src, size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t
cudaMemsetAsync(void*, int, size_t, cudaStream_t);
cudaError_t
cudaStreamCreateWithFlags(cudaStream_t*, unsigned);
cudaError_t
cudaStreamCreateWithPriority(cudaStream_t*, unsigned, int);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t
cudaEventCreateWithFlags(cudaEvent_t*, unsigned);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t);
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned);
cudaError_t cudaEventQuery(cudaEvent_t);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t
cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end);

namespace cuda_standin {

/// Queue work in the stream.
void enqueue(cudaStream_t, std::function<void()>);

/// Remember and print an error; the next call that returns an error code of the runtime will show it.
void
fail(cudaError_t, std::string const&);

/// True if the range belongs to one allocation on the device.
bool
on_device(void const*, size_t);

/// Look for host addresses in an object which goes to the device.
void
scan_for_host_pointers(void const*, size_t, char const*);

/// 0 - forward, 1 - reverse, 2 - shuffle
int
thread_order();

/// True if this launch has to fail without a reason, see CUDA_STANDIN_LAUNCH_FAIL.
bool
refuse_launch();

inline void
make_order(std::vector<int>& order__, int n__, unsigned seed__)
{
    order__.resize(n__);
    std::iota(order__.begin(), order__.end(), 0);
    if (thread_order() == 1) {
        std::reverse(order__.begin(), order__.end());
    }
    if (thread_order() == 2) {
        std::shuffle(order__.begin(), order__.end(), std::mt19937(seed__));
    }
}

/// Shared memory which a block of this kernel may use; more than 48 KB must be requested.
template <typename K>
size_t&
shared_memory_limit()
{
    static size_t limit = 48 * 1024;
    return limit;
}

/// Like cudaFuncSetAttribute() with cudaFuncAttributeMaxDynamicSharedMemorySize.
template <typename K>
cudaError_t
allow_shared_memory(size_t bytes__)
{
    if (bytes__ > 227 * 1024) {
        return cudaErrorInvalidValue;
    }
    shared_memory_limit<K>() = bytes__;
    return cudaSuccess;
}

/// Run a kernel made of phases (see src/stacked/gpu/platform.hpp) as loops over blocks, phases and threads.
template <typename K>
void
launch(cudaStream_t stream__, K const& k__, int num_blocks__, size_t shared_bytes__)
{
    /* limits of H100 */
    if (num_blocks__ <= 0 || K::num_threads > 1024 || shared_bytes__ > shared_memory_limit<K>() || sizeof(K) > 4096) {
        fail(cudaErrorInvalidConfiguration, "launch of a kernel");
        return;
    }
    if (refuse_launch()) {
        return;
    }
    scan_for_host_pointers(&k__, sizeof(K), "arguments of a kernel");
    enqueue(stream__, [k__, num_blocks__, shared_bytes__]() {
        std::vector<int> block_order;
        make_order(block_order, num_blocks__, 1);
        #pragma omp parallel
        {
            size_t const guard = 512;
            size_t const size  = (shared_bytes__ + 15) / 16 * 16 + guard;
            struct alignas(16) Unit
            {
                char c[16];
            };
            std::vector<Unit> shared(size / 16);
            std::unique_ptr<typename K::State[]> state(new typename K::State[K::num_threads]);
            std::vector<int> order;
            char* const shm = shared[0].c;
            #pragma omp for schedule(dynamic, 4)
            for (int ib = 0; ib < num_blocks__; ib++) {
                std::memset(shm, 0xff, size);
                std::memset(static_cast<void*>(state.get()), 0xff, sizeof(typename K::State) * K::num_threads);
                make_order(order, K::num_threads, ib);
                int num_phases{0};
                for (int t = 0; t < K::num_threads; t++) {
                    int const n = k__.begin(block_order[ib], state[t]);
                    if (t > 0 && n != num_phases) {
                        fail(cudaErrorUnknown, "threads of a block disagree about the number of phases");
                    }
                    num_phases = n;
                }
                for (int p = 0; p < num_phases; p++) {
                    for (int t : order) {
                        k__.phase(p, t, state[t], shm);
                    }
                }
                for (size_t i = size - guard; i < size; i++) {
                    if (static_cast<unsigned char>(shm[i]) != 0xff) {
                        fail(cudaErrorUnknown, "a kernel writes behind its shared memory");
                        break;
                    }
                }
            }
        }
    });
}

} // namespace cuda_standin

/* kernels use the C names */
using std::sqrt;

#endif
