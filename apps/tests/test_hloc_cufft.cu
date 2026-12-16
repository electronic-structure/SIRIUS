/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "test_hloc_cufft.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

void
check(cufftResult status)
{
    if (status != CUFFT_SUCCESS) {
        throw std::runtime_error("test_hloc: cuFFT error " + std::to_string(status));
    }
}

void
check(cudaError_t status)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("test_hloc: ") + cudaGetErrorString(status));
    }
}

template <typename C>
__global__ void
load_pw(int ng, int nr, int const* index, C const* phi, C* buffer)
{
    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    if (ig < ng) {
        size_t band                   = blockIdx.y;
        buffer[band * nr + index[ig]] = phi[band * ng + ig];
    }
}

template <typename C, typename T>
__global__ void
multiply_veff(int nr, T const* veff, C* buffer)
{
    int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir < nr) {
        auto& z = buffer[size_t(blockIdx.y) * nr + ir];
        z.x *= veff[ir];
        z.y *= veff[ir];
    }
}

template <typename C, typename T>
__global__ void
unload_pw(int ng, int nr, int const* index, T const* ekin, C const* phi, C const* buffer, C* hphi)
{
    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    if (ig < ng) {
        size_t band = blockIdx.y;
        size_t j    = band * ng + ig;
        auto v      = buffer[band * nr + index[ig]];
        // cuFFT is unnormalized. Scale only the retained plane waves and add the kinetic term.
        T scale   = T(1) / nr;
        hphi[j].x = scale * v.x + ekin[ig] * phi[j].x;
        hphi[j].y = scale * v.y + ekin[ig] * phi[j].y;
    }
}

} // namespace

template <typename T>
Hloc_cufft_plan<T>::Hloc_cufft_plan(int nx, int ny, int nz, int batch)
    : nr_(nx * ny * nz)
    , batch_(batch)
{
    // fft::Grid stores x contiguously. cuFFT lists the fastest dimension last.
    int dims[] = {nz, ny, nx};
    auto type  = std::is_same_v<T, double> ? CUFFT_Z2Z : CUFFT_C2C;
    check(cufftPlanMany(&plan_, 3, dims, dims, 1, nr_, dims, 1, nr_, type, batch_));
}

template <typename T>
Hloc_cufft_plan<T>::~Hloc_cufft_plan()
{
    cufftDestroy(plan_);
}

template <typename T>
void
Hloc_cufft_plan<T>::apply(int ng, int const* index, T const* ekin, T const* veff, std::complex<T> const* phi,
                          std::complex<T>* hphi, std::complex<T>* buffer) const
{
    using C = std::conditional_t<std::is_same_v<T, double>, cufftDoubleComplex, cufftComplex>;
    static_assert(sizeof(C) == sizeof(std::complex<T>));
    auto buf       = reinterpret_cast<C*>(buffer);
    auto in        = reinterpret_cast<C const*>(phi);
    auto out       = reinterpret_cast<C*>(hphi);
    auto transform = [&](int direction) {
        if constexpr (std::is_same_v<T, double>) {
            check(cufftExecZ2Z(plan_, buf, buf, direction));
        } else {
            check(cufftExecC2C(plan_, buf, buf, direction));
        }
    };

    constexpr int threads = 256;
    dim3 pw_blocks((ng + threads - 1) / threads, batch_);
    dim3 grid_blocks((nr_ + threads - 1) / threads, batch_);
    check(cudaMemsetAsync(buf, 0, sizeof(C) * nr_ * batch_));
    load_pw<<<pw_blocks, threads>>>(ng, nr_, index, in, buf);
    check(cudaGetLastError());
    transform(CUFFT_INVERSE);
    multiply_veff<<<grid_blocks, threads>>>(nr_, veff, buf);
    check(cudaGetLastError());
    transform(CUFFT_FORWARD);
    unload_pw<<<pw_blocks, threads>>>(ng, nr_, index, ekin, in, buf, out);
    check(cudaGetLastError());
}

template class Hloc_cufft_plan<double>;
#ifdef SIRIUS_USE_FP32
template class Hloc_cufft_plan<float>;
#endif
