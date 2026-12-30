/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "local_operator_cufft.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace sirius {
namespace {

void
check(cufftResult status)
{
    if (status != CUFFT_SUCCESS) {
        throw std::runtime_error("Local_operator: cuFFT error " + std::to_string(status));
    }
}

void
check(cudaError_t status)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("Local_operator: ") + cudaGetErrorString(status));
    }
}

template <typename C>
__global__ void
load_pw(int ng, int nr, int const* index, int ld, C const* phi, C* buffer)
{
    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    if (ig < ng) {
        size_t band                   = blockIdx.y;
        buffer[band * nr + index[ig]] = phi[band * ld + ig];
    }
}

template <typename C, typename T>
__global__ void
multiply_veff(int nr, T const* v0, T const* v1, T const* bx, T const* by, C* up, C* dn)
{
    int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir < nr) {
        size_t j = size_t(blockIdx.y) * nr + ir;
        auto u   = up[j];
        if (dn) {
            // Spinor potential [[V+Bz, Bx-iBy], [Bx+iBy, V-Bz]].
            auto d  = dn[j];
            up[j].x = v0[ir] * u.x + bx[ir] * d.x + by[ir] * d.y;
            up[j].y = v0[ir] * u.y + bx[ir] * d.y - by[ir] * d.x;
            dn[j].x = v1[ir] * d.x + bx[ir] * u.x - by[ir] * u.y;
            dn[j].y = v1[ir] * d.y + bx[ir] * u.y + by[ir] * u.x;
        } else {
            up[j].x = v0[ir] * u.x;
            up[j].y = v0[ir] * u.y;
        }
    }
}

template <typename C, typename T>
__global__ void
unload_pw(int ng, int nr, int const* index, T const* ekin, int ld_in, C const* phi, C const* buffer, int ld_out,
          C* hphi)
{
    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    if (ig < ng) {
        size_t band = blockIdx.y;
        auto p      = phi[band * ld_in + ig];
        auto v      = buffer[band * nr + index[ig]];
        // cuFFT is unnormalized. Scale just the retained coefficients and add the kinetic term.
        T scale                    = T(1) / nr;
        hphi[band * ld_out + ig].x = scale * v.x + ekin[ig] * p.x;
        hphi[band * ld_out + ig].y = scale * v.y + ekin[ig] * p.y;
    }
}

} // namespace

template <typename T>
Hloc_cufft_plan<T>::Hloc_cufft_plan()
{
    check(cufftCreate(&plan_));
}

template <typename T>
Hloc_cufft_plan<T>::~Hloc_cufft_plan()
{
    cufftDestroy(plan_);
}

template <typename T>
std::size_t
Hloc_cufft_plan<T>::make_plan(int nx, int ny, int nz, int batch)
{
    nr_    = nx * ny * nz;
    batch_ = batch;
    // fft::Grid stores x contiguously. cuFFT lists the fastest dimension last.
    int dims[] = {nz, ny, nx};
    auto type  = std::is_same_v<T, double> ? CUFFT_Z2Z : CUFFT_C2C;
    std::size_t bytes{0};
    check(cufftSetAutoAllocation(plan_, 0));
    check(cufftMakePlanMany(plan_, 3, dims, dims, 1, nr_, dims, 1, nr_, type, batch_, &bytes));
    return bytes;
}

template <typename T>
void
Hloc_cufft_plan<T>::set_work_area(void* workspace)
{
    check(cufftSetWorkArea(plan_, workspace));
}

template <typename T>
void
Hloc_cufft_plan<T>::apply(int ng, int const* index, T const* ekin, std::array<T const*, 4> const& veff, int ld_in,
                          std::array<std::complex<T> const*, 2> const& phi, int ld_out,
                          std::array<std::complex<T>*, 2> const& hphi, std::complex<T>* buffer) const
{
    using C = std::conditional_t<std::is_same_v<T, double>, cufftDoubleComplex, cufftComplex>;
    static_assert(sizeof(C) == sizeof(std::complex<T>));
    auto transform = [&](C* buf, int direction) {
        if constexpr (std::is_same_v<T, double>) {
            check(cufftExecZ2Z(plan_, buf, buf, direction));
        } else {
            check(cufftExecC2C(plan_, buf, buf, direction));
        }
    };

    constexpr int threads = 256;
    dim3 pw_blocks((ng + threads - 1) / threads, batch_);
    dim3 grid_blocks((nr_ + threads - 1) / threads, batch_);
    int nspin     = phi[1] ? 2 : 1;
    size_t stride = size_t(nr_) * batch_;
    auto buf      = reinterpret_cast<C*>(buffer);
    check(cudaMemsetAsync(buf, 0, sizeof(C) * stride * nspin));
    for (int s = 0; s < nspin; s++) {
        auto in = reinterpret_cast<C const*>(phi[s]);
        load_pw<<<pw_blocks, threads>>>(ng, nr_, index, ld_in, in, buf + s * stride);
        check(cudaGetLastError());
        transform(buf + s * stride, CUFFT_INVERSE);
    }
    multiply_veff<<<grid_blocks, threads>>>(nr_, veff[0], veff[1], veff[2], veff[3], buf,
                                            nspin == 2 ? buf + stride : nullptr);
    check(cudaGetLastError());
    for (int s = 0; s < nspin; s++) {
        auto in  = reinterpret_cast<C const*>(phi[s]);
        auto out = reinterpret_cast<C*>(hphi[s]);
        transform(buf + s * stride, CUFFT_FORWARD);
        unload_pw<<<pw_blocks, threads>>>(ng, nr_, index, ekin, ld_in, in, buf + s * stride, ld_out, out);
        check(cudaGetLastError());
    }
}

template class Hloc_cufft_plan<double>;
#ifdef SIRIUS_USE_FP32
template class Hloc_cufft_plan<float>;
#endif

} // namespace sirius
