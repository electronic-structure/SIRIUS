/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file local_operator.cu
 *
 *  \brief GPU kernels and API for application of the local operator.
 */

#include "core/acc/acc_common.hpp"
#include "core/acc/acc_runtime.hpp"

using namespace sirius;
using namespace sirius::acc;

template <typename T>
__global__ void
add_to_hphi_pw_gpu_kernel(int num_gvec__, gpu_complex_type<T> const* vphi__, gpu_complex_type<T>* hphi__)
{
    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    if (ig < num_gvec__) {
        hphi__[ig] = add_accNumbers(hphi__[ig], vphi__[ig]);
    }
}

template <typename T>
__global__ void
add_to_hphi_pw_gpu_kernel(int num_gvec__, T const* pw_ekin__, gpu_complex_type<T> const* phi__,
        gpu_complex_type<T> const* vphi__, gpu_complex_type<T>* hphi__)
{
    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    if (ig < num_gvec__) {
        auto z1    = add_accNumbers(vphi__[ig], mul_accNumbers(pw_ekin__[ig], phi__[ig]));
        hphi__[ig] = add_accNumbers(hphi__[ig], z1);
    }
}

template <typename T>
__global__ void
add_to_hphi_lapw_gpu_kernel(int num_gvec__, gpu_complex_type<T>* const p__, T const* gkvec_cart__,
        gpu_complex_type<T>* hphi__)
{
    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    if (ig < num_gvec__) {
        /* hphi[ig] = hphi[ig] + 1/2 p_{x,y,z}[ig] * G_{x,y,z}[ig] */
        hphi__[ig] = add_accNumbers(hphi__[ig], mul_accNumbers(0.5 * gkvec_cart__[ig], p__[ig]));
    }
}

template <typename T>
__global__ void
grad_phi_lapw_gpu_kernel(int num_gvec__, gpu_complex_type<T>* const phi__, T const* gkvec_cart__,
        gpu_complex_type<T>* p__)
{
    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    if (ig < num_gvec__) {
        p__[ig] = mul_accNumbers(gkvec_cart__[ig], phi__[ig]);
    }
}

template <typename T>
__global__ void
mul_by_veff_real_real_gpu_kernel(int nr__, T const* in__,T const* veff__, T* out__)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < nr__) {
        out__[i] = in__[i] * veff__[i];
    }
}

template <typename T>
__global__ void
mul_by_veff_complex_real_gpu_kernel(int nr__, gpu_complex_type<T> const* in__, T const* veff__,
        gpu_complex_type<T>* out__)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < nr__) {
        out__[i] = mul_accNumbers(veff__[i], in__[i]);
    }
}

template <typename T>
__global__ void
mul_by_veff_complex_complex_gpu_kernel(int nr__, gpu_complex_type<T> const* in__, T pref__, T const* vx__,
        T const* vy__, gpu_complex_type<T>* out__)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < nr__) {
        out__[i] = mul_accNumbers(in__[i], make_accComplex(vx__[i], pref__ * vy__[i]));
    }
}

/// Apply the 2x2 effective potential to a spinor wave-function in real space.
/** On input phi_u and phi_d hold the spinor components, on output they hold
 *    hphi_u = (V + Bz) phi_u + (Bx - iBy) phi_d
 *    hphi_d = (Bx + iBy) phi_u + (V - Bz) phi_d */
template <typename T>
__global__ void
apply_veff_noncollinear_gpu_kernel(int nr__, T const* v_uu__, T const* v_dd__, T const* bx__, T const* by__,
        gpu_complex_type<T>* phi_u__, gpu_complex_type<T>* phi_d__)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < nr__) {
        auto pu = phi_u__[i];
        auto pd = phi_d__[i];
        phi_u__[i] = add_accNumbers(mul_accNumbers(v_uu__[i], pu),
                                    mul_accNumbers(pd, make_accComplex(bx__[i], -by__[i])));
        phi_d__[i] = add_accNumbers(mul_accNumbers(v_dd__[i], pd),
                                    mul_accNumbers(pu, make_accComplex(bx__[i], by__[i])));
    }
}

/// Apply the effective and the kinetic potential to a wave-function in real space.
/** On input phi(r) and tphi(r) hold the wave-function and its kinetic energy transform (T phi)(r), on output they hold
 *    phi  = 1/2 v_tau phi
 *    tphi = veff phi + 1/2 v_tau (T phi)
 *  The number of components is 1 for real and 2 for complex wave-functions. */
template <typename T>
__global__ void
apply_veff_vtau_gpu_kernel(int nr__, int num_components__, T const* veff__, T const* vtau__, T* phi__, T* tphi__)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < nr__) {
        T v = T(0.5) * vtau__[i];
        for (int c = 0; c < num_components__; c++) {
            int j     = num_components__ * i + c;
            T p       = phi__[j];
            phi__[j]  = v * p;
            tphi__[j] = veff__[i] * p + v * tphi__[j];
        }
    }
}

/// Add kinetic energy and contributions of the effective and the kinetic potential to hphi.
/** hphi[ig] += pw_ekin[ig] * (phi[ig] + vtau_phi[ig]) + vphi[ig] */
template <typename T>
__global__ void
add_to_hphi_vtau_pw_gpu_kernel(int num_gvec__, T const* pw_ekin__, gpu_complex_type<T> const* phi__,
        gpu_complex_type<T> const* vtau_phi__, gpu_complex_type<T> const* vphi__, gpu_complex_type<T>* hphi__)
{
    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    if (ig < num_gvec__) {
        auto z     = mul_accNumbers(pw_ekin__[ig], add_accNumbers(phi__[ig], vtau_phi__[ig]));
        hphi__[ig] = add_accNumbers(hphi__[ig], add_accNumbers(vphi__[ig], z));
    }
}

/// Compute a Cartesian component of the gradient: grad_phi[ig] = i * (G+k)_x[ig] * phi[ig].
template <typename T>
__global__ void
grad_phi_pw_gpu_kernel(int num_gvec__, gpu_complex_type<T> const* phi__, T const* gkvec_cart__,
        gpu_complex_type<T>* grad_phi__)
{
    int ig = blockIdx.x * blockDim.x + threadIdx.x;
    if (ig < num_gvec__) {
        grad_phi__[ig] = make_accComplex(-gkvec_cart__[ig] * phi__[ig].y, gkvec_cart__[ig] * phi__[ig].x);
    }
}

/// Update the hphi wave functions.
/** The following operation is performed:
 *    hphi[ig] += (alpha *  pw_ekin[ig] * phi[ig] + vphi[ig])
 */
extern "C" {

void
add_to_hphi_pw_gpu_float(int num_gvec__, int add_ekin__, float const* pw_ekin__, gpu_complex_type<float> const* phi__,
    gpu_complex_type<float> const* vphi__, gpu_complex_type<float>* hphi__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(num_gvec__, grid_t.x));

    if (add_ekin__) {
        accLaunchKernel((add_to_hphi_pw_gpu_kernel<float>), dim3(grid_b), dim3(grid_t), 0, 0,
                num_gvec__, pw_ekin__, phi__, vphi__, hphi__);
    } else {
        accLaunchKernel((add_to_hphi_pw_gpu_kernel<float>), dim3(grid_b), dim3(grid_t), 0, 0,
                num_gvec__, vphi__, hphi__);
    }
}

void
add_to_hphi_pw_gpu_double(int num_gvec__, int add_ekin__, double const* pw_ekin__, gpu_complex_type<double> const* phi__,
    gpu_complex_type<double> const* vphi__, gpu_complex_type<double>* hphi__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(num_gvec__, grid_t.x));

    if (add_ekin__) {
        accLaunchKernel((add_to_hphi_pw_gpu_kernel<double>), dim3(grid_b), dim3(grid_t), 0, 0,
                num_gvec__, pw_ekin__, phi__, vphi__, hphi__);
    } else {
        accLaunchKernel((add_to_hphi_pw_gpu_kernel<double>), dim3(grid_b), dim3(grid_t), 0, 0,
                num_gvec__, vphi__, hphi__);
    }
}

void
add_to_hphi_lapw_gpu_float(int num_gvec__, gpu_complex_type<float>* const p__, float const* gkvec_cart__,
        gpu_complex_type<float>* hphi__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(num_gvec__, grid_t.x));

    accLaunchKernel((add_to_hphi_lapw_gpu_kernel<float>), dim3(grid_b), dim3(grid_t), 0, 0,
            num_gvec__, p__, gkvec_cart__, hphi__);
}

void
grad_phi_lapw_gpu_float(int num_gvec__, gpu_complex_type<float>* const p__, float const* gkvec_cart__,
        gpu_complex_type<float>* hphi__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(num_gvec__, grid_t.x));

    accLaunchKernel((grad_phi_lapw_gpu_kernel<float>), dim3(grid_b), dim3(grid_t), 0, 0,
            num_gvec__, p__, gkvec_cart__, hphi__);
}

void
add_to_hphi_lapw_gpu_double(int num_gvec__, gpu_complex_type<double>* const p__, double const* gkvec_cart__,
        gpu_complex_type<double>* hphi__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(num_gvec__, grid_t.x));

    accLaunchKernel((add_to_hphi_lapw_gpu_kernel<double>), dim3(grid_b), dim3(grid_t), 0, 0,
            num_gvec__, p__, gkvec_cart__, hphi__);
}

void
grad_phi_lapw_gpu_double(int num_gvec__, gpu_complex_type<double>* const p__, double const* gkvec_cart__,
        gpu_complex_type<double>* hphi__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(num_gvec__, grid_t.x));

    accLaunchKernel((grad_phi_lapw_gpu_kernel<double>), dim3(grid_b), dim3(grid_t), 0, 0,
            num_gvec__, p__, gkvec_cart__, hphi__);
}

void
mul_by_veff_real_real_gpu_float(int nr__, float const* in__, float const* veff__, float* out__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(nr__, grid_t.x));

    accLaunchKernel((mul_by_veff_real_real_gpu_kernel<float>), dim3(grid_b), dim3(grid_t), 0, 0,
            nr__, in__, veff__, out__);
}

void
mul_by_veff_real_real_gpu_double(int nr__, double const* in__, double const* veff__, double* out__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(nr__, grid_t.x));

    accLaunchKernel((mul_by_veff_real_real_gpu_kernel<double>), dim3(grid_b), dim3(grid_t), 0, 0,
            nr__, in__, veff__, out__);
}

void
mul_by_veff_complex_real_gpu_float(int nr__, gpu_complex_type<float> const* in__, float const* veff__,
        gpu_complex_type<float>* out__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(nr__, grid_t.x));

    accLaunchKernel((mul_by_veff_complex_real_gpu_kernel<float>), dim3(grid_b), dim3(grid_t), 0, 0,
            nr__, in__, veff__, out__);
}

void
mul_by_veff_complex_real_gpu_double(int nr__, gpu_complex_type<double> const* in__, double const* veff__,
        gpu_complex_type<double>* out__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(nr__, grid_t.x));

    accLaunchKernel((mul_by_veff_complex_real_gpu_kernel<double>), dim3(grid_b), dim3(grid_t), 0, 0,
            nr__, in__, veff__, out__);
}

void
mul_by_veff_complex_complex_gpu_float(int nr__, gpu_complex_type<float> const* in__, float pref__,
    float const* vx__, float const* vy__, gpu_complex_type<float>* out__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(nr__, grid_t.x));

    accLaunchKernel((mul_by_veff_complex_complex_gpu_kernel<float>), dim3(grid_b), dim3(grid_t), 0, 0,
            nr__, in__, pref__, vx__, vy__, out__);
}

void
mul_by_veff_complex_complex_gpu_double(int nr__, gpu_complex_type<double> const* in__, double pref__,
    double const* vx__, double const* vy__, gpu_complex_type<double>* out__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(nr__, grid_t.x));

    accLaunchKernel((mul_by_veff_complex_complex_gpu_kernel<double>), dim3(grid_b), dim3(grid_t), 0, 0,
            nr__, in__, pref__, vx__, vy__, out__);
}

void
apply_veff_noncollinear_gpu_float(int nr__, float const* v_uu__, float const* v_dd__, float const* bx__,
        float const* by__, gpu_complex_type<float>* phi_u__, gpu_complex_type<float>* phi_d__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(nr__, grid_t.x));

    accLaunchKernel((apply_veff_noncollinear_gpu_kernel<float>), dim3(grid_b), dim3(grid_t), 0, 0,
            nr__, v_uu__, v_dd__, bx__, by__, phi_u__, phi_d__);
}

void
apply_veff_noncollinear_gpu_double(int nr__, double const* v_uu__, double const* v_dd__, double const* bx__,
        double const* by__, gpu_complex_type<double>* phi_u__, gpu_complex_type<double>* phi_d__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(nr__, grid_t.x));

    accLaunchKernel((apply_veff_noncollinear_gpu_kernel<double>), dim3(grid_b), dim3(grid_t), 0, 0,
            nr__, v_uu__, v_dd__, bx__, by__, phi_u__, phi_d__);
}

void
apply_veff_vtau_gpu_float(int nr__, int num_components__, float const* veff__, float const* vtau__, float* phi__, float* tphi__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(nr__, grid_t.x));

    accLaunchKernel((apply_veff_vtau_gpu_kernel<float>), dim3(grid_b), dim3(grid_t), 0, 0,
            nr__, num_components__, veff__, vtau__, phi__, tphi__);
}

void
add_to_hphi_vtau_pw_gpu_float(int num_gvec__, float const* pw_ekin__, gpu_complex_type<float> const* phi__,
        gpu_complex_type<float> const* vtau_phi__, gpu_complex_type<float> const* vphi__, gpu_complex_type<float>* hphi__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(num_gvec__, grid_t.x));

    accLaunchKernel((add_to_hphi_vtau_pw_gpu_kernel<float>), dim3(grid_b), dim3(grid_t), 0, 0,
            num_gvec__, pw_ekin__, phi__, vtau_phi__, vphi__, hphi__);
}

void
grad_phi_pw_gpu_float(int num_gvec__, gpu_complex_type<float> const* phi__, float const* gkvec_cart__,
        gpu_complex_type<float>* grad_phi__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(num_gvec__, grid_t.x));

    accLaunchKernel((grad_phi_pw_gpu_kernel<float>), dim3(grid_b), dim3(grid_t), 0, 0,
            num_gvec__, phi__, gkvec_cart__, grad_phi__);
}

void
apply_veff_vtau_gpu_double(int nr__, int num_components__, double const* veff__, double const* vtau__, double* phi__, double* tphi__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(nr__, grid_t.x));

    accLaunchKernel((apply_veff_vtau_gpu_kernel<double>), dim3(grid_b), dim3(grid_t), 0, 0,
            nr__, num_components__, veff__, vtau__, phi__, tphi__);
}

void
add_to_hphi_vtau_pw_gpu_double(int num_gvec__, double const* pw_ekin__, gpu_complex_type<double> const* phi__,
        gpu_complex_type<double> const* vtau_phi__, gpu_complex_type<double> const* vphi__, gpu_complex_type<double>* hphi__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(num_gvec__, grid_t.x));

    accLaunchKernel((add_to_hphi_vtau_pw_gpu_kernel<double>), dim3(grid_b), dim3(grid_t), 0, 0,
            num_gvec__, pw_ekin__, phi__, vtau_phi__, vphi__, hphi__);
}

void
grad_phi_pw_gpu_double(int num_gvec__, gpu_complex_type<double> const* phi__, double const* gkvec_cart__,
        gpu_complex_type<double>* grad_phi__)
{
    dim3 grid_t(64);
    dim3 grid_b(num_blocks(num_gvec__, grid_t.x));

    accLaunchKernel((grad_phi_pw_gpu_kernel<double>), dim3(grid_b), dim3(grid_t), 0, 0,
            num_gvec__, phi__, gkvec_cart__, grad_phi__);
}

}
