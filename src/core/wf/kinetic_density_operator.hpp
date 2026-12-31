/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich. All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef __KINETIC_DENSITY_OPERATOR_HPP__
#define __KINETIC_DENSITY_OPERATOR_HPP__

#include "core/fft/fft.hpp"
#include "core/fft/gvec.hpp"

namespace sirius::wf {

/// Smooth kinetic-energy density and its variational operator on the same FFT grid.
/** For one spin component, tau = 1/2 sum_nk f_nk w_k |grad psi_nk|^2.
 *  Coefficients use the SIRIUS wave-function normalization. add_density() takes
 *  f_nk w_k / Omega, whereas add_potential() applies -1/2 D_k . v_tau D_k
 *  without occupation or cell-volume factors, with D_k = grad + i k.
 *
 *  This host implementation accepts complex k-point wave functions and real
 *  Gamma-point wave functions. All ranks of the FFT communicator must call the
 *  methods for the same band. It neither reduces occupations over k-points nor
 *  supplies the atom-local PAW or muffin-tin/core contributions.
 */
template <typename T>
class Kinetic_density_operator
{
  private:
    fft::spfft_transform_type<T>& fft_;
    fft::Gvec_fft const& gkvec_;
    mdarray<std::complex<T>, 1> work_;
    mdarray<std::complex<T>, 1> work_out_;
    std::vector<std::complex<T>> up_;

    /// Store a Cartesian component of the gradient of the wave-function in work_.
    void
    gradient_pw(std::complex<T> const* phi__, int direction__)
    {
        // i(G+k) preserves Hermitian symmetry for the real Gamma-point FFT.
        #pragma omp parallel for schedule(static)
        for (int ig = 0; ig < gkvec_.count(); ig++) {
            work_[ig] = std::complex<T>(0, static_cast<T>(gkvec_.gkvec_cart(ig)[direction__])) * phi__[ig];
        }
    }

    /// Transform a Cartesian component of the gradient of the wave-function to the space-domain buffer.
    void
    gradient(std::complex<T> const* phi__, int direction__)
    {
        gradient_pw(phi__, direction__);
        fft_.backward(work_.at(memory_t::host), device_t::CPU);
    }

    // Both gradients share the FFT workspace. Save the first before transforming the second.
    std::complex<T>*
    spinor_gradient(std::array<std::complex<T> const*, 2> phi__, int direction__)
    {
        if (fft_.type() != fft::transform_t::c2c) {
            RTE_THROW("spinor kinetic density requires complex FFTs");
        }
        up_.resize(fft_.local_slice_size());
        gradient(phi__[0], direction__);
        std::copy_n(reinterpret_cast<std::complex<T> const*>(fft_.space_domain_data(device_t::CPU)), up_.size(),
                    up_.data());
        gradient(phi__[1], direction__);
        return reinterpret_cast<std::complex<T>*>(fft_.space_domain_data(device_t::CPU));
    }

    /// Add -1/2 of the divergence contribution of the plane-wave coefficients stored in work_out_.
    void
    add_divergence(int x, std::complex<T>* hphi__)
    {
        #pragma omp parallel for schedule(static)
        for (int ig = 0; ig < gkvec_.count(); ig++) {
            hphi__[ig] += std::complex<T>(0, static_cast<T>(-0.5 * gkvec_.gkvec_cart(ig)[x])) * work_out_[ig];
        }
    }

  public:
    Kinetic_density_operator(fft::spfft_transform_type<T>& fft__, fft::Gvec_fft const& gkvec__)
        : fft_(fft__)
        , gkvec_(gkvec__)
        , work_({gkvec__.count()})
        , work_out_({gkvec__.count()})
    {
        if (fft_.num_local_elements() != gkvec_.count()) {
            RTE_THROW("kinetic-density operator: inconsistent FFT and G-vector sizes");
        }
        bool real_fft = fft_.type() == fft::transform_t::r2c;
        if (real_fft != gkvec_.gvec().reduced()) {
            RTE_THROW("kinetic-density operator: inconsistent real FFT and G-vector reduction");
        }
        if (real_fft && gkvec_.gvec().vk().length() != 0) {
            RTE_THROW("a real kinetic-density FFT requires the Gamma point");
        }
    }

    /// Accumulate one occupied wave-function contribution into a host real-space array.
    void
    add_density(T weight__, std::complex<T> const* phi__, T* tau__)
    {
        for (int x = 0; x < 3; x++) {
            gradient(phi__, x);
            auto ptr = fft_.space_domain_data(device_t::CPU);
            #pragma omp parallel for schedule(static)
            for (int ir = 0; ir < fft_.local_slice_size(); ir++) {
                T square = fft_.type() == fft::transform_t::r2c
                                   ? ptr[ir] * ptr[ir]
                                   : std::norm(reinterpret_cast<std::complex<T> const*>(ptr)[ir]);
                tau__[ir] += T(0.5) * weight__ * square;
            }
        }
    }

    /// Add the generalized-Kohn-Sham contribution of a real v_tau to host PW coefficients.
    /** Input and output coefficient arrays must not overlap. */
    void
    add_potential(T const* vtau__, std::complex<T> const* phi__, std::complex<T>* hphi__)
    {
        if (gkvec_.count() && phi__ == hphi__) {
            RTE_THROW("kinetic-density operator does not support in-place application");
        }
        for (int x = 0; x < 3; x++) {
            gradient_pw(phi__, x);
            fft_.backward_multiply_forward(work_.at(memory_t::host), vtau__, work_out_.at(memory_t::host),
                                           spfft::ScalingType::Full);
            add_divergence(x, hphi__);
        }
    }

    /// Pauli components of the kinetic density, in the same order as charge and magnetization.
    void
    add_spinor_density(T weight__, std::array<std::complex<T> const*, 2> phi__, std::array<double*, 4> tau__)
    {
        for (int x = 0; x < 3; x++) {
            auto dn = spinor_gradient(phi__, x);
            #pragma omp parallel for schedule(static)
            for (int ir = 0; ir < fft_.local_slice_size(); ir++) {
                auto a = T(0.5) * weight__ * std::norm(up_[ir]);
                auto b = T(0.5) * weight__ * std::norm(dn[ir]);
                auto c = weight__ * std::conj(up_[ir]) * dn[ir];
                tau__[0][ir] += a + b;
                tau__[1][ir] += a - b;
                tau__[2][ir] += c.real();
                tau__[3][ir] += c.imag();
            }
        }
    }

    /// Apply the Hermitian kinetic potential (v + bz, v - bz, bx, by) to both spin components.
    void
    add_spinor_potential(std::array<T const*, 4> v__, std::array<std::complex<T> const*, 2> phi__,
                         std::array<std::complex<T>*, 2> hphi__)
    {
        for (int x = 0; x < 3; x++) {
            auto dn = spinor_gradient(phi__, x);
            #pragma omp parallel for schedule(static)
            for (int ir = 0; ir < fft_.local_slice_size(); ir++) {
                std::complex<T> off_diag(v__[2][ir], -v__[3][ir]);
                auto up = up_[ir];
                up_[ir] = v__[0][ir] * up + off_diag * dn[ir];
                dn[ir]  = std::conj(off_diag) * up + v__[1][ir] * dn[ir];
            }
            fft_.forward(device_t::CPU, work_out_.at(memory_t::host), spfft::ScalingType::Full);
            add_divergence(x, hphi__[1]);
            fft_.forward(up_.data(), work_out_.at(memory_t::host), spfft::ScalingType::Full);
            add_divergence(x, hphi__[0]);
        }
    }
};

} // namespace sirius::wf

#endif
