/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file xc.cpp
 *
 *  \brief Generate XC potential.
 */

#include <vector>

#include "potential.hpp"
#include "core/typedefs.hpp"
#include "core/omp.hpp"
#include "core/profiler.hpp"
#include "xc_functional.hpp"

namespace sirius {

/// Sums of the output arrays of several functionals.
class Weighted_sum
{
  private:
    std::array<std::vector<double>, 6> f_;

  public:
    void
    add(int i__, double w__, int n__, double const* x__)
    {
        f_[i__].resize(n__, 0);
        double* y = f_[i__].data();
        #pragma omp parallel for simd schedule(static)
        for (int ir = 0; ir < n__; ir++) {
            y[ir] += w__ * x__[ir];
        }
    }

    void
    get(int i__, int n__, double* x__) const
    {
        std::copy(f_[i__].begin(), f_[i__].begin() + n__, x__);
    }
};

static bool
is_vdw_correction(std::vector<XC_functional> const& xc_func__)
{
    return std::any_of(xc_func__.begin(), xc_func__.end(), [](auto const& f) { return f.is_vdw(); });
}

template <bool add_pseudo_core__>
void
Potential::xc_rg_nonmagnetic(Density const& density__, bool use_lapl__, const bool calculate_stress__)
{
    PROFILE("sirius::Potential::xc_rg_nonmagnetic");

    auto gvp = ctx_.gvec_fft_sptr();

    bool is_gga = is_gradient_correction();

    int num_points = ctx_.spfft<double>().local_slice_size();

    Smooth_periodic_function<double> rho(ctx_.spfft<double>(), gvp);

    /* we can use this comm for parallelization */
    // auto& comm = ctx_.gvec().comm_ortho_fft();
    /* split real-space points between available ranks */
    // splindex<block> spl_np(num_points, comm.size(), comm.rank());

    /* check for negative values */
    double rhomin{0};
    for (int ir = 0; ir < num_points; ir++) {

        // int ir = spl_np[irloc];
        double d = density__.rho().rg().value(ir);
        if (add_pseudo_core__) {
            d += density__.rho_pseudo_core().value(ir);
        }
        d *= (1 + add_delta_rho_xc_);

        rhomin        = std::min(rhomin, d);
        rho.value(ir) = std::max(d, 0.0);
    }
    mpi::Communicator(ctx_.spfft<double>().communicator()).allreduce<double, mpi::op_t::min>(&rhomin, 1);
    /* even a small negative density is a sign of something bing wrong; don't remove this check */
    if (rhomin < 0.0 && ctx_.comm().rank() == 0) {
        std::stringstream s;
        s << "Interstitial charge density has negative values" << std::endl << "most negatve value : " << rhomin;
        RTE_WARNING(s);
    }

    if (env::print_hash()) {
        auto h = rho.hash_f_rg();
        print_hash("rho", h, ctx_.out());
    }

    if (env::print_checksum()) {
        auto cs = density__.rho().rg().checksum_rg();
        print_checksum("rho_rg", cs, ctx_.out());
    }

    Smooth_periodic_vector_function<double> grad_rho;
    Smooth_periodic_function<double> grad_rho_grad_rho;
    Smooth_periodic_function<double> vsigma;

    if (is_gga) {
        /* transform to reciprocal space */
        rho.fft_transform(-1);

        /* generate pw coeffs of the gradient and transform to real space */
        grad_rho = to_rg(gradient(rho));

        /* product of gradients */
        grad_rho_grad_rho = dot(grad_rho, grad_rho);

        if (env::print_hash()) {
            auto h1 = grad_rho_grad_rho.hash_f_rg();
            print_hash("grad_rho_grad_rho", h1, ctx_.out());
        }

        vsigma = Smooth_periodic_function<double>(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
        vsigma_[0]->zero();
    }

    mdarray<double, 1> exc({num_points}, mdarray_label("exc_tmp"));
    mdarray<double, 1> vxc({num_points}, mdarray_label("vxc_tmp"));

#if defined(SIRIUS_USE_VDWXC)
    std::array<double, 9> stress_kernel;
    std::fill(stress_kernel.begin(), stress_kernel.end(), 0.0);
#endif

    /* The terms with derivatives of the density are linear in the output of functionals: add up all functionals and
       compute them once. The results of vdW functionals are needed separately. */
    bool const add_up = !calculate_stress__ && !is_vdw_correction(xc_func_);
    Weighted_sum sum;

    vdw_energy_ = 0.0;
    /* loop over XC functionals */
    for (auto& ixc : xc_func_) {
        double weight = ixc.weight();
        PROFILE_START("sirius::Potential::xc_rg_nonmagnetic|libxc");
        if (ixc.is_vdw()) {
#if defined(SIRIUS_USE_VDWXC)
            /* all ranks should make a call because VdW uses FFT internaly */

            /* Energy and stress tensors are returned after mpi_allreduce */
            // if (num_points) {
            /* Van der Walls correction */
            ixc.get_vdw(calculate_stress__, rho.data_rg(), grad_rho_grad_rho.data_rg(), vxc.at(memory_t::host),
                        vsigma.data_rg(), &vdw_energy_, stress_kernel, num_points);
            vdw_energy_ *= ixc.weight();
#else
            RTE_THROW("You should not be there since SIRIUS is not compiled with libVDWXC support\n");
#endif
        } else {
            // when we evaluate the stress tensor for vdw functionals we do not need to calculate the other functionals contributions
            if (num_points && !calculate_stress__) {
                #pragma omp parallel
                {
                    /* split local size between threads */
                    splindex_block<> spl_t(num_points, n_blocks(omp_get_num_threads()), block_id(omp_get_thread_num()));
                    /* if this is an LDA functional */
                    if (ixc.is_lda()) {
                        ixc.get_lda(spl_t.local_size(), &rho.value(spl_t.global_offset()),
                                    vxc.at(memory_t::host, spl_t.global_offset()),
                                    exc.at(memory_t::host, spl_t.global_offset()));
                    }
                    /* if this is a GGA functional */
                    if (ixc.is_gga()) {
                        ixc.get_gga(spl_t.local_size(), &rho.value(spl_t.global_offset()),
                                    &grad_rho_grad_rho.value(spl_t.global_offset()),
                                    vxc.at(memory_t::host, spl_t.global_offset()), &vsigma.value(spl_t.global_offset()),
                                    exc.at(memory_t::host, spl_t.global_offset()));
                    }
                } // omp parallel region
            }
        } // num_points != 0

        PROFILE_STOP("sirius::Potential::xc_rg_nonmagnetic|libxc");
        if ((ixc.is_gga() || ixc.is_vdw()) && !calculate_stress__) {
            #pragma omp parallel for
            for (int ir = 0; ir < num_points; ir++) {
                /* save for future reuse in XC stress calculation */
                vsigma_[0]->value(ir) += // ixc.weight() *
                        vsigma.value(ir);
            }
        }
        if (add_up) {
            sum.add(0, weight, num_points, exc.at(memory_t::host));
            sum.add(1, weight, num_points, vxc.at(memory_t::host));
            if (ixc.is_gga()) {
                sum.add(2, weight, num_points, vsigma.data_rg());
            }
            if (&ixc != &xc_func_.back()) {
                continue;
            }
            sum.get(0, num_points, exc.at(memory_t::host));
            sum.get(1, num_points, vxc.at(memory_t::host));
            if (is_gga) {
                sum.get(2, num_points, vsigma.data_rg());
            }
            weight = 1;
        }
        if ((add_up && is_gga) || ixc.is_gga() || ixc.is_vdw()) { /* generic for gga and vdw */

            // When calculating the stress tensor, the only functional we need
            // to calculate is the vdw functional contribution. We can skip this
            // step for all other functionals. Techincally speaking this step is
            // not needed if we do not want to know what is the potential
            // contribution of vdw to the stress tensor

            if ((!calculate_stress__) || (calculate_stress__ && ixc.is_vdw())) {
                if (use_lapl__) {
                    /* generate pw coeffs of the laplacian */
                    auto lapl_rho = to_rg(laplacian(rho));

                    /* forward transform vsigma to plane-wave domain */
                    vsigma.fft_transform(-1);

                    /* gradient of vsigma in plane-wave domain */
                    auto grad_vsigma = to_rg(gradient(vsigma));

                    /* compute scalar product of two gradients */
                    auto grad_vsigma_grad_rho = dot(grad_vsigma, grad_rho);

                    /* add remaining term to Vxc */
                    #pragma omp parallel for
                    for (int ir = 0; ir < num_points; ir++) {
                        vxc(ir) -= 2 * (vsigma.value(ir) * lapl_rho.value(ir) + grad_vsigma_grad_rho.value(ir));
                    }
                } else {
                    Smooth_periodic_vector_function<double> vsigma_grad_rho(ctx_.spfft<double>(), gvp);

                    for (int x : {0, 1, 2}) {
                        for (int ir = 0; ir < num_points; ir++) {
                            vsigma_grad_rho[x].value(ir) = grad_rho[x].value(ir) * vsigma.value(ir);
                        }
                        /* transform to plane wave domain */
                        vsigma_grad_rho[x].fft_transform(-1);
                    }
                    auto div_vsigma_grad_rho = to_rg(divergence(vsigma_grad_rho));
                    #pragma omp parallel for
                    for (int ir = 0; ir < num_points; ir++) {
                        vxc(ir) -= 2 * div_vsigma_grad_rho.value(ir);
                    }
                }
            }
        }

        // We only update the potential when we do not compute the stress tensor.
        if (!calculate_stress__) {
            // vdw correction has no energy density. It only return the energy for a given density
            if (!ixc.is_vdw()) {
                #pragma omp parallel for
                for (int ir = 0; ir < num_points; ir++) {
                    xc_energy_density_->rg().value(ir) += weight * exc(ir);
                }
            }

            #pragma omp parallel for
            for (int ir = 0; ir < num_points; ir++) {
                xc_potential_->rg().value(ir) += weight * vxc(ir);
            }
        }

#if defined(SIRIUS_USE_VDWXC)
        // Compute the kernel contribution to the stress tensor. We must remove
        // $E_{nl}^c$ because the library already includes it and SIRIUS
        // computes $\int E_{nl}^c - v d^3 r$.

        if (ixc.is_vdw() && calculate_stress__) {
            /*
            It is the only important contribution for vdw stress tensor that is
             calculated by libvdwxc. The others contributions are only for
             printing information and are calculated in stress.cpp
          */

            ixc.vdw_calculate_stress_kernel(vdw_energy_, ctx_.unit_cell().omega(), stress_kernel, vdw_stress_kernel_);

            double stress_vdwxc_pot = 0.0;

            #pragma omp parallel for
            for (int ir = 0; ir < num_points; ir++) {
                stress_vdwxc_pot += vxc(ir) * rho.value(ir);
            }

            auto comm = mpi::Communicator(this->comm_);
            comm.allreduce<double, mpi::op_t::sum>(&stress_vdwxc_pot, 1);
            stress_vdwxc_pot *= 1.0 / (double)ctx_.fft_grid().num_points();

            ixc.vdw_calculate_stress_potential(vdw_energy_, stress_vdwxc_pot, ctx_.unit_cell().omega(),
                                               vdw_stress_potential_);

            /* Compute the contribution coming from $\nabla n$. Common to all
             GGA and non local. only for debugging/output information purpose */

            std::array<double, 9> stress_gradient;
            std::fill(stress_gradient.begin(), stress_gradient.end(), 0.0);

            for (int nu = 0; nu < 3; nu++) {
                for (int mu = 0; mu < 3; mu++) {
                    double stress_cumulative = 0.0;
                    for (int iv = 0; iv < num_points; iv++) {
                        stress_cumulative += vsigma.value(iv) * grad_rho[mu].value(iv) * grad_rho[nu].value(iv);
                    }
                    stress_gradient[nu * 3 + mu] = stress_cumulative / (double)ctx_.fft_grid().num_points();
                }
            }

            comm.allreduce<double, mpi::op_t::sum>(stress_gradient.data(), 9);

            ixc.vdw_calculate_stress_gradient(stress_gradient, vdw_stress_gradient_);
        }
#endif
    } // for loop over xc functionals

    if (env::print_checksum()) {
        auto cs = xc_potential_->rg().checksum_rg();
        print_checksum("exc", cs, ctx_.out());
    }
}

template <bool add_pseudo_core__>
void
Potential::xc_rg_magnetic(Density const& density__, bool use_lapl__, const bool calculate_stress__)
{
    PROFILE("sirius::Potential::xc_rg_magnetic");

    bool is_gga = is_gradient_correction();

    int num_points = ctx_.spfft<double>().local_slice_size();
    /* a look-up in the input is too slow for the loop over points */
    int const num_mag_dims = ctx_.num_mag_dims();

    auto result = get_rho_up_dn<add_pseudo_core__>(density__, add_delta_rho_xc_, add_delta_mag_xc_);

    auto& rho_up = *result[0];
    auto& rho_dn = *result[1];

    if (env::print_hash()) {
        auto h1 = rho_up.hash_f_rg();
        auto h2 = rho_dn.hash_f_rg();
        print_hash("rho_up", h1, ctx_.out());
        print_hash("rho_dn", h2, ctx_.out());
    }

    Smooth_periodic_vector_function<double> grad_rho_up;
    Smooth_periodic_vector_function<double> grad_rho_dn;
    Smooth_periodic_function<double> grad_rho_up_grad_rho_up;
    Smooth_periodic_function<double> grad_rho_up_grad_rho_dn;
    Smooth_periodic_function<double> grad_rho_dn_grad_rho_dn;

    /* vsigma_uu: dϵ/dσ↑↑ */
    Smooth_periodic_function<double> vsigma_uu;
    /* vsigma_ud: dϵ/dσ↑↓ */
    Smooth_periodic_function<double> vsigma_ud;
    /* vsigma_dd: dϵ/dσ↓↓ */
    Smooth_periodic_function<double> vsigma_dd;

    if (is_gga) {
        /* get plane-wave coefficients of densities */
        rho_up.fft_transform(-1);
        rho_dn.fft_transform(-1);

        /* generate pw coeffs of the gradient and laplacian */
        grad_rho_up = to_rg(gradient(rho_up));
        grad_rho_dn = to_rg(gradient(rho_dn));

        /* product of gradients */
        grad_rho_up_grad_rho_up = dot(grad_rho_up, grad_rho_up);
        grad_rho_up_grad_rho_dn = dot(grad_rho_up, grad_rho_dn);
        grad_rho_dn_grad_rho_dn = dot(grad_rho_dn, grad_rho_dn);

        if (env::print_hash()) {
            auto h1 = grad_rho_up_grad_rho_up.hash_f_rg();
            auto h2 = grad_rho_up_grad_rho_dn.hash_f_rg();
            auto h3 = grad_rho_dn_grad_rho_dn.hash_f_rg();

            print_hash("grad_rho_up_grad_rho_up", h1, ctx_.out());
            print_hash("grad_rho_up_grad_rho_dn", h2, ctx_.out());
            print_hash("grad_rho_dn_grad_rho_dn", h3, ctx_.out());
        }

        vsigma_uu = Smooth_periodic_function<double>(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
        vsigma_ud = Smooth_periodic_function<double>(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
        vsigma_dd = Smooth_periodic_function<double>(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());

        if (!calculate_stress__) {
            for (int i = 0; i < 3; i++) {
                vsigma_[i]->zero();
            }
        }
    }

    mdarray<double, 1> exc({num_points}, mdarray_label("exc_tmp"));
    mdarray<double, 1> vxc_up({num_points}, mdarray_label("vxc_up_tmp"));
    mdarray<double, 1> vxc_dn({num_points}, mdarray_label("vxc_dn_dmp"));
#if defined(SIRIUS_USE_VDWXC)
    std::array<double, 9> stress_kernel;
#endif

    /* see xc_rg_nonmagnetic() */
    bool const add_up = !calculate_stress__ && !is_vdw_correction(xc_func_);
    Weighted_sum sum;

    /* loop over XC functionals */
    for (auto& ixc : xc_func_) {
        double weight = ixc.weight();
        PROFILE_START("sirius::Potential::xc_rg_magnetic|libxc");

        if (ixc.is_vdw()) {
#if defined(SIRIUS_USE_VDWXC)
            ixc.get_vdw(calculate_stress__, rho_up.data_rg(), rho_dn.data_rg(), grad_rho_up_grad_rho_up.data_rg(),
                        grad_rho_dn_grad_rho_dn.data_rg(), vxc_up.at(memory_t::host), vxc_dn.at(memory_t::host),
                        vsigma_uu.data_rg(), vsigma_dd.data_rg(), &vdw_energy_, stress_kernel, num_points);
            vdw_energy_ *= ixc.weight();
#else
            RTE_THROW("You should not be there since sirius is not compiled with libVDWXC\n");
#endif
        } else {
            if (num_points && !calculate_stress__) {
                #pragma omp parallel
                {
                    /* split local size between threads */
                    splindex_block<> spl_t(num_points, n_blocks(omp_get_num_threads()), block_id(omp_get_thread_num()));
                    /* if this is an LDA functional */
                    if (ixc.is_lda()) {
                        ixc.get_lda(spl_t.local_size(), &rho_up.value(spl_t.global_offset()),
                                    &rho_dn.value(spl_t.global_offset()),
                                    vxc_up.at(memory_t::host, spl_t.global_offset()),
                                    vxc_dn.at(memory_t::host, spl_t.global_offset()),
                                    exc.at(memory_t::host, spl_t.global_offset()));
                    }
                    /* if this is a GGA functional */
                    if (ixc.is_gga()) {
                        ixc.get_gga(spl_t.local_size(), &rho_up.value(spl_t.global_offset()),
                                    &rho_dn.value(spl_t.global_offset()),
                                    &grad_rho_up_grad_rho_up.value(spl_t.global_offset()),
                                    &grad_rho_up_grad_rho_dn.value(spl_t.global_offset()),
                                    &grad_rho_dn_grad_rho_dn.value(spl_t.global_offset()),
                                    vxc_up.at(memory_t::host, spl_t.global_offset()),
                                    vxc_dn.at(memory_t::host, spl_t.global_offset()),
                                    &vsigma_uu.value(spl_t.global_offset()), &vsigma_ud.value(spl_t.global_offset()),
                                    &vsigma_dd.value(spl_t.global_offset()),
                                    exc.at(memory_t::host, spl_t.global_offset()));
                    }
                } // omp parallel region
            } // num_points != 0
        }

        PROFILE_STOP("sirius::Potential::xc_rg_magnetic|libxc");
        if (ixc.is_gga() || ixc.is_vdw()) {
            // We only update the potential when we do not compute the stress tensor.
            //if (!calculate_stress__ || (calculate_stress__ && ixc.is_vdw())) {
            #pragma omp parallel for
            for (int ir = 0; ir < num_points; ir++) {
                /* save for future reuse in XC stress calculation */
                vsigma_[0]->value(ir) += vsigma_uu.value(ir);
                vsigma_[1]->value(ir) += vsigma_ud.value(ir);
                vsigma_[2]->value(ir) += vsigma_dd.value(ir);
            }
        }
        if (add_up) {
            std::array<double*, 6> f{exc.at(memory_t::host), vxc_up.at(memory_t::host), vxc_dn.at(memory_t::host)};
            if (is_gga) {
                f[3] = vsigma_uu.data_rg();
                f[4] = vsigma_ud.data_rg();
                f[5] = vsigma_dd.data_rg();
            }
            for (int i = 0; i < (ixc.is_gga() ? 6 : 3); i++) {
                sum.add(i, weight, num_points, f[i]);
            }
            if (&ixc != &xc_func_.back()) {
                continue;
            }
            for (int i = 0; i < (is_gga ? 6 : 3); i++) {
                sum.get(i, num_points, f[i]);
            }
            weight = 1;
        }
        if ((add_up && is_gga) || ixc.is_gga() || ixc.is_vdw()) {
            if (use_lapl__) {
                auto lapl_rho_up = to_rg(laplacian(rho_up));
                auto lapl_rho_dn = to_rg(laplacian(rho_dn));
                /* forward transform vsigma to plane-wave domain */
                vsigma_uu.fft_transform(-1);
                vsigma_ud.fft_transform(-1);
                vsigma_dd.fft_transform(-1);

                /* gradients of vsigmas in plane-wave domain */
                auto grad_vsigma_uu = to_rg(gradient(vsigma_uu));
                auto grad_vsigma_ud = to_rg(gradient(vsigma_ud));
                auto grad_vsigma_dd = to_rg(gradient(vsigma_dd));

                auto grad_vsigma_uu_grad_rho_up = dot(grad_vsigma_uu, grad_rho_up);
                auto grad_vsigma_ud_grad_rho_dn = dot(grad_vsigma_ud, grad_rho_dn);

                auto grad_vsigma_dd_grad_rho_dn = dot(grad_vsigma_dd, grad_rho_dn);
                auto grad_vsigma_ud_grad_rho_up = dot(grad_vsigma_ud, grad_rho_up);

                #pragma omp parallel for
                for (int ir = 0; ir < num_points; ir++) {
                    vxc_up(ir) -=
                            2 * (vsigma_uu.value(ir) * lapl_rho_up.value(ir) + grad_vsigma_uu_grad_rho_up.value(ir)) +
                            grad_vsigma_ud_grad_rho_dn.value(ir) + vsigma_ud.value(ir) * lapl_rho_dn.value(ir);

                    vxc_dn(ir) -=
                            2 * (vsigma_dd.value(ir) * lapl_rho_dn.value(ir) + grad_vsigma_dd_grad_rho_dn.value(ir)) +
                            grad_vsigma_ud_grad_rho_up.value(ir) + vsigma_ud.value(ir) * lapl_rho_up.value(ir);
                }
            } else {
                Smooth_periodic_vector_function<double> up_gradrho_vsigma(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
                Smooth_periodic_vector_function<double> dn_gradrho_vsigma(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
                for (int x : {0, 1, 2}) {
                    for (int ir = 0; ir < num_points; ir++) {
                        up_gradrho_vsigma[x].value(ir) = 2 * grad_rho_up[x].value(ir) * vsigma_uu.value(ir) +
                                                         grad_rho_dn[x].value(ir) * vsigma_ud.value(ir);
                        dn_gradrho_vsigma[x].value(ir) = 2 * grad_rho_dn[x].value(ir) * vsigma_dd.value(ir) +
                                                         grad_rho_up[x].value(ir) * vsigma_ud.value(ir);
                    }
                    /* transform to plane wave domain */
                    up_gradrho_vsigma[x].fft_transform(-1);
                    dn_gradrho_vsigma[x].fft_transform(-1);
                }

                auto div_up_gradrho_vsigma = to_rg(divergence(up_gradrho_vsigma));
                auto div_dn_gradrho_vsigma = to_rg(divergence(dn_gradrho_vsigma));

                /* add remaining term to Vxc */
                #pragma omp parallel for
                for (int ir = 0; ir < num_points; ir++) {
                    vxc_up(ir) -= div_up_gradrho_vsigma.value(ir);
                    vxc_dn(ir) -= div_dn_gradrho_vsigma.value(ir);
                }
            }
        } // GGA or VDW functional

        // We can avoid these calculations when we compute the stress tensor
        if (!calculate_stress__) {
            /* libvdwxc only returns the energy not the energy density. */
            if (!ixc.is_vdw()) {
                #pragma omp parallel for
                for (int irloc = 0; irloc < num_points; irloc++) {
                    /* add XC energy density */
                    xc_energy_density_->rg().value(irloc) += weight * exc(irloc);
                }
            }

            #pragma omp parallel for
            for (int irloc = 0; irloc < num_points; irloc++) {
                /* add XC potential */
                xc_potential_->rg().value(irloc) += 0.5 * weight * (vxc_up(irloc) + vxc_dn(irloc));

                double bxc = 0.5 * weight * (vxc_up(irloc) - vxc_dn(irloc));

                /* get the sign between mag and B */
                auto s = sign((rho_up.value(irloc) - rho_dn.value(irloc)) * bxc);

                r3::vector<double> m;
                for (int j = 0; j < num_mag_dims; j++) {
                    m[j] = density__.mag(j).rg().value(irloc);
                }
                auto m_len = m.length();

                if (m_len > 1e-8) {
                    for (int j = 0; j < num_mag_dims; j++) {
                        effective_magnetic_field(j).rg().value(irloc) += std::abs(bxc) * s * m[j] / m_len;
                    }
                }
            }
        }
#if defined(SIRIUS_USE_VDWXC)
        // Compute the kernel contribution to the stress tensor. We must remove
        // $E_{nl}^c$ because the library already includes it and SIRIUS
        // computes $\int E_{nl}^c - v d^3 r$.

        if (ixc.is_vdw() && calculate_stress__) {
            ixc.vdw_calculate_stress_kernel(vdw_energy_, ctx_.unit_cell().omega(), stress_kernel, vdw_stress_kernel_);

            /* Compute 1/\Omega \int E - v d^3 r. vdw_energy_ is negative in
             * libvdwxc but positive in QE
             */
            double stress_vdwxc_pot = 0.0;

            #pragma omp parallel for
            for (int ir = 0; ir < num_points; ir++) {
                stress_vdwxc_pot += vxc_up(ir) * rho_up.value(ir);
                stress_vdwxc_pot += vxc_dn(ir) * rho_dn.value(ir);
            }

            auto comm = mpi::Communicator(this->comm_);
            comm.allreduce<double, mpi::op_t::sum>(&stress_vdwxc_pot, 1);

            stress_vdwxc_pot *= 1.0 / (double)ctx_.fft_grid().num_points();

            ixc.vdw_calculate_stress_potential(vdw_energy_, stress_vdwxc_pot, ctx_.unit_cell().omega(),
                                               vdw_stress_potential_);

            /* Compute the contribution coming from $\nabla n$. Common to all
                     GGA and non local. only for debugging purpose */

            std::array<double, 9> stress_gradient;
            std::fill(stress_gradient.begin(), stress_gradient.end(), 0.0);

            for (int nu = 0; nu < 3; nu++) {
                for (int mu = 0; mu < 3; mu++) {
                    double stress_cumulative = 0.0;
                    for (int iv = 0; iv < num_points; iv++) {
                        stress_cumulative +=
                                vsigma_uu.value(iv) * grad_rho_up[mu].value(iv) * grad_rho_up[nu].value(iv);
                        stress_cumulative +=
                                vsigma_dd.value(iv) * grad_rho_dn[mu].value(iv) * grad_rho_dn[nu].value(iv);
                    }
                    stress_gradient[nu * 3 + mu] = -2.0 * stress_cumulative / (double)ctx_.fft_grid().num_points();
                }
            }

            comm.allreduce<double, mpi::op_t::sum>(stress_gradient.data(), 9);
            ixc.vdw_calculate_stress_gradient(stress_gradient, vdw_stress_gradient_);
        } // vdw stress calculations
#endif
    } // for loop over XC functionals
}

/// True if the energy and the potential can be computed block by block.
/** Van der Waals functionals and the version with the Laplacian need intermediate results on the whole grid, and the
 *  debug output prints them. */
bool
Potential::xc_in_blocks() const
{
    return ctx_.comm().size() == 1 && !is_vdw_correction(xc_func_) && !ctx_.cfg().settings().xc_use_lapl() &&
           !kinetic_potential_ && !external_xc_registered_ && ctx_.cfg().parameters().veff_pw_cutoff() <= 0 &&
           !env::print_hash() && !env::print_checksum();
}

/** The same as xc_rg_nonmagnetic() and xc_rg_magnetic() with less memory traffic: functionals are evaluated for a few
 *  hundred points at a time, their sum goes directly to the output fields and there are no temporary fields for LDA.
 *  Real-space output fields are overwritten and need not be set to zero. */
template <bool add_pseudo_core__>
void
Potential::xc_rg_blocks(Density const& density__)
{
    PROFILE("sirius::Potential::xc_rg_blocks");

    /* all arrays of a block fit into the L1 or L2 cache */
    int const nb = 512;

    bool const gga   = is_gradient_correction();
    int const ns     = ctx_.num_spins();
    int const nm     = ctx_.num_mag_dims();
    int const ng     = ctx_.gvec().count();
    int const np     = ctx_.spfft<double>().local_slice_size();
    int const nsigma = (ns == 1) ? 1 : 3;

    double const* rho = density__.rho().rg().data_rg();
    double const* rho_core{nullptr};
    if (add_pseudo_core__) {
        rho_core = density__.rho_pseudo_core().data_rg();
    }
    double const srho = 1 + add_delta_rho_xc_;
    double const smag = 1 + add_delta_mag_xc_;
    std::array<double const*, 3> mag{};
    std::array<double*, 3> beff{};
    for (int j = 0; j < nm; j++) {
        mag[j]  = density__.mag(j).rg().data_rg();
        beff[j] = effective_magnetic_field(j).rg().data_rg();
    }
    double* vxc = xc_potential_->rg().data_rg();
    double* exc = xc_energy_density_->rg().data_rg();

    auto blocks = [&](auto&& f__) {
        #pragma omp parallel for schedule(static)
        for (int i0 = 0; i0 < np; i0 += nb) {
            f__(i0, std::min(nb, np - i0));
        }
    };

    /* get density or its up- and dn- components for a block of points; returns the smallest value */
    auto get_rho = [&](int i0__, int n__, double* up__, double* dn__) {
        double rhomin{0};
        for (int i = 0; i < n__; i++) {
            double d = rho[i0__ + i];
            if (add_pseudo_core__) {
                d += rho_core[i0__ + i];
            }
            d *= srho;
            rhomin  = std::min(rhomin, d);
            up__[i] = d;
        }
        if (ns == 1) {
            for (int i = 0; i < n__; i++) {
                up__[i] = std::max(up__[i], 0.0);
            }
        } else {
            for (int i = 0; i < n__; i++) {
                r3::vector<double> m;
                for (int j = 0; j < nm; j++) {
                    m[j] = mag[j][i0__ + i] * smag;
                }
                auto rud = get_rho_up_dn(nm, up__[i], m);
                up__[i]  = rud[0];
                dn__[i]  = rud[1];
            }
        }
        return rhomin;
    };

    /* store potential and magnetic field; v__ is the potential for up- and dn- spins */
    auto put_potential = [&](int i0__, int n__, double const* up__, double const* dn__, double const* vup__,
                             double const* vdn__) {
        if (ns == 1) {
            std::copy(vup__, vup__ + n__, vxc + i0__);
            return;
        }
        for (int i = 0; i < n__; i++) {
            vxc[i0__ + i] = 0.5 * (vup__[i] + vdn__[i]);
            double bxc    = 0.5 * (vup__[i] - vdn__[i]);
            /* get the sign between mag and B */
            auto s = sign((up__[i] - dn__[i]) * bxc);
            r3::vector<double> m;
            for (int j = 0; j < nm; j++) {
                m[j] = mag[j][i0__ + i];
            }
            auto m_len = m.length();
            for (int j = 0; j < nm; j++) {
                beff[j][i0__ + i] = (m_len > 1e-8) ? std::abs(bxc) * s * m[j] / m_len : 0.0;
            }
        }
    };

    auto& spfft = ctx_.spfft<double>();
    /* density, its gradient and potential of each spin on the whole grid: only for GGA */
    mdarray<double, 2> rho_s;
    mdarray<double, 2> v_s;
    mdarray<double, 3> grad;
    mdarray<std::complex<double>, 1> fpw;
    mdarray<std::complex<double>, 1> gpw;

    double rhomin{0};
    std::vector<double> rhomin_block((np + nb - 1) / nb, 0);

    if (gga) {
        rho_s = mdarray<double, 2>({np, ns});
        v_s   = mdarray<double, 2>({np, ns});
        grad  = mdarray<double, 3>({np, 3, ns});
        fpw   = mdarray<std::complex<double>, 1>({ng});
        gpw   = mdarray<std::complex<double>, 1>({ng});
        blocks([&](int i0, int n) { rhomin_block[i0 / nb] = get_rho(i0, n, &rho_s(i0, 0), &rho_s(i0, ns - 1)); });
        for (int is = 0; is < ns; is++) {
            fft::spfft_input(spfft, &rho_s(0, is));
            spfft.forward(SPFFT_PU_HOST, reinterpret_cast<double*>(&fpw[0]), SPFFT_FULL_SCALING);
            for (int x : {0, 1, 2}) {
                #pragma omp parallel for schedule(static)
                for (int ig = 0; ig < ng; ig++) {
                    double g = ctx_.gvec().gvec_cart(gvec_index_t::local(ig))[x];
                    gpw[ig]  = std::complex<double>(-g * fpw[ig].imag(), g * fpw[ig].real());
                }
                spfft.backward(reinterpret_cast<double const*>(&gpw[0]), SPFFT_PU_HOST);
                fft::spfft_output(spfft, &grad(0, x, is));
            }
        }
    }

    using block_t = std::array<double, nb>;

    /* sums of all functionals for a block of points */
    struct Result
    {
        double* e;
        std::array<double*, 2> v;
        std::array<double*, 3> vsigma;
        /* without weights, for the XC stress */
        std::array<double*, 3> vsigma1;
    };

    auto evaluate = [&](int n, double const* up, double const* dn, std::array<block_t, 3> const& sigma, Result& r) {
        std::array<block_t, 2> v;
        std::array<block_t, 3> vs;
        block_t e;
        std::fill(r.e, r.e + n, 0);
        for (int is = 0; is < ns; is++) {
            std::fill(r.v[is], r.v[is] + n, 0);
        }
        for (int k = 0; gga && k < nsigma; k++) {
            std::fill(r.vsigma[k], r.vsigma[k] + n, 0);
            std::fill(r.vsigma1[k], r.vsigma1[k] + n, 0);
        }
        for (auto& ixc : xc_func_) {
            double const w = ixc.weight();
            if (ixc.is_lda()) {
                if (ns == 1) {
                    ixc.get_lda(n, up, v[0].data(), e.data());
                } else {
                    ixc.get_lda(n, up, dn, v[0].data(), v[1].data(), e.data());
                }
            } else if (ixc.is_gga()) {
                if (ns == 1) {
                    ixc.get_gga(n, up, sigma[0].data(), v[0].data(), vs[0].data(), e.data());
                } else {
                    ixc.get_gga(n, up, dn, sigma[0].data(), sigma[1].data(), sigma[2].data(), v[0].data(), v[1].data(),
                                vs[0].data(), vs[1].data(), vs[2].data(), e.data());
                }
                for (int k = 0; k < nsigma; k++) {
                    double* s1 = r.vsigma1[k];
                    double* s  = r.vsigma[k];
                    #pragma omp simd
                    for (int i = 0; i < n; i++) {
                        s1[i] += vs[k][i];
                        s[i] += w * vs[k][i];
                    }
                }
            }
            #pragma omp simd
            for (int i = 0; i < n; i++) {
                r.e[i] += w * e[i];
            }
            for (int is = 0; is < ns; is++) {
                double* vsum = r.v[is];
                #pragma omp simd
                for (int i = 0; i < n; i++) {
                    vsum[i] += w * v[is][i];
                }
            }
        }
    };

    /* products of gradients (up-up, up-dn, dn-dn) at the point point__(i) */
    auto get_sigma = [&](int n, auto&& point__, std::array<block_t, 3>& sigma) {
        for (int k = 0; k < nsigma; k++) {
            int const is1 = (k == 2) ? 1 : 0;
            int const is2 = (k == 0) ? 0 : 1;
            #pragma omp simd
            for (int i = 0; i < n; i++) {
                int const ir = point__(i);
                sigma[k][i]  = grad(ir, 0, is1) * grad(ir, 0, is2) + grad(ir, 1, is1) * grad(ir, 1, is2) +
                               grad(ir, 2, is1) * grad(ir, 2, is2);
            }
        }
    };

    /* store the results of a block, except for the energy and for vsigma1, which are there already */
    auto store = [&](int i0, int n, double const* up, double const* dn, Result const& r) {
        if (!gga) {
            put_potential(i0, n, up, dn, r.v[0], r.v[1]);
            return;
        }
        for (int is = 0; is < ns; is++) {
            std::copy(r.v[is], r.v[is] + n, &v_s(i0, is));
        }
        /* replace gradients by the vector fields, divergence of which is a part of the potential */
        double const* s0 = r.vsigma[0];
        double const* s1 = r.vsigma[1];
        double const* s2 = r.vsigma[2];
        for (int x : {0, 1, 2}) {
            double* gu = &grad(i0, x, 0);
            if (ns == 1) {
                #pragma omp simd
                for (int i = 0; i < n; i++) {
                    gu[i] *= 2 * s0[i];
                }
            } else {
                double* gd = &grad(i0, x, 1);
                #pragma omp simd
                for (int i = 0; i < n; i++) {
                    double u = 2 * gu[i] * s0[i] + gd[i] * s1[i];
                    double d = 2 * gd[i] * s2[i] + gu[i] * s1[i];
                    gu[i]    = u;
                    gd[i]    = d;
                }
            }
        }
    };

    /* where evaluate() puts the results for a block that starts at i0 */
    auto block_result = [&](int i0, std::array<block_t, 5>& buf) {
        Result r{exc + i0, {buf[0].data(), buf[1].data()}, {buf[2].data(), buf[3].data(), buf[4].data()}, {}};
        for (int k = 0; gga && k < nsigma; k++) {
            r.vsigma1[k] = &vsigma_[k]->value(i0);
        }
        return r;
    };

    /* functionals are the most expensive part: for a symmetric density take one point of each group of equivalent points */
    auto const* table = use_equivalent_points_ ? ctx_.symmetry_rg_table() : nullptr;
    mdarray<double, 2> rho_g;
    if (table) {
        if (!gga) {
            rho_s = mdarray<double, 2>({np, ns});
            blocks([&](int i0, int n) { rhomin_block[i0 / nb] = get_rho(i0, n, &rho_s(i0, 0), &rho_s(i0, ns - 1)); });
        }
        rho_g = mdarray<double, 2>({table->num_groups(), ns});
        double rhomax{0};
        for (int is = 0; is < ns; is++) {
            for (int i = 0; i < table->num_groups(); i++) {
                rho_g(i, is) = rho_s(table->points()[i], is);
                rhomax       = std::max(rhomax, rho_g(i, is));
            }
        }
        /* the density of the core and the first density are only as symmetric as the positions of atoms */
        for (int is = 0; is < ns; is++) {
            if (table && !table->is_symmetric(&rho_s(0, is), &rho_g(0, is), 1e-12 * rhomax)) {
                table = nullptr;
            }
        }
    }

    if (table) {
        int const ngr = table->num_groups();
        /* energy, potential, vsigma and vsigma1 of all groups */
        mdarray<double, 2> f({ngr, 1 + ns + (gga ? 2 * nsigma : 0)});
        #pragma omp parallel for schedule(static)
        for (int k0 = 0; k0 < ngr; k0 += nb) {
            int const n = std::min(nb, ngr - k0);
            std::array<block_t, 3> sigma;
            if (gga) {
                int const* p = &table->points()[k0];
                get_sigma(n, [p](int i) { return p[i]; }, sigma);
            }
            Result r{&f(k0, 0), {&f(k0, 1), &f(k0, ns)}, {}, {}};
            for (int k = 0; gga && k < nsigma; k++) {
                r.vsigma[k]  = &f(k0, 1 + ns + k);
                r.vsigma1[k] = &f(k0, 1 + ns + nsigma + k);
            }
            evaluate(n, &rho_g(k0, 0), &rho_g(k0, ns - 1), sigma, r);
        }
        blocks([&](int i0, int n) {
            std::array<block_t, 5> buf;
            auto r         = block_result(i0, buf);
            int const* grp = &table->group()[i0];
            auto copy      = [&](int j, double* dst) {
                double const* src = &f(0, j);
                #pragma omp simd
                for (int i = 0; i < n; i++) {
                    dst[i] = src[grp[i]];
                }
            };
            copy(0, r.e);
            for (int is = 0; is < ns; is++) {
                copy(1 + is, r.v[is]);
            }
            for (int k = 0; gga && k < nsigma; k++) {
                copy(1 + ns + k, r.vsigma[k]);
                copy(1 + ns + nsigma + k, r.vsigma1[k]);
            }
            store(i0, n, &rho_s(i0, 0), &rho_s(i0, ns - 1), r);
        });
    } else {
        blocks([&](int i0, int n) {
            std::array<block_t, 2> rho_b;
            std::array<block_t, 3> sigma;
            std::array<block_t, 5> buf;
            double const* up = rho_b[0].data();
            double const* dn = rho_b[1].data();
            if (gga) {
                up = &rho_s(i0, 0);
                dn = &rho_s(i0, ns - 1);
                get_sigma(n, [i0](int i) { return i0 + i; }, sigma);
            } else {
                rhomin_block[i0 / nb] = get_rho(i0, n, rho_b[0].data(), rho_b[1].data());
            }
            auto r = block_result(i0, buf);
            evaluate(n, up, dn, sigma, r);
            store(i0, n, up, dn, r);
        });
    }

    for (auto e : rhomin_block) {
        rhomin = std::min(rhomin, e);
    }
    /* even a small negative density is a sign of something bing wrong; don't remove this check */
    if (rhomin < 0.0) {
        std::stringstream s;
        s << "Interstitial charge density has negative values" << std::endl << "most negatve value : " << rhomin;
        RTE_WARNING(s);
    }

    if (gga) {
        for (int is = 0; is < ns; is++) {
            fpw.zero();
            for (int x : {0, 1, 2}) {
                fft::spfft_input(spfft, &grad(0, x, is));
                spfft.forward(SPFFT_PU_HOST, reinterpret_cast<double*>(&gpw[0]), SPFFT_FULL_SCALING);
                #pragma omp parallel for schedule(static)
                for (int ig = 0; ig < ng; ig++) {
                    double g = ctx_.gvec().gvec_cart(gvec_index_t::local(ig))[x];
                    fpw[ig] += std::complex<double>(-g * gpw[ig].imag(), g * gpw[ig].real());
                }
            }
            spfft.backward(reinterpret_cast<double const*>(&fpw[0]), SPFFT_PU_HOST);
            /* the gradient is not needed any more */
            fft::spfft_output(spfft, &grad(0, 0, is));
        }
        blocks([&](int i0, int n) {
            for (int is = 0; is < ns; is++) {
                #pragma omp simd
                for (int i = 0; i < n; i++) {
                    v_s(i0 + i, is) -= grad(i0 + i, 0, is);
                }
            }
            put_potential(i0, n, &rho_s(i0, 0), &rho_s(i0, ns - 1), &v_s(i0, 0), &v_s(i0, ns - 1));
        });
    }
}

template <typename T>
inline void
remove_high_pw(Simulation_context const& ctx__, Smooth_periodic_function<T>& f__)
{
    f__.fft_transform(-1);
    #pragma omp parallel for
    for (int ig = 0; ig < ctx__.gvec().count(); ig++) {
        if (ctx__.gvec().gvec_len(gvec_index_t::local(ig)) > ctx__.cfg().parameters().veff_pw_cutoff()) {
            f__.f_pw_local(ig) = 0;
        }
    }
    f__.fft_transform(1);
}

template <bool add_pseudo_core__>
void
Potential::xc(Density const& density__)
{
    PROFILE("sirius::Potential::xc");

    if (!ctx_.full_potential() && !xc_func_.empty() && xc_in_blocks() &&
        bool(ctx_.cb().external_xc_) == external_xc_registered_) {
        xc_rg_blocks<add_pseudo_core__>(density__);
        return;
    }

    /* zero all fields */
    xc_potential_->zero();
    xc_energy_density_->zero();

    for (int i = 0; i < ctx_.num_mag_dims(); i++) {
        effective_magnetic_field(i).zero();
    }
    if (bool(ctx_.cb().external_xc_) != external_xc_registered_) {
        RTE_THROW("external XC registration cannot change during SCF");
    }
    if (external_xc_registered_) {
        xc_external(density__);
        return;
    }
    if (kinetic_potential_) {
        kinetic_potential_->zero();
        xc_rg_meta(density__);
        return;
    }
    /* quick return */
    if (xc_func_.size() == 0) {
        return;
    }

    auto use_lapl = this->ctx_.cfg().settings().xc_use_lapl();

    if (ctx_.full_potential()) {
        xc_mt(density__, use_lapl);
    }

    if (ctx_.num_spins() == 1) {
        xc_rg_nonmagnetic<add_pseudo_core__>(density__, use_lapl, false);
    } else {
        xc_rg_magnetic<add_pseudo_core__>(density__, use_lapl, false);
    }

    if (ctx_.cfg().parameters().veff_pw_cutoff() > 0) {
        for (int j = 0; j < ctx_.num_mag_dims(); j++) {
            remove_high_pw(ctx_, effective_magnetic_field(j).rg());
        }
        remove_high_pw(ctx_, xc_potential_->rg());
        remove_high_pw(ctx_, xc_energy_density_->rg());
    }

    if (env::print_hash()) {
        auto h = xc_energy_density_->rg().hash_f_rg();
        print_hash("Exc", h, ctx_.out());
    }
}

template <bool add_pseudo_core__>
void
Potential::xc_vdw_stress(Density const& density__)
{
    bool has_vdw = false;
    vdw_stress_kernel_.zero();
    vdw_stress_potential_.zero();
    vdw_stress_gradient_.zero();
    /* loop over XC functionals */
    for (auto& ixc : xc_func_) {
        if (ixc.is_vdw()) {
            has_vdw = true;
        }
    }

    auto use_lapl = this->ctx_.cfg().settings().xc_use_lapl();

    /* quick return */
    if ((xc_func_.size() == 0) || (has_vdw == false)) {
        return;
    }

    if (ctx_.num_spins() == 1) {
        xc_rg_nonmagnetic<add_pseudo_core__>(density__, use_lapl, true);
    } else {
        xc_rg_magnetic<add_pseudo_core__>(density__, use_lapl, true);
    }
}

// explicit instantiation
template void
Potential::xc_rg_nonmagnetic<true>(Density const&, bool, const bool);
template void
Potential::xc_rg_nonmagnetic<false>(Density const&, bool, const bool);
template void
Potential::xc_rg_magnetic<true>(Density const&, bool, const bool);
template void
Potential::xc_rg_magnetic<false>(Density const&, bool, const bool);
template void
Potential::xc<true>(Density const&);
template void
Potential::xc<false>(Density const&);
template void
Potential::xc_vdw_stress<true>(Density const&);
template void
Potential::xc_vdw_stress<false>(Density const&);

} // namespace sirius
