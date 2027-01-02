/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file hamiltonian.cpp
 *
 *  \brief Contains definition of sirius::Hamiltonian0 class.
 */

#include <memory>
#include "potential/potential.hpp"
#include "lapw/interstitial_functions.hpp"
#include "local_operator.hpp"
#include "hamiltonian.hpp"
#include "lapw/kinetic_density.hpp"

namespace sirius {

// TODO: radial integrals for the potential should be computed here; the problem is that they also can be set
//       externally by the host code

/// Generate radial Hamiltonian and effective magnetic field integrals
/** Hamiltonian operator has the following representation inside muffin-tins:
 *  \f[
 *      \hat H = -\frac{1}{2}\nabla^2 + \sum_{\ell m} V_{\ell m}(r) R_{\ell m}(\hat {\bf r}) =
 *        \underbrace{-\frac{1}{2} \nabla^2+V_{00}(r)R_{00}}_{H_{s}(r)} +\sum_{\ell=1} \sum_{m=-\ell}^{\ell}
 *         V_{\ell m}(r) R_{\ell m}(\hat {\bf r}) = \sum_{\ell m} \widetilde V_{\ell m}(r) R_{\ell m}(\hat {\bf r})
 *  \f]
 *  where
 *  \f[
 *      \widetilde V_{\ell m}(r) = \left\{ \begin{array}{ll}
 *        \frac{H_{s}(r)}{R_{00}} & \ell = 0 \\
 *        V_{\ell m}(r) & \ell > 0 \end{array} \right.
 *  \f]
 */
auto
generate_h_L(Atom_type const& type__, lapw_radial_basis_t const& rb__,
             std::vector<Spheric_function_set<double, atom_index_t>*> const& vns__, int ia__, bool parallel_lm__)
{
    int lmax_pot     = type__.parameters().lmax_pot();
    int lmmax        = sf::lmmax(lmax_pot);
    int nmtp         = type__.num_mt_points();
    int nrf          = type__.indexr().size();
    int num_mag_dims = type__.parameters().num_mag_dims();

    mdarray<double, 4> h_L({lmmax, num_mag_dims + 1, nrf, nrf});
    h_L.zero();

    std::array<int, 3> idx_map({1, 0, 0});
    if (num_mag_dims == 3) {
        idx_map = std::array<int, 3>({3, 1, 2});
    }

    auto l_by_lm = sf::l_by_lm(lmax_pot);

    //if (type__.parameters().cfg().settings().simple_lapw_ri()) {
    if (true) {
        auto const& grid = type__.radial_grid();
        auto weights     = Spline<double>(grid).integration_weights();
        // The interpolated nodal product includes the radial volume factor.
        for (int ir = 0; ir < nmtp; ir++) {
            weights[ir] *= grid.x(ir) * grid.x(ir);
        }
        auto radial_integral = [&](int lm, int i1, int i2, int component) {
            auto const& field = (*vns__[component])[ia__];
            double sum{0};
            for (int ir = 0; ir < nmtp; ir++) {
                sum += field(lm, ir) * rb__.radial_functions_(ir, i1, 0) * rb__.radial_functions_(ir, i2, 0) *
                       weights[ir];
            }
            return sum;
        };

        #pragma omp parallel for if (parallel_lm__)
        for (int lm = 0; lm < lmmax; lm++) {
            int l = l_by_lm[lm];

            for (int i2 = 0; i2 < type__.indexr().size(); i2++) {
                int l2 = type__.indexr(i2).am.l();
                for (int i1 = 0; i1 <= i2; i1++) {
                    int l1 = type__.indexr(i1).am.l();
                    if ((l + l1 + l2) % 2 == 0) {
                        if (lm) {
                            h_L(lm, 0, i1, i2) = h_L(lm, 0, i2, i1) = radial_integral(lm, i1, i2, 0);
                        } else {
                            /* copy spherical part */
                            h_L(lm, 0, i1, i2) = rb__.h_spherical_integrals_(i1, i2);
                            h_L(lm, 0, i2, i1) = rb__.h_spherical_integrals_(i2, i1);
                        }
                        for (int j = 0; j < num_mag_dims; j++) {
                            h_L(lm, 1 + j, i1, i2) = h_L(lm, 1 + j, i2, i1) = radial_integral(lm, i1, i2, idx_map[j]);
                        }
                    }
                }
            }
        }
    } else {
        //        splindex_block<> spl_lm(lmmax, n_blocks(comm__.size()), block_id(comm__.rank()));
        //
        //        /* copy radial functions to spline objects */
        //        std::vector<Spline<double>> rf_spline(nrf);
        //        #pragma omp parallel for
        //        for (int i = 0; i < nrf; i++) {
        //            rf_spline[i] = Spline<double>(type().radial_grid());
        //            for (int ir = 0; ir < nmtp; ir++) {
        //                rf_spline[i](ir) = symmetry_class().radial_function(ir, i);
        //            }
        //        }
        //
        //        /* copy effective potential components to spline objects */
        //        std::vector<Spline<double>> v_spline(lmmax * (1 + num_mag_dims));
        //        #pragma omp parallel for
        //        for (int lm = 0; lm < lmmax; lm++) {
        //            v_spline[lm] = Spline<double>(type().radial_grid());
        //            for (int ir = 0; ir < nmtp; ir++) {
        //                v_spline[lm](ir) = veff_(lm, ir);
        //            }
        //
        //            for (int j = 0; j < num_mag_dims; j++) {
        //                v_spline[lm + (j + 1) * lmmax] = Spline<double>(type().radial_grid());
        //                for (int ir = 0; ir < nmtp; ir++) {
        //                    v_spline[lm + (j + 1) * lmmax](ir) = beff_[j](lm, ir);
        //                }
        //            }
        //        }
        //
        //        /* interpolate potential multiplied by a radial function */
        //        std::vector<Spline<double>> vrf_spline(lmmax * nrf * (1 + num_mag_dims));
        //
        //        auto& idx_ri = type().idx_radial_integrals();
        //
        //        mdarray<double, 1> result({idx_ri.size(1)});
        //
        //        if (pu__ == device_t::GPU) {
        //#if defined(SIRIUS_GPU)
        //            auto& rgrid    = type().radial_grid();
        //            auto& rf_coef  = type().rf_coef();
        //            auto& vrf_coef = type().vrf_coef();
        //
        //            PROFILE_START("sirius::Atom::generate_radial_integrals|interp");
        //            #pragma omp parallel
        //            {
        //                #pragma omp for
        //                for (int i = 0; i < nrf; i++) {
        //                    rf_spline[i].interpolate();
        //                    std::copy(rf_spline[i].coeffs().at(memory_t::host),
        //                              rf_spline[i].coeffs().at(memory_t::host) + nmtp * 4, rf_coef.at(memory_t::host, 0, 0, i));
        //                    // cuda_async_copy_to_device(rf_coef.at<GPU>(0, 0, i), rf_coef.at<CPU>(0, 0, i), nmtp * 4 *
        //                    // sizeof(double), tid);
        //                }
        //                #pragma omp for
        //                for (int i = 0; i < lmmax * (1 + num_mag_dims); i++) {
        //                    v_spline[i].interpolate();
        //                }
        //            }
        //            rf_coef.copy_to(memory_t::device, acc::stream_id(-1));
        //
        //            #pragma omp parallel for
        //            for (int lm = 0; lm < lmmax; lm++) {
        //                for (int i = 0; i < nrf; i++) {
        //                    for (int j = 0; j < num_mag_dims + 1; j++) {
        //                        int idx         = lm + lmmax * i + lmmax * nrf * j;
        //                        vrf_spline[idx] = rf_spline[i] * v_spline[lm + j * lmmax];
        //                        std::memcpy(vrf_coef.at(memory_t::host, 0, 0, idx), vrf_spline[idx].coeffs().at(memory_t::host),
        //                                    nmtp * 4 * sizeof(double));
        //                        // cuda_async_copy_to_device(vrf_coef.at<GPU>(0, 0, idx), vrf_coef.at<CPU>(0, 0, idx), nmtp * 4
        //                        // *sizeof(double), tid);
        //                    }
        //                }
        //            }
        //            vrf_coef.copy_to(memory_t::device);
        //            PROFILE_STOP("sirius::Atom::generate_radial_integrals|interp");
        //
        //            result.allocate(memory_t::device);
        //            spline_inner_product_gpu_v3(idx_ri.at(memory_t::device), (int)idx_ri.size(1), nmtp,
        //                                        rgrid.x().at(memory_t::device), rgrid.dx().at(memory_t::device),
        //                                        rf_coef.at(memory_t::device), vrf_coef.at(memory_t::device),
        //                                        result.at(memory_t::device));
        //            acc::sync();
        //            // if (type().parameters().control().print_performance_) {
        //            //     double tval = t2.stop();
        //            //     DUMP("spline GPU integration performance: %12.6f GFlops",
        //            //          1e-9 * double(idx_ri.size(1)) * nmtp * 85 / tval);
        //            // }
        //            result.copy_to(memory_t::host);
        //            result.deallocate(memory_t::device);
        //#endif
        //        }
        //        if (pu__ == device_t::CPU) {
        //            PROFILE_START("sirius::Atom::generate_radial_integrals|interp");
        //            #pragma omp parallel
        //            {
        //                #pragma omp for
        //                for (int i = 0; i < nrf; i++) {
        //                    rf_spline[i].interpolate();
        //                }
        //                #pragma omp for
        //                for (int i = 0; i < lmmax * (1 + num_mag_dims); i++) {
        //                    v_spline[i].interpolate();
        //                }
        //
        //                #pragma omp for
        //                for (int lm = 0; lm < lmmax; lm++) {
        //                    for (int i = 0; i < nrf; i++) {
        //                        for (int j = 0; j < num_mag_dims + 1; j++) {
        //                            vrf_spline[lm + lmmax * i + lmmax * nrf * j] = rf_spline[i] * v_spline[lm + j * lmmax];
        //                        }
        //                    }
        //                }
        //            }
        //            PROFILE_STOP("sirius::Atom::generate_radial_integrals|interp");
        //
        //            PROFILE("sirius::Atom::generate_radial_integrals|inner");
        //            #pragma omp parallel for
        //            for (int j = 0; j < (int)idx_ri.size(1); j++) {
        //                result(j) = inner(rf_spline[idx_ri(0, j)], vrf_spline[idx_ri(1, j)], 2);
        //            }
        //            // if (type().parameters().control().print_performance_) {
        //            //     double tval = t2.stop();
        //            //     DUMP("spline CPU integration performance: %12.6f GFlops",
        //            //          1e-9 * double(idx_ri.size(1)) * nmtp * 85 / tval);
        //            // }
        //        }
        //
        //        int n{0};
        //        for (int lm = 0; lm < lmmax; lm++) {
        //            int l = l_by_lm[lm];
        //
        //            for (int i2 = 0; i2 < type().indexr().size(); i2++) {
        //                int l2 = type().indexr(i2).am.l();
        //                for (int i1 = 0; i1 <= i2; i1++) {
        //                    int l1 = type().indexr(i1).am.l();
        //                    if ((l + l1 + l2) % 2 == 0) {
        //                        if (lm) {
        //                            h_radial_integrals_(lm, i1, i2) = h_radial_integrals_(lm, i2, i1) = result(n++);
        //                        } else {
        //                            h_radial_integrals_(0, i1, i2) = symmetry_class().h_spherical_integral(i1, i2);
        //                            h_radial_integrals_(0, i2, i1) = symmetry_class().h_spherical_integral(i2, i1);
        //                        }
        //                        for (int j = 0; j < num_mag_dims; j++) {
        //                            b_radial_integrals_(lm, i1, i2, j) = b_radial_integrals_(lm, i2, i1, j) = result(n++);
        //                        }
        //                    }
        //                }
        //            }
        //        }
        //
    }
    return h_L;
}

/** Compute the following kinds of sums for different components of the Hamiltonian:
 *  \f[
 *      \sum_{L_3} \langle Y_{L_1} u_{\ell_1 \nu_1} | R_{L_3} h_{L_3} | Y_{L_2} u_{\ell_2 \nu_2} \rangle =
 *      \sum_{L_3} \langle u_{\ell_1 \nu_1} | h_{L_3} | u_{\ell_2 \nu_2} \rangle
 *                 \langle Y_{L_1} | R_{L_3} | Y_{L_2} \rangle
 *  \f]
 *
 *  For the non-collinear case, up-dn block corresponds to Bx - i By and dn-up block corresponds to Bx + i By
 */
template <int N>
auto
radial_integrals_sum_L3(std::array<std::complex<double>, N> const& coefficients__, double const* h_L__, int ld__,
                        std::vector<gaunt_L3<std::complex<double>>> const& gnt__)
{
    static_assert(N == 1 || N == 2 || N == 4, "wrong size of coefficients array");
    std::complex<double> result{0};

    for (auto const& g : gnt__) {
        if (g.lm3 >= ld__) {
            break;
        }
        std::complex<double> z{0};

        for (int j = 0; j < N; j++) {
            z += coefficients__[j] * h_L__[g.lm3 + j * ld__];
        }
        result += z * g.coef;
    }
    return result;
}

//template <typename T>
//Hamiltonian0<T>::Hamiltonian0(Potential& potential__)
//    : ctx_(potential__.ctx())
//    , potential_(&potential__)
//    , unit_cell_(potential__.ctx().unit_cell())
//{
//    PROFILE("sirius::Hamiltonian0");
//
//    bool precompute_lapw__ = false;
//    bool update_lapw_rf__ = false;
//
//    local_op_ =
//            std::make_unique<Local_operator<T>>(ctx_, ctx_.spfft_coarse<T>(), ctx_.gvec_coarse_fft_sptr(), potential__);
//
//    if (!ctx_.full_potential()) {
//        d_op_ = std::make_unique<D_operator<T>>(potential__);
//        q_op_ = std::make_unique<Q_operator<T>>(ctx_);
//    }
//    if (ctx_.full_potential()) {
//        if (precompute_lapw__) {
//            if (ctx_.cfg().iterative_solver().type() == "exact") {
//                this->generate_pw_coefs(potential__);
//            }
//            potential_->update_atomic_potential();
//            if (update_lapw_rf__) {
//                ctx_.unit_cell().generate_radial_functions(ctx_.out());
//            }
//            ctx_.unit_cell().generate_radial_integrals();
//        }
//        auto pu = ctx_.processing_unit();
//
//        hmt_ = std::vector<mdarray<std::complex<T>, 3>>(ctx_.unit_cell().num_atoms());
//        for (int ia = 0; ia < ctx_.unit_cell().num_atoms(); ia++) {
//            auto& atom = ctx_.unit_cell().atom(ia);
//            auto& type = atom.type();
//
//            int nmt  = type.mt_basis_size();
//            hmt_[ia] = mdarray<std::complex<T>, 3>({nmt, nmt, ctx_.num_mag_dims() + 1}, mdarray_label("hmt"));
//        }
//
//        struct mt_constraint_t
//        {
//            int l;
//            std::vector<std::vector<std::vector<double>>> matrix;
//        };
//
//        /* each atom might have several constraints */
//        std::vector<std::vector<mt_constraint_t>> mt_constraints;
//        if (ctx_.hubbard_constrained_calculation() && ctx_.num_mag_dims() == 1 &&
//            !ctx_.cfg().control().use_second_variation() &&
//            ctx_.num_constraints_applied() < ctx_.cfg().hubbard().constraint().maxiter()) {
//
//            mt_constraints = std::vector<std::vector<mt_constraint_t>>(ctx_.unit_cell().num_atoms());
//
//            for (int i = 0; i < ctx_.cfg().hubbard().constraint().local().size(); i++) {
//                auto const& constraint = ctx_.cfg().hubbard().constraint().local(i);
//                int ia                 = constraint.atom_index();
//                int l                  = constraint.l();
//                if (ia < 0 || ia >= ctx_.unit_cell().num_atoms()) {
//                    RTE_THROW("wrong atom index in local Hubbard constraint");
//                }
//                if (l < 0) {
//                    RTE_THROW("wrong angular momentum in local Hubbard constraint");
//                }
//
//                int mmax = 2 * l + 1;
//
//                auto matrix = constraint.occupancy();
//
//                for (auto const& spin_block : matrix) {
//                    if (static_cast<int>(spin_block.size()) != mmax) {
//                        RTE_THROW("wrong number of rows in local Hubbard constraint");
//                    }
//                    for (auto const& row : spin_block) {
//                        if (static_cast<int>(row.size()) != mmax) {
//                            RTE_THROW("wrong number of columns in local Hubbard constraint");
//                        }
//                    }
//                }
//                mt_constraints[ia].push_back({l, std::move(matrix)});
//            }
//            ctx_.num_constraints_applied(1);
//        }
//
//        #pragma omp parallel for
//        for (int ia = 0; ia < ctx_.unit_cell().num_atoms(); ia++) {
//            auto& atom = ctx_.unit_cell().atom(ia);
//            auto& type = atom.type();
//
//            int nmt = type.mt_basis_size();
//
//            /* compute muffin-tin Hamiltonian */
//            for (int j2 = 0; j2 < nmt; j2++) {
//                int lm2    = type.indexb(j2).lm;
//                int idxrf2 = type.indexb(j2).idxrf;
//                for (int j1 = 0; j1 < nmt; j1++) {
//                    int lm1    = type.indexb(j1).lm;
//                    int idxrf1 = type.indexb(j1).idxrf;
//                    switch (ctx_.num_mag_dims()) {
//                        case 3: {
//                            // spin-block index is consistent with non-local pseudopotential operator
//                            // 0: V - Bz
//                            // 1: V + Bz
//                            // 2: Bx - i By
//                            // 3: Bx + i By
//
//                            // Bx - i By
//                            hmt_[ia](j1, j2, 2) = atom.radial_integrals_sum_L3<4>(
//                                    {0, 0, 1, -1}, idxrf1, idxrf2, type.gaunt_coefs().gaunt_vector(lm1, lm2));
//                            // Bx + i By
//                            hmt_[ia](j1, j2, 3) = atom.radial_integrals_sum_L3<4>(
//                                    {0, 0, 1, 1}, idxrf1, idxrf2, type.gaunt_coefs().gaunt_vector(lm1, lm2));
//                        }
//                        case 1: {
//                            if (ctx_.cfg().control().use_second_variation()) {
//                                hmt_[ia](j1, j2, 0) = atom.radial_integrals_sum_L3<2>(
//                                        {1, 0}, idxrf1, idxrf2, type.gaunt_coefs().gaunt_vector(lm1, lm2));
//                                hmt_[ia](j1, j2, 1) = atom.radial_integrals_sum_L3<2>(
//                                        {0, 1}, idxrf1, idxrf2, type.gaunt_coefs().gaunt_vector(lm1, lm2));
//                            } else {
//                                hmt_[ia](j1, j2, 0) = atom.radial_integrals_sum_L3<2>(
//                                        {1, 1}, idxrf1, idxrf2, type.gaunt_coefs().gaunt_vector(lm1, lm2));
//                                hmt_[ia](j1, j2, 1) = atom.radial_integrals_sum_L3<2>(
//                                        {1, -1}, idxrf1, idxrf2, type.gaunt_coefs().gaunt_vector(lm1, lm2));
//
//                                if (!mt_constraints.empty()) {
//                                    /* add constraints */
//                                    int l1 = type.indexb(j1).am.l();
//                                    int l2 = type.indexb(j2).am.l();
//                                    for (auto const& constraint : mt_constraints[ia]) {
//                                        if (l1 == constraint.l && l2 == constraint.l) {
//                                            int m1     = type.indexb(j1).m;
//                                            int m2     = type.indexb(j2).m;
//                                            int order1 = type.indexb(j1).order;
//                                            int order2 = type.indexb(j2).order;
//                                            double ori = atom.symmetry_class().o_radial_integral(constraint.l, order1,
//                                                                                                 order2);
//                                            for (int ispn = 0; ispn < ctx_.num_spins(); ispn++) {
//                                                hmt_[ia](j1, j2, ispn) +=
//                                                        constraint.matrix[ispn][constraint.l + m1][constraint.l + m2] *
//                                                        ori;
//                                            }
//                                        }
//                                    }
//                                }
//                            }
//                            break;
//                        }
//                        case 0: {
//                            hmt_[ia](j1, j2, 0) = atom.radial_integrals_sum_L3<1>(
//                                    {1}, idxrf1, idxrf2, type.gaunt_coefs().gaunt_vector(lm1, lm2));
//                        }
//                    }
//                }
//            }
//        }
//        if (pu == device_t::GPU) {
//            for (int ia = 0; ia < ctx_.unit_cell().num_atoms(); ia++) {
//                hmt_[ia].allocate(memory_t::device).copy_to(memory_t::device);
//            }
//        }
//    }
//}

template <typename T>
Hamiltonian0<T>::Hamiltonian0(Potential& potential__, std::shared_ptr<LAPW_radial_basis> lapw_basis__)
    : ctx_(potential__.ctx())
    , potential_(&potential__)
    , lapw_basis_(lapw_basis__)
    , unit_cell_(potential__.ctx().unit_cell())
{
    PROFILE("sirius::Hamiltonian0");

    local_op_ =
            std::make_unique<Local_operator<T>>(ctx_, ctx_.spfft_coarse<T>(), ctx_.gvec_coarse_fft_sptr(), potential__);

    if (!ctx_.full_potential()) {
        d_op_ = std::make_unique<D_operator<T>>(potential__);
        q_op_ = std::make_unique<Q_operator<T>>(ctx_);
        if (ctx_.cfg().iterative_solver().type() == "exact") {
            this->generate_pw_coefs(potential__);
        }
    } else {
        if (!lapw_basis__) {
            RTE_THROW("LAPW radial basis is not provided");
        }

        if (ctx_.cfg().iterative_solver().type() == "exact" || !ctx_.cfg().control().use_second_variation()) {
            this->generate_pw_coefs(potential__);
        }

        auto pu = ctx_.processing_unit();

        hmt_ = std::vector<mdarray<std::complex<T>, 3>>(ctx_.unit_cell().num_atoms());
        for (int ia = 0; ia < ctx_.unit_cell().num_atoms(); ia++) {
            auto& atom = ctx_.unit_cell().atom(ia);
            auto& type = atom.type();

            int nmt  = type.mt_basis_size();
            hmt_[ia] = mdarray<std::complex<T>, 3>({nmt, nmt, ctx_.num_mag_dims() + 1}, mdarray_label("hmt"));
        }

        struct mt_constraint_t
        {
            int l;
            std::vector<std::vector<std::vector<double>>> matrix;
        };

        /* each atom might have several constraints */
        std::vector<std::vector<mt_constraint_t>> mt_constraints;
        if (ctx_.hubbard_constrained_calculation() && ctx_.num_mag_dims() == 1 &&
            !ctx_.cfg().control().use_second_variation() &&
            ctx_.num_constraints_applied() < ctx_.cfg().hubbard().constraint().maxiter()) {

            mt_constraints = std::vector<std::vector<mt_constraint_t>>(ctx_.unit_cell().num_atoms());

            for (int i = 0; i < ctx_.cfg().hubbard().constraint().local().size(); i++) {
                auto const& constraint = ctx_.cfg().hubbard().constraint().local(i);
                int ia                 = constraint.atom_index();
                int l                  = constraint.l();
                if (ia < 0 || ia >= ctx_.unit_cell().num_atoms()) {
                    RTE_THROW("wrong atom index in local Hubbard constraint");
                }
                if (l < 0) {
                    RTE_THROW("wrong angular momentum in local Hubbard constraint");
                }

                int mmax = 2 * l + 1;

                auto matrix = constraint.occupancy();

                for (auto const& spin_block : matrix) {
                    if (static_cast<int>(spin_block.size()) != mmax) {
                        RTE_THROW("wrong number of rows in local Hubbard constraint");
                    }
                    for (auto const& row : spin_block) {
                        if (static_cast<int>(row.size()) != mmax) {
                            RTE_THROW("wrong number of columns in local Hubbard constraint");
                        }
                    }
                }
                mt_constraints[ia].push_back({l, std::move(matrix)});
            }
            ctx_.num_constraints_applied(1);
        }

        auto vns = potential__.mt_components();
        PROFILE_START("sirius::Hamiltonian0|mt");
        int nat_loc = unit_cell_.spl_num_atoms().local_size();
        // Small cells have more matrix columns and harmonics than local atoms.
        bool parallel_atoms = nat_loc >= omp_get_max_threads();
        #pragma omp parallel for if (parallel_atoms)
        for (int ialoc = 0; ialoc < nat_loc; ialoc++) {
            auto aidx  = atom_index_t::local(ialoc);
            int ia     = unit_cell_.spl_num_atoms().global_index(aidx);
            auto& atom = ctx_.unit_cell().atom(ia);
            auto& type = atom.type();

            auto const& rb = lapw_basis__->radial_basis(atom_index_t::global(ia));

            auto h_L = generate_h_L(type, rb, vns, ia, !parallel_atoms);

            int nmt = type.mt_basis_size();

            /* compute muffin-tin Hamiltonian */
            #pragma omp parallel for if (!parallel_atoms)
            for (int j2 = 0; j2 < nmt; j2++) {
                int lm2    = type.indexb(j2).lm;
                int idxrf2 = type.indexb(j2).idxrf;
                for (int j1 = 0; j1 < nmt; j1++) {
                    int lm1             = type.indexb(j1).lm;
                    int idxrf1          = type.indexb(j1).idxrf;
                    auto const* h_L_ptr = h_L.at(memory_t::host, 0, 0, idxrf1, idxrf2);
                    auto const& gnt     = type.gaunt_coefs().gaunt_vector(lm1, lm2);
                    switch (ctx_.num_mag_dims()) {
                        case 3: {
                            // spin-block index is consistent with non-local pseudopotential operator
                            // 0: V - Bz
                            // 1: V + Bz
                            // 2: Bx - i By
                            // 3: Bx + i By

                            // Bx - i By
                            hmt_[ia](j1, j2, 2) = radial_integrals_sum_L3<4>(
                                    {0.0, 0.0, 1.0, std::complex<double>{0.0, -1.0}}, h_L_ptr, h_L.ld(), gnt);
                            // Bx + i By
                            hmt_[ia](j1, j2, 3) = radial_integrals_sum_L3<4>(
                                    {0.0, 0.0, 1.0, std::complex<double>{0.0, 1.0}}, h_L_ptr, h_L.ld(), gnt);
                        }
                        case 1: {
                            if (ctx_.cfg().control().use_second_variation()) {
                                hmt_[ia](j1, j2, 0) = radial_integrals_sum_L3<2>({1.0, 0.0}, h_L_ptr, h_L.ld(), gnt);
                                hmt_[ia](j1, j2, 1) = radial_integrals_sum_L3<2>({0.0, 1.0}, h_L_ptr, h_L.ld(), gnt);
                            } else {
                                hmt_[ia](j1, j2, 0) = radial_integrals_sum_L3<2>({1.0, 1.0}, h_L_ptr, h_L.ld(), gnt);
                                hmt_[ia](j1, j2, 1) = radial_integrals_sum_L3<2>({1.0, -1.0}, h_L_ptr, h_L.ld(), gnt);

                                if (!mt_constraints.empty()) {
                                    /* add constraints */
                                    int l1 = type.indexb(j1).am.l();
                                    int l2 = type.indexb(j2).am.l();
                                    for (auto const& constraint : mt_constraints[ia]) {
                                        if (l1 == constraint.l && l2 == constraint.l) {
                                            int m1     = type.indexb(j1).m;
                                            int m2     = type.indexb(j2).m;
                                            int order1 = type.indexb(j1).order;
                                            int order2 = type.indexb(j2).order;
                                            double ori = rb.o_radial_integral(constraint.l, order1, order2);
                                            for (int ispn = 0; ispn < ctx_.num_spins(); ispn++) {
                                                hmt_[ia](j1, j2, ispn) +=
                                                        constraint.matrix[ispn][constraint.l + m1][constraint.l + m2] *
                                                        ori;
                                            }
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        case 0: {
                            hmt_[ia](j1, j2, 0) = radial_integrals_sum_L3<1>({1.0}, h_L_ptr, h_L.ld(), gnt);
                        }
                    }
                }
            }
        }
        if (auto* xc = potential__.lapw_point_xc()) {
            for (auto it : unit_cell_.spl_num_atoms()) {
                auto const& type = unit_cell_.atom(it.i).type();
                auto const& rf   = lapw_basis().radial_basis(it.i).radial_functions_;
                auto op = lapw_kinetic_density_operator(type.radial_grid(), type.indexb(), rf, ctx_.lmax_rho());
                for (int s = 0; s < ctx_.num_spins(); ++s) {
                    auto const& fields = xc->local[it.i];
                    auto h             = op.matrix_elements_from_derivatives(fields[1][s], &fields[0][s], &rf);
                    for (int j = 0; j < type.mt_basis_size(); j++) {
                        for (int i = 0; i < type.mt_basis_size(); i++) {
                            hmt_[it.i](i, j, s) += static_cast<std::complex<T>>(h(i, j));
                        }
                    }
                }
            }
        }
        PROFILE_STOP("sirius::Hamiltonian0|mt");

        for (int ia = 0; ia < unit_cell_.num_atoms(); ia++) {
            int rank = unit_cell_.spl_num_atoms().location(typename atom_index_t::global(ia)).ib;
            unit_cell_.comm().bcast(hmt_[ia].at(memory_t::host), static_cast<int>(hmt_[ia].size()), rank);
            if (pu == device_t::GPU) {
                hmt_[ia].allocate(memory_t::device).copy_to(memory_t::device);
            }
        }
    }
}

template <typename T>
Hamiltonian0<T>::~Hamiltonian0()
{
}

template <typename T>
void
Hamiltonian0<T>::apply_hmt_to_apw(device_t pu__, int ia__, int ispn__, int ngv__,
                                  mdarray<std::complex<T>, 2> const& alm__, mdarray<std::complex<T>, 2>& halm__,
                                  int stream_id__) const
{
    auto& type = ctx_.unit_cell().atom(ia__).type();

    auto la  = (pu__ == device_t::CPU) ? la::lib_t::blas : la::lib_t::gpublas;
    auto mem = (pu__ == device_t::CPU) ? memory_t::host : memory_t::device;

    la::wrap(la).gemm('N', 'T', ngv__, type.mt_aw_basis_size(), type.mt_aw_basis_size(),
                      &la::constant<std::complex<T>>::one(), alm__.at(mem), alm__.ld(),
                      hmt_[ia__].at(mem, 0, 0, ispn__), hmt_[ia__].ld(), &la::constant<std::complex<T>>::zero(),
                      halm__.at(mem), halm__.ld(), acc::stream_id(stream_id__));
}

template <typename T>
void
Hamiltonian0<T>::add_o1mt_to_apw(Atom const& atom__, lapw_radial_basis_t const& rb__, int num_gkvec__,
                                 mdarray<std::complex<T>, 2>& alm__) const
{
    // TODO: optimize for the loop layout using blocks of G-vectors
    auto const& type = atom__.type();
    std::vector<std::complex<T>> alm(type.mt_aw_basis_size());
    std::vector<std::complex<T>> oalm(type.mt_aw_basis_size());
    for (int ig = 0; ig < num_gkvec__; ig++) {
        for (int j = 0; j < type.mt_aw_basis_size(); j++) {
            alm[j] = oalm[j] = alm__(ig, j);
        }
        for (int j = 0; j < type.mt_aw_basis_size(); j++) {
            int l     = type.indexb(j).am.l();
            int lm    = type.indexb(j).lm;
            int idxrf = type.indexb(j).idxrf;
            for (int order = 0; order < type.aw_order(l); order++) {
                int j1     = type.indexb().index_by_lm_order(lm, order);
                int idxrf1 = type.indexr().index_of(angular_momentum(l), order);
                oalm[j] += alm[j1] * rb__.o1_radial_integral(idxrf, idxrf1);
            }
        }
        for (int j = 0; j < type.mt_aw_basis_size(); j++) {
            alm__(ig, j) = oalm[j];
        }
    }
}

template <typename T>
void
Hamiltonian0<T>::apply_bmt(wf::Wave_functions<T>& psi__, std::vector<wf::Wave_functions<T>>& bpsi__) const
{
    for (auto it : psi__.spl_num_atoms()) {
        auto ia           = it.i;
        auto& atom        = unit_cell_.atom(ia);
        int mt_basis_size = atom.type().mt_basis_size();

        auto const& zm = hmt_[ia];

        /* compute bwf = B_z*|wf_j> */
        la::wrap(la::lib_t::blas)
                .hemm('L', 'U', mt_basis_size, ctx_.num_fv_states(), &la::constant<std::complex<T>>::one(),
                      zm.at(memory_t::host, 0, 0, 1), zm.ld(),
                      &psi__.mt_coeffs(0, it.li, wf::spin_index(0), wf::band_index(0)), psi__.ld(),
                      &la::constant<std::complex<T>>::zero(),
                      &bpsi__[0].mt_coeffs(0, it.li, wf::spin_index(0), wf::band_index(0)), bpsi__[0].ld());

        /* compute bwf = (B_x - iB_y)|wf_j> */
        if (bpsi__.size() == 3) {
            la::wrap(la::lib_t::blas)
                    .gemm('N', 'N', mt_basis_size, ctx_.num_fv_states(), mt_basis_size,
                          &la::constant<std::complex<T>>::one(), zm.at(memory_t::host, 0, 0, 2), zm.ld(),
                          &psi__.mt_coeffs(0, it.li, wf::spin_index(0), wf::band_index(0)), psi__.ld(),
                          &la::constant<std::complex<T>>::zero(),
                          &bpsi__[2].mt_coeffs(0, it.li, wf::spin_index(0), wf::band_index(0)), bpsi__[2].ld());
        }
    }
}

template <typename T>
void
Hamiltonian0<T>::apply_so_correction(wf::Wave_functions<T>& psi__, std::vector<wf::Wave_functions<T>>& hpsi__) const
{
    PROFILE("sirius::Hamiltonian0::apply_so_correction");

    RTE_ASSERT(hpsi__.size() == 3);

    wf::spin_index s(0);

    for (auto it : psi__.spl_num_atoms()) {
        auto ia        = it.i;
        auto const& rb = lapw_basis_->radial_basis(it.i);
        auto& atom     = unit_cell_.atom(ia);
        auto a         = it.li;

        for (int l = 0; l <= atom.type().lmax_apw(); l++) {
            /* number of radial functions for this l */
            int nrf = atom.type().indexr().max_order(l);

            for (int order1 = 0; order1 < nrf; order1++) {
                for (int order2 = 0; order2 < nrf; order2++) {
                    T sori = rb.so_radial_integral(l, order1, order2);

                    for (int m = -l; m <= l; m++) {
                        int idx1 = atom.type().indexb_by_l_m_order(l, m, order1);
                        int idx2 = atom.type().indexb_by_l_m_order(l, m, order2);
                        int idx3 = (m + l != 0) ? atom.type().indexb_by_l_m_order(l, m - 1, order2) : 0;
                        // int idx4 = (m - l != 0) ? atom.type().indexb_by_l_m_order(l, m + 1, order2) : 0;

                        for (int ist = 0; ist < ctx_.num_fv_states(); ist++) {
                            wf::band_index b(ist);
                            auto z1 = psi__.mt_coeffs(idx2, a, s, b) * T(m) * sori;
                            /* u-u part */
                            hpsi__[0].mt_coeffs(idx1, a, s, b) += z1;
                            /* d-d part */
                            hpsi__[1].mt_coeffs(idx1, a, s, b) -= z1;
                            /* apply L_{-} operator; u-d part */
                            if (m + l) {
                                hpsi__[2].mt_coeffs(idx1, a, s, b) +=
                                        psi__.mt_coeffs(idx3, a, s, b) * sori * std::sqrt(T(l * (l + 1) - m * (m - 1)));
                            }
                            /* for the d-u part */
                            ///* apply L_{+} operator */
                            // if (m - l) {
                            //    hpsi[3].mt_coeffs(0).prime().at(memory_t::host, offset + idx1, ist) +=
                            //        fv_states__.mt_coeffs(0).prime().at(memory_t::host, offset + idx4, ist) *
                            //            sori * std::sqrt(double(l * (l + 1) - m * (m + 1)));
                            //}
                        }
                    }
                }
            }
        }
    }
}

template <typename T>
void
Hamiltonian0<T>::generate_pw_coefs(Potential const& potential__)
{
    PROFILE("sirius::Hamiltonian0::generate_pw_coefs");

    if (!ctx_.full_potential()) {
        // These gathers involve all context ranks, including ranks with no k-point.
        auto gather = [&](auto const& scalar, auto const* magnetic, auto& dest) {
            dest   = mdarray<std::complex<T>, 2>({ctx_.gvec().num_gvec(), ctx_.num_spins()});
            auto v = scalar.gather_f_pw();
            std::vector<std::complex<double>> b;
            if (magnetic) {
                b = magnetic->gather_f_pw();
            }
            for (int s = 0; s < ctx_.num_spins(); s++) {
                for (int ig = 0; ig < ctx_.gvec().num_gvec(); ig++) {
                    dest(ig, s) = static_cast<std::complex<T>>(v[ig] + (b.empty() ? 0.0 : double(1 - 2 * s) * b[ig]));
                }
            }
        };
        gather(potential__.effective_potential().rg(),
               ctx_.num_mag_dims() == 1 ? &potential__.effective_magnetic_field(0).rg() : nullptr, veff_pw_);
        if (potential__.has_kinetic_potential()) {
            auto const& t = potential__.kinetic_potential();
            gather(t.scalar().rg(), ctx_.num_mag_dims() == 1 ? &t.vector(0).rg() : nullptr, vtau_pw_);
        }
        return;
    }

    switch (ctx_.valence_relativity()) {
        case relativity_t::iora: {
            rm2_inv_pw_ = mdarray<std::complex<T>, 1>({ctx_.gvec().num_gvec()});
        }
        case relativity_t::zora: {
            rm_inv_pw_ = mdarray<std::complex<T>, 1>({ctx_.gvec().num_gvec()});
        }
        default: {
            if (ctx_.cfg().control().use_second_variation()) {
                veff_pw_ = mdarray<std::complex<T>, 2>({ctx_.gvec().num_gvec(), 1});
            } else {
                veff_pw_ = mdarray<std::complex<T>, 2>({ctx_.gvec().num_gvec(), ctx_.num_mag_dims() + 1});
            }
        }
    }

    int gv_count = this->ctx_.gvec_fft().count();

    auto& fft = ctx_.spfft<T>();

    /* temporaty output buffer */
    mdarray<std::complex<T>, 1> fpw_fft({gv_count});

    auto get_fft_result = [&](std::complex<T>* ptr) {
        fft.forward(device_t::CPU, reinterpret_cast<T*>(&fpw_fft[0]), spfft::ScalingType::Full);
        ctx_.gvec_fft().gather_pw_global(&fpw_fft[0], ptr);
    };

    switch (ctx_.valence_relativity()) {
        case relativity_t::iora: {
            auto m = interstitial_mass<2>(potential__);
            fft::spfft_input<T>(fft, m);
            get_fft_result(&rm2_inv_pw_[0]);
        }
        case relativity_t::zora: {
            auto m = interstitial_mass<1>(potential__);
            fft::spfft_input<T>(fft, m);
            get_fft_result(&rm_inv_pw_[0]);
        }
        default: {
        }
    }
    if (ctx_.cfg().control().use_second_variation() || ctx_.num_mag_dims() == 0) {
        auto v = interstitial_potential(potential__, 0);
        fft::spfft_input<T>(fft, v);
        get_fft_result(&veff_pw_[0]);
    } else {
        switch (ctx_.num_mag_dims()) {
            case 3: {
                // spin-block index always has this order
                // 0: V + Bz
                // 1: V - Bz
                // 2: Bx - i By
                // 3: Bx + i By
                auto v2 = interstitial_canonical_potential(potential__, std::complex<double>(0, -1));
                fft::spfft_input<T>(fft, v2);
                get_fft_result(&veff_pw_(0, 2));

                auto v3 = interstitial_canonical_potential(potential__, std::complex<double>(0, 1));
                fft::spfft_input<T>(fft, v3);
                get_fft_result(&veff_pw_(0, 3));
            }
            case 1: {
                auto v0 = interstitial_canonical_potential(potential__, 1.0);
                fft::spfft_input<T>(fft, v0);
                get_fft_result(&veff_pw_(0, 0));

                auto v1 = interstitial_canonical_potential(potential__, -1.0);
                fft::spfft_input<T>(fft, v1);
                get_fft_result(&veff_pw_(0, 1));
                break;
            }
            default: {
                break;
            }
        }
    }
    if (auto* xc = potential__.lapw_point_xc()) {
        // These covectors already contain only interstitial targets.
        vtau_pw_ = mdarray<std::complex<T>, 2>({ctx_.gvec().num_gvec(), ctx_.num_spins()});
        for (int s = 0; s < ctx_.num_spins(); s++) {
            auto v = xc->rho[s].gather_f_pw();
            auto t = xc->tau[s].gather_f_pw();
            for (int ig = 0; ig < ctx_.gvec().num_gvec(); ig++) {
                veff_pw_(ig, s) += static_cast<std::complex<T>>(v[ig]);
                vtau_pw_(ig, s) = static_cast<std::complex<T>>(t[ig]);
            }
        }
    }
}

template class Hamiltonian0<double>;
#ifdef SIRIUS_USE_FP32
template class Hamiltonian0<float>;
#endif

} // namespace sirius
