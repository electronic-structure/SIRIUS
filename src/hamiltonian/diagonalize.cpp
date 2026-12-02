/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file diagonalize.cpp
 *
 *  \brief Diagonalization of the Kohn-Sham Hamiltonian for all k-points and initialization of the subspace.
 *
 *  The iterative / exact solvers are instantiated only here.
 */

#include <iomanip>
#include <sstream>
#include "hamiltonian/diagonalize.hpp"
#include "hamiltonian/initialize_subspace.hpp"
#include "hamiltonian/diagonalize_fp.hpp"
#include "hamiltonian/diagonalize_pp.hpp"
#include "k_point/k_point_set.hpp"
#include "core/power.hpp"

namespace sirius {

template <typename T>
void
diagonalize_fp_kpoints(Hamiltonian0<T> const& H0__, K_point_set& kset__, double itsol_tol__);

template <typename T, typename F>
diagonalize_result_t
diagonalize(Hamiltonian0<T> const& H0__, K_point_set& kset__, double itsol_tol__, int itsol_num_steps__)
{
    PROFILE("sirius::diagonalize");
    power::Profile p1("diagonalize");

    auto& ctx = H0__.ctx();
    print_memory_usage(ctx.out(), FILE_LINE);

    diagonalize_result_t result;

    auto& itso = ctx.cfg().iterative_solver();

    double empy_tol{itsol_tol__};
    if (itso.type() == "davidson") {
        empy_tol =
                std::max(itsol_tol__ * ctx.cfg().iterative_solver().tolerance_ratio(), itso.empty_states_tolerance());
        RTE_OUT(ctx.out(2)) << "iterative solver tolerance (occupied, empty): " << itsol_tol__ << " "
                            << itsol_tol__ + empy_tol << std::endl;
    }

    int num_dav_iter{0};
    bool converged{true};
    if (ctx.full_potential()) {
        diagonalize_fp_kpoints(H0__, kset__, itsol_tol__);
    } else {
        for (auto it : kset__.spl_num_kpoints()) {
            auto kp = kset__.get<T>(it.i);
            auto Hk = H0__(*kp);
            if (itso.type() == "exact") {
                if (ctx.gamma_point() || ctx.num_mag_dims() == 3) {
                    RTE_THROW("not implemented");
                }
                for (int ispn = 0; ispn < ctx.num_spins(); ispn++) {
                    diagonalize_pp_exact<T, std::complex<F>>(ispn, Hk, *kp);
                }
            } else {
                if (ctx.gamma_point() && (ctx.so_correction() == false)) {
                    result.davidson_result = diagonalize_pp<T, F>(Hk, *kp, itsol_tol__, empy_tol, itsol_num_steps__);
                } else {
                    result.davidson_result =
                            diagonalize_pp<T, std::complex<F>>(Hk, *kp, itsol_tol__, empy_tol, itsol_num_steps__);
                }
                num_dav_iter += result.davidson_result.niter;
                converged = converged & result.davidson_result.converged;
            }
        }
    }
    /* wait for all */
    ctx.comm().barrier();

    kset__.comm().allreduce(&num_dav_iter, 1);
    kset__.comm().allreduce<bool, mpi::op_t::land>(&converged, 1);
    ctx.num_itsol_steps(num_dav_iter);
    result.avg_num_iter = static_cast<double>(num_dav_iter) / kset__.num_kpoints();
    result.converged    = converged;
    if (!ctx.full_potential()) {
        RTE_OUT(ctx.out(2)) << "average number of iterations: " << result.avg_num_iter << std::endl;
    }

    /* synchronize eigen-values */
    kset__.sync_band<T, sync_band_t::energy>();

    if (ctx.verbosity() >= 2) {
        std::stringstream s;
        s << "Lowest band energies" << std::endl;
        int nbnd = std::min(ctx.cfg().control().num_bands_to_print(), ctx.num_bands());
        bool shorten{true};
        for (int ik = 0; ik < kset__.num_kpoints(); ik++) {
            bool do_print{true};
            if (kset__.num_kpoints() > 10) {
                if (ik >= 5 && ik < kset__.num_kpoints() - 5) {
                    do_print = false;
                }
            }
            if (do_print) {
                s << "ik:" << std::setw(5) << ik;
                for (int j = 0; j < nbnd; j++) {
                    s << ffmt(12, 6) << kset__.get<T>(ik)->band_energy(j, 0);
                }
                if (ctx.num_mag_dims() == 1) {
                    s << std::endl << "        ";
                    for (int j = 0; j < nbnd; j++) {
                        s << ffmt(12, 6) << kset__.get<T>(ik)->band_energy(j, 1);
                    }
                }
                s << std::endl;
            } else {
                if (shorten) {
                    s << "..." << std::endl;
                    shorten = false;
                }
            }
        }
        RTE_OUT(ctx.out(2)) << s.str();
    }
    print_memory_usage(ctx.out(), FILE_LINE);

    return result;
}

template <typename T>
void
initialize_subspace(K_point_set& kset__, Hamiltonian0<T>& H0__)
{
    PROFILE("sirius::initialize_subspace_kset");

    int N{0};

    auto& ctx = H0__.ctx();

    if (ctx.cfg().iterative_solver().init_subspace() == "lcao") {
        /* get the total number of atomic-centered orbitals */
        N = ctx.unit_cell().num_ps_atomic_wf().first;
    }

    for (auto it : kset__.spl_num_kpoints()) {
        auto kp = kset__.get<T>(it.i);
        auto Hk = H0__(*kp);
        if (ctx.gamma_point() && (ctx.so_correction() == false)) {
            initialize_subspace<T, T>(Hk, *kp, N);
        } else {
            initialize_subspace<T, std::complex<T>>(Hk, *kp, N);
        }
    }

    /* reset the energies for the iterative solver to do at least two steps */
    for (int ik = 0; ik < kset__.num_kpoints(); ik++) {
        for (int ispn = 0; ispn < ctx.num_spinors(); ispn++) {
            for (int i = 0; i < ctx.num_bands(); i++) {
                kset__.get<T>(ik)->band_energy(i, ispn, 0);
                kset__.get<T>(ik)->band_occupancy(i, ispn, ctx.max_occupancy());
            }
        }
    }
}

template diagonalize_result_t
diagonalize<double, double>(Hamiltonian0<double> const& H0__, K_point_set& kset__, double itsol_tol__,
                            int itsol_num_steps__);
template void
initialize_subspace<double>(K_point_set& kset__, Hamiltonian0<double>& H0__);
#if defined(SIRIUS_USE_FP32)
template diagonalize_result_t
diagonalize<float, float>(Hamiltonian0<float> const& H0__, K_point_set& kset__, double itsol_tol__,
                          int itsol_num_steps__);
template diagonalize_result_t
diagonalize<float, double>(Hamiltonian0<float> const& H0__, K_point_set& kset__, double itsol_tol__,
                           int itsol_num_steps__);
template void
initialize_subspace<float>(K_point_set& kset__, Hamiltonian0<float>& H0__);
#endif

} // namespace sirius
