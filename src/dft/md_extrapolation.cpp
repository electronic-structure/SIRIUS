/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file md_extrapolation.cpp
 *
 *  \brief Extrapolation of the electronic state between the steps of a molecular dynamics run.
 */

#include <algorithm>
#include <cmath>

#include "core/la/eigenproblem.hpp"
#include "core/la/linalg.hpp"
#include "dft/md_extrapolation.hpp"
#include "hamiltonian/hamiltonian.hpp"

namespace sirius {

namespace md {

namespace {

using state_t = LinearWfcExtrapolation::kp_state_t;

bool
is_supported(Simulation_context const& ctx__)
{
    return !ctx__.full_potential() && ctx__.cfg().parameters().precision_wf() == "fp64";
}

auto
make_wf(K_point<double>& kp__, memory_t mem__ = memory_t::host)
{
    auto& psi = kp__.spinor_wave_functions();
    return std::make_shared<wf::Wave_functions<double>>(kp__.gkvec_sptr(), psi.num_md(), psi.num_wf(), mem__);
}

/// Spin components of the independent blocks: up and dn blocks (collinear) or a single block of spinors.
auto
get_spin_range(Simulation_context const& ctx__, int ispn_step__)
{
    return ctx__.num_mag_dims() == 3 ? wf::spin_range(0, 2) : wf::spin_range(ispn_step__);
}

/// Compute C = op(A) * B for the local square matrices.
template <typename F>
void
multiply(char op__, la::dmatrix<F> const& A__, la::dmatrix<F> const& B__, la::dmatrix<F>& C__)
{
    int n = C__.num_rows();
    la::wrap(la::lib_t::blas)
            .gemm(op__, 'N', n, n, n, &la::constant<F>::one(), A__.at(memory_t::host), A__.ld(), B__.at(memory_t::host),
                  B__.ld(), &la::constant<F>::zero(), C__.at(memory_t::host), C__.ld());
}

template <typename F>
auto
diagonalize(la::dmatrix<F>& A__, la::dmatrix<F>& Z__)
{
    std::vector<double> eval(A__.num_rows());
    if (la::Eigensolver_lapack().solve(A__.num_rows(), A__, eval.data(), Z__)) {
        RTE_THROW("error in diagonalization");
    }
    return eval;
}

template <typename F>
void
store(Hamiltonian0<double> const& H0__, K_point<double>& kp__, state_t& state__)
{
    auto& ctx = H0__.ctx();
    auto mem  = ctx.processing_unit_memory_t();
    auto& psi = kp__.spinor_wave_functions();
    auto br   = wf::band_range(0, ctx.num_bands());

    state__.psi = make_wf(kp__);
    for (int is = 0; is < psi.num_sc().get(); is++) {
        wf::copy(memory_t::host, psi, wf::spin_index(is), br, *state__.psi, wf::spin_index(is), br);
    }

    for (int is = 0; is < ctx.num_spinors(); is++) {
        state__.energy.emplace_back(ctx.num_bands());
        for (int i = 0; i < ctx.num_bands(); i++) {
            state__.energy[is][i] = kp__.band_energy(i, is);
        }
    }

    if (!ctx.unit_cell().augment()) {
        state__.spsi = state__.psi;
        return;
    }

    state__.spsi = make_wf(kp__);
    auto g1      = state__.psi->memory_guard(mem, wf::copy_to::device);
    auto g2      = state__.spsi->memory_guard(mem, wf::copy_to::host);
    auto Hk      = H0__(kp__);
    for (int is = 0; is < ctx.num_spinors(); is++) {
        Hk.template apply_s<F>(get_spin_range(ctx, is), br, *state__.psi, *state__.spsi);
    }
}

/// Extrapolate a single k-point.
/** If the previous state is not provided, the current wave-functions are only re-orthonormalized. */
template <typename F>
void
extrapolate(Hamiltonian0<double> const& H0__, K_point<double>& kp__, state_t const& cur__, state_t const* prev__)
{
    auto& ctx     = H0__.ctx();
    auto& spla    = ctx.spla_context();
    auto mem      = ctx.processing_unit_memory_t();
    auto& psi     = kp__.spinor_wave_functions();
    const int nb  = ctx.num_bands();
    const auto br = wf::band_range(0, nb);

    /* non-orthogonal extrapolated wave-functions */
    auto phi       = prev__ ? make_wf(kp__) : cur__.psi;
    auto phi_guard = phi->memory_guard(mem, prev__ ? wf::copy_to::none : wf::copy_to::device);

    /* <Psi_{n-1} | S_{n-1} | Psi_{n}> */
    std::vector<la::dmatrix<F>> ovlp;

    if (prev__) {
        std::vector<double> two(nb, 2.0);
        std::vector<double> one(nb, 1.0);

        auto g1 = cur__.psi->memory_guard(mem, wf::copy_to::device);
        {
            auto g2 = prev__->spsi->memory_guard(mem, wf::copy_to::device);
            for (int is = 0; is < ctx.num_spinors(); is++) {
                ovlp.emplace_back(nb, nb);
                wf::inner(spla, mem, get_spin_range(ctx, is), *prev__->spsi, br, *cur__.psi, br, ovlp.back(), 0, 0);
            }
        }
        auto g3 = prev__->psi->memory_guard(mem, wf::copy_to::device);
        for (int is = 0; is < ctx.num_spinors(); is++) {
            auto sr = get_spin_range(ctx, is);
            for (auto s = sr.begin(); s != sr.end(); s++) {
                auto sp = phi->actual_spin_index(s);
                wf::transform(spla, mem, ovlp[is], 0, 0, -1.0, *prev__->psi, sp, br, 0.0, *phi, sp, br);
            }
            wf::axpby(mem, sr, br, two.data(), cur__.psi.get(), one.data(), phi.get());
        }
    }

    auto sphi       = make_wf(kp__);
    auto sphi_guard = sphi->memory_guard(mem);
    auto psi_guard  = psi.memory_guard(mem, wf::copy_to::host);
    auto Hk         = H0__(kp__);

    for (int is = 0; is < ctx.num_spinors(); is++) {
        auto sr = get_spin_range(ctx, is);

        /* metric of the extrapolated wave-functions at the new atomic positions */
        la::dmatrix<F> A(nb, nb);
        Hk.template apply_s<F>(sr, br, *phi, *sphi);
        wf::inner(spla, mem, sr, *phi, br, *sphi, br, A, 0, 0);

        /* Löwdin transformation U = A^{-1/2} = Z a^{-1/2} Z^{H} */
        la::dmatrix<F> Z(nb, nb);
        la::dmatrix<F> U(nb, nb);
        auto a = diagonalize(A, Z);
        /* without a change of S the eigen-values are between 1 and 4 */
        if (a[0] < 1e-3) {
            std::stringstream s;
            s << "extrapolated wave-functions are linearly dependent, smallest eigen-value of the overlap: " << a[0];
            RTE_THROW(s);
        }
        for (int j = 0; j < nb; j++) {
            for (int i = 0; i < nb; i++) {
                A(i, j) = Z(i, j) / std::sqrt(a[j]);
            }
        }
        la::wrap(la::lib_t::blas)
                .gemm('N', 'C', nb, nb, nb, &la::constant<F>::one(), A.at(memory_t::host), A.ld(), Z.at(memory_t::host),
                      Z.ld(), &la::constant<F>::zero(), U.at(memory_t::host), U.ld());

        auto e = cur__.energy[is];
        if (prev__) {
            /* setup the extrapolated subspace Hamiltonian */
            auto& O  = ovlp[is];
            auto& e1 = prev__->energy[is];
            la::dmatrix<F> OO(nb, nb);
            la::dmatrix<F> OEO(nb, nb);
            multiply('C', O, O, OO);
            for (int j = 0; j < nb; j++) {
                for (int i = 0; i < nb; i++) {
                    A(i, j) = e1[i] * O(i, j);
                }
            }
            multiply('C', O, A, OEO);
            for (int j = 0; j < nb; j++) {
                for (int i = 0; i < nb; i++) {
                    A(i, j) = 0.5 * (e[i] + e[j]) * OO(i, j) - OEO(i, j);
                }
                A(j, j) += e[j];
            }
            e = diagonalize(A, Z);
            /* combine orthogonalization and rotation to the eigen-states */
            multiply('N', U, Z, A);
        } else {
            std::copy(U.at(memory_t::host), U.at(memory_t::host) + U.ld() * nb, A.at(memory_t::host));
        }

        /* all ranks must use exactly the same transformation */
        kp__.comm().bcast(A.at(memory_t::host), A.ld() * nb, 0);
        kp__.comm().bcast(e.data(), nb, 0);

        for (auto s = sr.begin(); s != sr.end(); s++) {
            auto sp = psi.actual_spin_index(s);
            wf::transform(spla, mem, A, 0, 0, 1.0, *phi, sp, br, 0.0, psi, sp, br);
        }
        for (int i = 0; i < nb; i++) {
            kp__.band_energy(i, is, e[i]);
        }
    }
}

} // namespace

void
LinearWfcExtrapolation::push_back_history(K_point_set& kset__, Potential& potential__)
{
    PROFILE("sirius::md::push_back_history");

    auto& ctx = kset__.ctx();
    if (!is_supported(ctx)) {
        history_.clear();
        return;
    }

    Hamiltonian0<double> H0(potential__);

    std::map<int, kp_state_t> state;
    for (auto it : kset__.spl_num_kpoints()) {
        auto& kp = *kset__.get<double>(it.i);
        if (ctx.gamma_point()) {
            store<double>(H0, kp, state[it.i]);
        } else {
            store<std::complex<double>>(H0, kp, state[it.i]);
        }
    }

    history_.push_front(std::move(state));
    if (history_.size() > 2) {
        history_.pop_back();
    }
}

bool
LinearWfcExtrapolation::extrapolate(K_point_set& kset__, Density& density__, Potential& potential__) const
{
    PROFILE("sirius::md::extrapolate");

    auto& ctx = kset__.ctx();
    if (history_.empty() || !is_supported(ctx)) {
        return false;
    }

    {
        /* only S-operator is used here */
        Hamiltonian0<double> H0(potential__);
        for (auto it : kset__.spl_num_kpoints()) {
            auto& kp   = *kset__.get<double>(it.i);
            auto& cur  = history_.front().at(it.i);
            auto* prev = history_.size() > 1 ? &history_.back().at(it.i) : nullptr;
            if (ctx.gamma_point()) {
                md::extrapolate<double>(H0, kp, cur, prev);
            } else {
                md::extrapolate<std::complex<double>>(H0, kp, cur, prev);
            }
        }
    }

    kset__.sync_band<double, sync_band_t::energy>();
    kset__.find_band_occupancies<double>();
    density__.generate<double>(kset__, ctx.use_symmetry(), true, true);
    potential__.generate(density__, ctx.use_symmetry(), true);

    RTE_OUT(ctx.out(1)) << "initial guess from " << history_.size()
                        << " previous time step(s), Fermi energy : " << kset__.energy_fermi() << std::endl;
    return true;
}

} // namespace md

} // namespace sirius
