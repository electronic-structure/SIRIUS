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
#include "function3d/make_periodic_function.hpp"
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

/// Plane-wave coefficients of the superposition of atomic densities at the current atomic positions.
auto
atomic_density(Simulation_context const& ctx__)
{
    auto q        = ctx__.gvec().shells_len();
    auto const ff = ctx__.ri().ps_rho_->values(q, ctx__.comm());
    return make_periodic_function<true>(ctx__.unit_cell(), ctx__.gvec(), ctx__.phase_factors_t(), ff);
}

} // namespace

void
LinearDensityExtrapolation::push_back_history(Density const& density__)
{
    PROFILE("sirius::md::push_back_history|rho");

    auto& ctx          = density__.ctx();
    const double omega = ctx.unit_cell().omega();
    auto const rho_at  = atomic_density(ctx);

    state_t state;
    for (int j = 0; j < ctx.num_mag_dims() + 1; j++) {
        auto& f = density__.component(j).rg();
        std::vector<std::complex<double>> v(ctx.gvec().count());
        #pragma omp parallel for
        for (int ig = 0; ig < ctx.gvec().count(); ig++) {
            v[ig] = omega * (f.f_pw_local(ig) - (j == 0 ? rho_at[ig] : 0.0));
        }
        state.f_pw.push_back(std::move(v));
    }
    for (int ia = 0; ia < ctx.unit_cell().num_atoms(); ia++) {
        auto& dm = density__.density_matrix(ia);
        state.dm.emplace_back(dm.size());
        for (size_t i = 0; i < dm.size(); i++) {
            state.dm.back()[i] = dm[i];
        }
    }

    history_.push_front(std::move(state));
    if (history_.size() > 2) {
        history_.pop_back();
    }
}

bool
LinearDensityExtrapolation::extrapolate(Density& density__, bool keep_magnetization__) const
{
    if (history_.empty()) {
        return false;
    }

    PROFILE("sirius::md::extrapolate|rho");

    auto& ctx          = density__.ctx();
    const double omega = ctx.unit_cell().omega();
    auto const rho_at  = atomic_density(ctx);

    auto& cur = history_.front();
    /* with a single time step x_{n} - x_{n-1} is zero */
    auto& prev = history_.back();

    for (int j = 0; j < (keep_magnetization__ ? 1 : ctx.num_mag_dims() + 1); j++) {
        auto& f = density__.component(j).rg();
        #pragma omp parallel for
        for (int ig = 0; ig < ctx.gvec().count(); ig++) {
            f.f_pw_local(ig) = (2.0 * cur.f_pw[j][ig] - prev.f_pw[j][ig]) / omega + (j == 0 ? rho_at[ig] : 0.0);
        }
        f.fft_transform(1);
    }
    for (int ia = 0; ia < ctx.unit_cell().num_atoms(); ia++) {
        auto& dm = density__.density_matrix(ia);
        auto dm1 = [&](size_t i) { return 2.0 * cur.dm[ia][i] - prev.dm[ia][i]; };
        if (keep_magnetization__ && ctx.num_mag_dims()) {
            /* replace only the sum of the up-up and dn-dn blocks */
            const size_t n = dm.size(0) * dm.size(1);
            for (size_t i = 0; i < n; i++) {
                auto d = 0.5 * (dm1(i) + dm1(i + n) - dm[i] - dm[i + n]);
                dm[i] += d;
                dm[i + n] += d;
            }
        } else {
            for (size_t i = 0; i < dm.size(); i++) {
                dm[i] = dm1(i);
            }
        }
    }
    density__.generate_paw_density();
    return true;
}

void
LinearWfcExtrapolation::push_back_history(K_point_set& kset__, Density const& density__, Potential& potential__)
{
    PROFILE("sirius::md::push_back_history");

    auto& ctx = kset__.ctx();
    if (extrapolate_rho_ && !ctx.full_potential()) {
        rho_.push_back_history(density__);
    }
    if (!(extrapolate_wf_ || extrapolate_rho_) || !is_supported(ctx)) {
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
    /* a single state is only re-orthonormalized at the new positions */
    if (history_.size() > (extrapolate_wf_ ? 2 : 1)) {
        history_.pop_back();
    }
}

bool
LinearWfcExtrapolation::extrapolate(K_point_set& kset__, Density& density__, Potential& potential__) const
{
    PROFILE("sirius::md::extrapolate");

    auto& ctx = kset__.ctx();

    const bool wf_done = !history_.empty() && is_supported(ctx);
    if (wf_done) {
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
        kset__.sync_band<double, sync_band_t::energy>();
        kset__.find_band_occupancies<double>();
        /* also generates the quantities which are not extrapolated: occupation matrix and kinetic energy density */
        density__.generate<double>(kset__, ctx.use_symmetry(), true, true);
    }

    const bool rho_done = rho_.extrapolate(density__, wf_done && extrapolate_wf_);

    if (wf_done || rho_done) {
        potential__.generate(density__, ctx.use_symmetry(), true);
    }
    if (wf_done) {
        RTE_OUT(ctx.out(1)) << "initial guess from " << history_.size()
                            << " previous time step(s), Fermi energy : " << kset__.energy_fermi() << std::endl;
    }
    if (rho_done) {
        RTE_OUT(ctx.out(1)) << "initial density is extrapolated" << std::endl;
    }
    return wf_done;
}

} // namespace md

} // namespace sirius
