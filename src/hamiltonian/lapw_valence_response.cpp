/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "lapw_valence_response.hpp"

namespace sirius {
namespace {

mdarray<std::complex<double>, 2>
similarity(mdarray<std::complex<double>, 2> const& matrix__, mdarray<std::complex<double>, 2> const& vectors__,
           bool to_eigenbasis__)
{
    int n = matrix__.size(0);
    mdarray<std::complex<double>, 2> work({n, n}), result({n, n});
    auto const one = la::constant<std::complex<double>>::one(), zero = la::constant<std::complex<double>>::zero();
    auto const& left  = to_eigenbasis__ ? matrix__ : vectors__;
    auto const& right = to_eigenbasis__ ? vectors__ : matrix__;
    la::wrap(la::lib_t::blas)
            .gemm('N', 'N', n, n, n, &one, left.at(memory_t::host), left.ld(), right.at(memory_t::host), right.ld(),
                  &zero, work.at(memory_t::host), work.ld());
    if (to_eigenbasis__) {
        la::wrap(la::lib_t::blas)
                .gemm('C', 'N', n, n, n, &one, vectors__.at(memory_t::host), vectors__.ld(), work.at(memory_t::host),
                      work.ld(), &zero, result.at(memory_t::host), result.ld());
    } else {
        la::wrap(la::lib_t::blas)
                .gemm('N', 'C', n, n, n, &one, work.at(memory_t::host), work.ld(), vectors__.at(memory_t::host),
                      vectors__.ld(), &zero, result.at(memory_t::host), result.ld());
    }
    return result;
}

LAPW_valence_response::matrix_t
make_matrix(Simulation_context const& ctx, int n)
{
    int bs = ctx.cyclic_block_size();
    return {n, n, ctx.blacs_grid(), bs, bs, get_memory_pool(ctx.gen_evp_solver().host_memory_t())};
}

} // namespace

LAPW_valence_response::LAPW_valence_response(Hamiltonian0<double> const& h0__, K_point_set& ks__)
    : ks_(ks__)
    , fixed_spin_(ks__.ctx().num_spins() == 2 && std::abs(ks__.ctx().cfg().parameters().fixed_mag()) > 1e-10)
{
    auto& ctx = ks_.ctx();
    if (ctx.use_symmetry()) {
        RTE_THROW("LAPW valence response requires symmetry reduction to be disabled");
    }
    if (&ctx != &h0__.ctx() || !ctx.full_potential() || ctx.processing_unit() != device_t::CPU ||
        ctx.valence_relativity() != relativity_t::none || ctx.so_correction() || ctx.num_mag_dims() == 3 ||
        (ctx.num_spins() == 2 && ctx.cfg().control().use_second_variation()) || ctx.hubbard_correction() ||
        ctx.cfg().parameters().precision_wf() != "fp64" || ctx.band_occ_callback()) {
        RTE_THROW("LAPW valence response requires scalar or collinear nonrelativistic CPU fp64 bands with internal "
                  "occupations");
    }
    int ns = ctx.num_spins(), nb = ctx.num_bands(), invalid{0};
    double ne  = ctx.unit_cell().num_valence_electrons() - ctx.cfg().parameters().extra_charge();
    auto delta = smearing::delta(ctx.smearing(), ctx.smearing_width());
    for (auto it : ks_.spl_num_kpoints()) {
        auto& kp = *ks_.get<double>(it.i);
        Hamiltonian_k<double> hk(h0__, kp);
        auto& spectra = spectra_.emplace_back();
        int n         = kp.gklo_basis_size();
        if (n < nb) {
            invalid = 1;
            continue;
        }
        auto h = make_matrix(ctx, n), s = make_matrix(ctx, n), c = make_matrix(ctx, n);
        for (int spin = 0; spin < ns; ++spin) {
            auto& sp = spectra[spin];
            sp.e.resize(n);
            sp.f.resize(n);
            sp.slope.resize(n);
            hk.set_fv_h_o(spin, h, s);
            int failed = ctx.gen_evp_solver().solve(n, n, h, s, sp.e.data(), c) != 0;
            kp.comm().allreduce<int, mpi::op_t::max>(&failed, 1);
            if (failed) {
                invalid = 1;
                continue;
            }
            sp.c = c.get_full_matrix();
            // Replicated solvers need the same gauge in degenerate subspaces.
            kp.comm().bcast(sp.c.at(memory_t::host), sp.c.size(), 0);
            kp.comm().bcast(sp.e.data(), n, 0);
            double target   = fixed_spin_ ? (ne + (1 - 2 * spin) * ctx.cfg().parameters().fixed_mag()) / 2 : ne;
            double capacity = nb * ctx.max_occupancy() * (fixed_spin_ ? 1 : ns);
            bool constant   = std::abs(target - capacity) < 1e-10 || target == 0;
            for (int b = 0; b < nb; ++b) {
                double e    = kp.band_energy(b, spin);
                sp.f[b]     = kp.band_occupancy(b, spin);
                sp.slope[b] = constant ? 0 : -ctx.max_occupancy() * delta(ks_.energy_fermi_fixed_mag(spin) - e);
                invalid |= !std::isfinite(e) || !std::isfinite(sp.slope[b]) || !std::isfinite(sp.f[b]) ||
                           !std::isfinite(sp.e[b]) || std::abs(e - sp.e[b]) > 1e-7 * std::max(1.0, std::abs(e));
            }
        }
    }
    ctx.comm().allreduce<int, mpi::op_t::max>(&invalid, 1);
    if (invalid) {
        RTE_THROW("LAPW response requires occupations and eigenvalues of the reference Hamiltonian");
    }
}

std::vector<mdarray<std::complex<double>, 3>>
LAPW_valence_response::density_matrices() const
{
    std::vector<mdarray<std::complex<double>, 3>> result;
    auto one = la::constant<std::complex<double>>::one(), zero = la::constant<std::complex<double>>::zero();
    for (auto const& spectra : spectra_) {
        int n = spectra[0].e.size(), ns = ks_.ctx().num_spins(), nb = ks_.ctx().num_bands();
        auto& p = result.emplace_back(std::array<index_range, 3>{n, n, ns});
        mdarray<std::complex<double>, 2> cf({n, nb});
        for (int spin = 0; spin < ns; ++spin) {
            auto const& sp = spectra[spin];
            for (int b = 0; b < nb; ++b) {
                for (int i = 0; i < n; ++i) {
                    cf(i, b) = sp.c(i, b) * sp.f[b];
                }
            }
            la::wrap(la::lib_t::blas)
                    .gemm('N', 'C', n, n, nb, &one, cf.at(memory_t::host), cf.ld(), sp.c.at(memory_t::host), sp.c.ld(),
                          &zero, p.at(memory_t::host, 0, 0, spin), p.ld());
        }
    }
    return result;
}

LAPW_valence_response::result_t
LAPW_valence_response::apply(direction_t const& direction__) const
{
    auto& ctx = ks_.ctx();
    struct perturbation_t
    {
        mdarray<std::complex<double>, 2> h, s;
        std::vector<double> de;
    };
    std::vector<std::array<perturbation_t, 2>> projected(spectra_.size());
    std::array<double, 6> sums{};
    size_t ik{0};
    for (auto it : ks_.spl_num_kpoints()) {
        auto const& kp = *ks_.get<double>(it.i);
        int n          = kp.gklo_basis_size();
        auto h = make_matrix(ctx, n), s = make_matrix(ctx, n);
        for (int spin = 0; spin < ctx.num_spins(); ++spin) {
            h.zero();
            s.zero();
            direction__(kp, spin, h, s);
            auto const& sp = spectra_[ik][spin];
            auto& d        = projected[ik][spin];
            d.h            = similarity(h.get_full_matrix(), sp.c, true);
            d.s            = similarity(s.get_full_matrix(), sp.c, true);
            int ch         = fixed_spin_ ? spin : 0;
            for (int b = 0; b < n; ++b) {
                double de = (d.h(b, b) - sp.e[b] * d.s(b, b)).real();
                d.de.push_back(de);
                double w = (kp.weight() / kp.comm().size()) * sp.slope[b];
                sums[ch] += w;
                sums[2 + ch] += w * de;
                sums[4 + ch] += std::abs(w);
            }
        }
        ++ik;
    }
    ctx.comm().allreduce(sums.data(), sums.size());
    std::array<double, 2> dmu{};
    const double eps = std::numeric_limits<double>::epsilon();
    for (int ch = 0; ch < (fixed_spin_ ? 2 : 1); ++ch) {
        if (sums[4 + ch] != 0) {
            if (std::abs(sums[ch]) <= 64 * eps * sums[4 + ch]) {
                RTE_THROW("Singular chemical-potential response");
            }
            dmu[ch] = sums[2 + ch] / sums[ch];
        }
    }
    result_t out;
    int invalid{0};
    ik = 0;
    for (auto it : ks_.spl_num_kpoints()) {
        auto const& kp = *ks_.get<double>(it.i);
        int n          = kp.gklo_basis_size();
        auto& dp       = out.density.emplace_back(std::array<index_range, 3>{n, n, ctx.num_spins()});
        for (int spin = 0; spin < ctx.num_spins(); ++spin) {
            auto const& sp = spectra_[ik][spin];
            auto& d        = projected[ik][spin];
            double mu = dmu[fixed_spin_ ? spin : 0], w = kp.weight() / kp.comm().size();
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    double gap = sp.e[i] - sp.e[j], df = sp.f[i] - sp.f[j];
                    double scale = std::max({1.0, std::abs(sp.e[i]), std::abs(sp.e[j])});
                    double slope = 0.5 * (sp.slope[i] + sp.slope[j]);
                    if (std::abs(gap) <= 64 * eps * scale) {
                        invalid |=
                                std::abs(df) > 64 * eps * ctx.max_occupancy() ||
                                std::abs(sp.slope[i] - sp.slope[j]) > std::sqrt(eps) * std::max(1.0, std::abs(slope));
                    } else if (std::abs(gap) > std::sqrt(eps) * scale ||
                               std::abs(df - slope * gap) > 64 * eps * ctx.max_occupancy()) {
                        slope = df / gap;
                    }
                    // Divided difference of the occupation and the metric derivative of C f C^H.
                    d.h(i, j) = slope * (d.h(i, j) - 0.5 * (sp.e[i] + sp.e[j]) * d.s(i, j)) -
                                0.5 * (sp.f[i] + sp.f[j]) * d.s(i, j);
                }
                d.h(j, j) -= sp.slope[j] * mu;
                double df = sp.slope[j] * (d.de[j] - mu);
                out.entropy -= w * sp.e[j] * df;
                out.band_energy += w * (sp.f[j] * d.de[j] + sp.e[j] * df);
            }
            auto p = similarity(d.h, sp.c, false);
            std::copy_n(p.at(memory_t::host), p.size(), dp.at(memory_t::host) + spin * p.size());
        }
        ++ik;
    }
    ctx.comm().allreduce<int, mpi::op_t::max>(&invalid, 1);
    if (invalid) {
        RTE_THROW("Degenerate LAPW levels with different occupations have no unique orbital response");
    }
    ctx.comm().allreduce(&out.entropy, 1);
    ctx.comm().allreduce(&out.band_energy, 1);
    return out;
}

} // namespace sirius
