/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file valence_density.cpp
 *
 *  \brief Sums over k-points and bands for the valence density of many crystals.
 *
 *  Replaces the loop over k-points in Density::generate_valence(). The density is added up on the device, the density
 *  matrix on the host from the projections <beta|psi> which are left by the band solver.
 */

#include "context/simulation_context.hpp"
#include "density/density.hpp"
#include "density/occupation_matrix.hpp"
#include "function3d/smooth_periodic_function.hpp"
#include "stacked/crystal_bands_impl.hpp"

namespace sirius::stacked {

namespace {

using Impl = Crystal_bands::Impl;

/// Compute <p|psi> for the k-points where it is not known, e.g. because the wave-functions came from the host.
void
update_projections(Backend& backend__, Impl& c__)
{
    if (!c__.num_projectors()) {
        return;
    }
    for (int ik = 0; ik < static_cast<int>(c__.k.size()); ik++) {
        auto& kd = c__.k[ik];
        std::vector<Gemm_job> jobs;
        Device_array<complex_t> p;
        for (int ispn = 0; ispn < c__.num_spin_steps; ispn++) {
            if (!kd.becp_valid[ispn]) {
                if (!p.size()) {
                    p = make_projectors(c__, ik);
                }
                projection_jobs(c__, ik, p.data(), c__.num_bands, c__.psi_ptr(ik, ispn), c__.becp_ptr(ik, ispn),
                                c__.problem_size(ik).np, jobs);
                kd.becp_valid[ispn] = true;
            }
        }
        if (!jobs.empty()) {
            backend__.gemm(jobs);
        }
    }
}

/// Add contribution of all k-points to the density matrix of atoms.
void
add_density_matrix(Impl const& c__, std::vector<complex_t> const& becp__, Density& density__)
{
    auto& uc = c__.ctx.unit_cell();

    /* dm(xi1, xi2) += sum_j a(xi1, j) * b(xi2, j) */
    auto add = [&](int nbf, int n, std::vector<complex_t> const& a, std::vector<complex_t> const& b, int ia, int is) {
        auto& dm = density__.density_matrix(ia);
        la::wrap(la::lib_t::blas)
                .gemm('N', 'T', nbf, nbf, n, &la::constant<complex_t>::one(), a.data(), nbf, b.data(), nbf,
                      &la::constant<complex_t>::one(), &dm(0, 0, is), dm.ld());
    };

    /* each atom has its own matrix and the order of its terms is always the same */
    #pragma omp parallel for schedule(dynamic, 1)
    for (int iat = 0; iat < static_cast<int>(c__.atom_beta.size()); iat++) {
        auto const& at = c__.atom_beta[iat];
        for (int ik = 0; ik < static_cast<int>(c__.k.size()); ik++) {
            auto& kp  = *c__.k[ik].kp;
            size_t np = c__.problem_size(ik).np;
            for (int ispn = 0; ispn < c__.num_spin_steps; ispn++) {
                int n     = c__.num_occupied_bands(ik, ispn);
                auto becp = becp__.data() + c__.becp_offset(ik, ispn);
                if (!n) {
                    continue;
                }
                int ia   = at[0];
                int nbf  = at[2];
                size_t N = static_cast<size_t>(nbf) * n;
                /* <beta|psi> and weight * <psi|beta> for each spinor component */
                std::array<std::vector<complex_t>, 2> b1, b2;
                for (int s = 0; s < c__.num_sc; s++) {
                    b1[s].resize(N);
                    b2[s].resize(N);
                    for (int j = 0; j < n; j++) {
                        double w = kp.weight() * kp.band_occupancy(j, ispn);
                        for (int xi = 0; xi < nbf; xi++) {
                            auto z              = becp[at[1] + xi + c__.num_projectors() * s + np * j];
                            b1[s][xi + nbf * j] = z;
                            b2[s][xi + nbf * j] = std::conj(z) * w;
                        }
                    }
                }
                auto& type = uc.atom(ia).type();
                if (c__.num_sc == 2 && type.spin_orbit_coupling()) {
                    /* rotate with f-coefficients, see add_k_point_contribution_dm_pwpp_noncollinear() */
                    std::array<std::vector<complex_t>, 2> r1, r2;
                    for (int s = 0; s < 2; s++) {
                        r1[s].assign(N, complex_t(0, 0));
                        r2[s].assign(N, complex_t(0, 0));
                    }
                    for (int xi1 = 0; xi1 < nbf; xi1++) {
                        for (int xi2 = 0; xi2 < nbf; xi2++) {
                            if (!type.compare_index_beta_functions(xi1, xi2)) {
                                continue;
                            }
                            for (int s1 = 0; s1 < 2; s1++) {
                                for (int s2 = 0; s2 < 2; s2++) {
                                    auto f1 = type.f_coefficients(xi1, xi2, s1, s2);
                                    auto f2 = type.f_coefficients(xi2, xi1, s2, s1);
                                    for (int j = 0; j < n; j++) {
                                        r1[s1][xi1 + nbf * j] += b1[s2][xi2 + nbf * j] * f1;
                                        r2[s1][xi1 + nbf * j] += b2[s2][xi2 + nbf * j] * f2;
                                    }
                                }
                            }
                        }
                    }
                    b1 = std::move(r1);
                    b2 = std::move(r2);
                }
                if (c__.num_sc == 1) {
                    add(nbf, n, b1[0], b2[0], ia, ispn);
                } else {
                    add(nbf, n, b1[0], b2[0], ia, 0);
                    add(nbf, n, b1[1], b2[1], ia, 1);
                    add(nbf, n, b1[0], b2[1], ia, 2);
                }
            }
        }
    }
}

/// Add contribution of all k-points to the smooth density.
void
set_smooth_density(Impl const& c__, std::vector<double> const& rho__, Density& density__)
{
    size_t nr = c__.num_coarse_points();
    int nmd   = c__.ctx.num_mag_dims();
    #pragma omp parallel for schedule(static)
    for (size_t ir = 0; ir < nr; ir++) {
        if (nmd == 0) {
            density__.rho_mag_coarse(0).value(ir) += rho__[ir];
        } else {
            density__.rho_mag_coarse(0).value(ir) += rho__[ir] + rho__[ir + nr];
            density__.rho_mag_coarse(1).value(ir) += rho__[ir] - rho__[ir + nr];
        }
        if (nmd == 3) {
            density__.rho_mag_coarse(2).value(ir) += rho__[ir + nr * 2];
            density__.rho_mag_coarse(3).value(ir) += rho__[ir + nr * 3];
        }
    }
}

} // namespace

void
finish_valence(Crystal_bands& crystal__, Density& density__)
{
    auto& c = crystal__.impl();
    if (!c.has_rho) {
        throw std::runtime_error("stacked engine: valence density was not computed");
    }
    density__.zero_valence(true);
    set_smooth_density(c, c.rho_host, density__);
    add_density_matrix(c, c.becp_host, density__);
    if (c.num_hub) {
        /* the occupation matrix is computed by the normal code from wave-functions on the host */
        crystal__.unpack_wave_functions();
        for (auto& kd : c.k) {
            density__.occupation_matrix().add_k_point_contribution(*kd.kp);
        }
    }
    /* do not use it twice */
    c.has_rho = false;
}

void
generate_valence(Backend& backend__, std::vector<Density_request>& requests__)
{
    int n = static_cast<int>(requests__.size());

    std::vector<Device_array<double>> rho(n);
    std::vector<Density_job> jobs;
    /* crystals before this one are finished */
    int first{0};

    auto run = [&](int last) {
        if (!jobs.empty()) {
            backend__.add_density(jobs);
        }
        jobs.clear();
        std::vector<int> todo;
        for (int i = first; i < last; i++) {
            if (!rho[i].size()) {
                continue;
            }
            auto& c = requests__[i].crystal->impl();
            c.rho_host.resize(rho[i].size());
            rho[i].download(c.rho_host.data());
            c.has_rho = true;
            rho[i].reset();
            c.becp_host.resize(c.becp.size());
            c.becp.download(c.becp_host.data());
            if (c.num_hub) {
                requests__[i].crystal->fetch_wave_functions();
            }
            if (!requests__[i].split) {
                todo.push_back(i);
            }
        }
        /* the host part is independent for each crystal */
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t j = 0; j < todo.size(); j++) {
            auto& req = requests__[todo[j]];
            try {
                finish_valence(*req.crystal, *req.density);
            } catch (std::exception const& e) {
                req.error = e.what();
            }
        }
        first = last;
    };

    for (int i = 0; i < n; i++) {
        auto& req = requests__[i];
        auto& c   = req.crystal->impl();
        req.error = "";
        if (!c.has_wave_functions) {
            req.error = "wave-functions are not initialized";
            continue;
        }
        size_t nr = c.num_coarse_points();
        /* if memory is short, finish the previous crystals first */
        for (int attempt : {0, 1}) {
            try {
                update_projections(backend__, c);
                rho[i] = Device_array<double>(backend__, nr * (c.ctx.num_mag_dims() + 1));
                break;
            } catch (std::bad_alloc const&) {
                if (attempt == 0) {
                    run(i);
                } else {
                    req.error = "not enough device memory for the density";
                }
            }
        }
        if (!req.error.empty()) {
            continue;
        }
        backend__.zero(rho[i].data(), rho[i].size() * sizeof(double));

        for (int ik = 0; ik < static_cast<int>(c.k.size()); ik++) {
            auto& kp = *c.k[ik].kp;
            for (int ispn = 0; ispn < c.num_spin_steps; ispn++) {
                Density_job j;
                j.box       = c.box;
                j.ngk       = c.k[ik].ngk;
                j.nvec      = c.num_occupied_bands(ik, ispn);
                j.nspin     = c.num_sc;
                j.box_index = c.box_index.data() + c.k[ik].gk_offset;
                j.psi       = c.psi_ptr(ik, ispn);
                j.ld_psi    = c.problem_size(ik).m;
                for (int l = 0; l < j.nvec; l++) {
                    j.weight.push_back(kp.band_occupancy(l, ispn) * kp.weight() / c.ctx.unit_cell().omega());
                }
                if (c.num_sc == 1) {
                    j.rho[0] = rho[i].data() + nr * ispn;
                } else {
                    for (int l = 0; l < 4; l++) {
                        j.rho[l] = rho[i].data() + nr * l;
                    }
                }
                if (j.nvec) {
                    jobs.push_back(j);
                }
            }
        }
    }
    run(n);
}

} // namespace sirius::stacked
