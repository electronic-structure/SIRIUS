/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file non_local_functor.hpp
 *
 *  \brief Common operation for forces and stress tensor.
 */

#ifndef __NON_LOCAL_FUNCTOR_HPP__
#define __NON_LOCAL_FUNCTOR_HPP__

#include "function3d/periodic_function.hpp"
#include "k_point/k_point.hpp"
#include "density/augmentation_operator.hpp"
#include "potential/potential.hpp"
#include "beta_projectors/beta_projectors_base.hpp"

namespace sirius {

/// Contribution of a chunk of beta-projectors on the host.
/** \f$ \sum_{n} z_{in} \langle \beta_i^{x} | \psi_n \rangle \f$ is computed as
 *  \f$ \sum_{\bf G} \beta_i^{x*}({\bf G}) W_i({\bf G}) \f$ with \f$ W_i = \sum_{n} z_{in} \psi_n \f$, which doesn't depend on
 *  the component x of the derivative. */
template <typename T, typename F>
void
add_nonlocal_host(Simulation_context const& ctx__, Beta_projectors_base<T> const& bp_base__, K_point<T>& kp__,
                  int ichunk__, mdarray<std::complex<real_type<F>>, 2> const* z_beta_phi__,
                  mdarray<real_type<F>, 2>& collect_res__)
{
    auto const& chunk = bp_base__.chunk(ichunk__);
    auto const& gkvec = kp__.gkvec();
    int ngk           = gkvec.count();
    int nx            = bp_base__.num_comp();

    if (!ngk || !chunk.num_beta_) {
        return;
    }

    mdarray<std::complex<T>, 2> w({ngk, chunk.num_beta_}, get_memory_pool(memory_t::host));

    for (int ispn = 0; ispn < ctx__.num_spins(); ispn++) {
        int nbnd = kp__.num_occupied_bands(ispn);
        if (!nbnd) {
            continue;
        }
        auto const& psi = kp__.spinor_wave_functions().pw_coeffs(wf::spin_index(ispn));
        auto const& z   = z_beta_phi__[ispn];
        la::wrap(la::lib_t::blas)
                .gemm('N', 'T', ngk, chunk.num_beta_, nbnd, &la::constant<std::complex<T>>::one(),
                      psi.at(memory_t::host), psi.ld(), z.at(memory_t::host), z.ld(),
                      &la::constant<std::complex<T>>::zero(), w.at(memory_t::host), w.ld());

        #pragma omp parallel for
        for (int i = 0; i < chunk.num_atoms_; i++) {
            int ia     = chunk.desc_(beta_desc_idx::ia, i);
            int offs   = chunk.desc_(beta_desc_idx::offset, i);
            int offs_t = chunk.desc_(beta_desc_idx::offset_t, i);
            int nbf    = chunk.desc_(beta_desc_idx::nbf, i);
            auto phase_k =
                    std::exp(std::complex<double>(0, twopi * dot(gkvec.vk(), ctx__.unit_cell().atom(ia).position())));

            /* only half of the G-vectors is stored for real wave-functions */
            std::vector<std::complex<T>> phase(ngk);
            for (int ig = 0; ig < ngk; ig++) {
                auto G    = gkvec.gvec(gvec_index_t::local(ig));
                double s  = (gkvec.reduced() && !(ig == 0 && gkvec.skip_g0())) ? 2 : 1;
                phase[ig] = static_cast<std::complex<T>>(s * ctx__.gvec_phase_factor(G, ia) * phase_k);
            }
            for (int xi = 0; xi < nbf; xi++) {
                auto* wi = &w(0, offs + xi);
                for (int ig = 0; ig < ngk; ig++) {
                    wi[ig] *= phase[ig];
                }
                auto const* pw = reinterpret_cast<T const*>(wi);
                for (int x = 0; x < nx; x++) {
                    auto const* pb = reinterpret_cast<T const*>(&bp_base__.pw_coeffs_t(0, offs_t + xi, x));
                    T sum{0};
                    #pragma omp simd reduction(+ : sum)
                    for (int ig = 0; ig < 2 * ngk; ig++) {
                        sum += pb[ig] * pw[ig];
                    }
                    collect_res__(x, ia) += sum;
                }
            }
        }
    }
}

/** \tparam T  Precision type of the wave-functions */
template <typename T, typename F>
void
add_k_point_contribution_nonlocal(Potential& potential__, Beta_projectors_base<T>& bp_base__, K_point<T>& kp__,
                                  mdarray<real_type<F>, 2>& collect_res__)
{
    PROFILE("sirius::add_k_point_contribution_nonlocal");

    auto& ctx = potential__.ctx();

    auto& uc = ctx.unit_cell();

    if (uc.max_mt_basis_size() == 0) {
        return;
    }

    for (int iat = 0; iat < uc.num_atom_types(); iat++) {
        if (uc.atom_type(iat).num_atoms() && uc.atom_type(iat).spin_orbit_coupling()) {
            RTE_THROW("stress and forces with SO coupling are not upported");
        }
    }

    auto& bp = kp__.beta_projectors();

    double main_two_factor{-2};

    /* a look-up in the input is too slow for the loops over projectors */
    int const num_spins    = ctx.num_spins();
    int const num_mag_dims = ctx.num_mag_dims();

    auto mt          = ctx.processing_unit_memory_t();
    auto bp_gen      = bp.make_generator(mt);
    auto beta_coeffs = bp_gen.prepare();

    auto bp_base_gen      = bp_base__.make_generator(mt);
    auto beta_coeffs_base = bp_base_gen.prepare();

    for (int icnk = 0; icnk < bp_base__.num_chunks(); icnk++) {

        /* generate chunk for inner product of beta */
        bp_gen.generate(beta_coeffs, icnk);

        /* store <beta|psi> for spin up and down */
        matrix<F> beta_phi_chunks[2];

        for (int ispn = 0; ispn < num_spins; ispn++) {
            int nbnd = kp__.num_occupied_bands(ispn);
            beta_phi_chunks[ispn] =
                    inner_prod_beta<F>(ctx.spla_context(), mt, ctx.host_memory_t(), is_device_memory(mt), beta_coeffs,
                                       kp__.spinor_wave_functions(), wf::spin_index(ispn), wf::band_range(0, nbnd));
        }

        /* the sum over jbf does not depend on the component x and is done once:
         * z(i, n) = -2 occ(k,n) weight(k) \sum_j [Dij - E(n)Qij] beta_phi*(j,n) */
        mdarray<std::complex<real_type<F>>, 2> z_beta_phi[2];

        for (int ispn = 0; ispn < num_spins; ispn++) {
            int spin_factor = (ispn == 0 ? 1 : -1);

            splindex_block<> spl_nbnd(kp__.num_occupied_bands(ispn), n_blocks(kp__.comm().size()),
                                      block_id(kp__.comm().rank()));
            int nbnd_loc = spl_nbnd.local_size();

            z_beta_phi[ispn] = mdarray<std::complex<real_type<F>>, 2>(
                    {std::max(1, beta_coeffs.beta_chunk_->num_beta_), std::max(1, nbnd_loc)});
            z_beta_phi[ispn].zero();

            #pragma omp parallel for
            for (int ia_chunk = 0; ia_chunk < beta_coeffs.beta_chunk_->num_atoms_; ia_chunk++) {
                int ia    = beta_coeffs.beta_chunk_->desc_(beta_desc_idx::ia, ia_chunk);
                int offs  = beta_coeffs.beta_chunk_->desc_(beta_desc_idx::offset, ia_chunk);
                int nbf   = beta_coeffs.beta_chunk_->desc_(beta_desc_idx::nbf, ia_chunk);
                auto& typ = uc.atom(ia).type();

                auto& d_mtrx = potential__.d_mtrx(ia);

                for (int jbf = 0; jbf < nbf; jbf++) {
                    for (int ibf = 0; ibf < nbf; ibf++) {
                        /* Qij exists only in the case of ultrasoft/PAW */
                        real_type<F> qij{0};
                        if (typ.augment()) {
                            qij = ctx.augmentation_op(typ.id()).q_mtrx(ibf, jbf);
                        }
                        /* non-magnetic or collinear spin parts of dij:
                         * Dij(00) = dij + dij_Z ;  Dij(11) = dij - dij_Z */
                        std::complex<real_type<F>> dij = d_mtrx(ibf, jbf, 0);
                        if (num_spins == 2) {
                            dij = (d_mtrx(ibf, jbf, 0) + spin_factor * d_mtrx(ibf, jbf, 1));
                        }
                        if (typ.indexb(ibf).lm == typ.indexb(jbf).lm) {
                            dij += typ.d_mtrx_ion()(typ.indexb(jbf).idxrf, typ.indexb(ibf).idxrf);
                        }
                        /* Dij(10) = dij_X + i dij_Y ; Dij(01) = dij_X - i dij_Y */
                        std::complex<real_type<F>> dij_nd{0};
                        if (num_mag_dims == 3) {
                            dij_nd = std::complex<real_type<F>>(d_mtrx(ibf, jbf, 2), spin_factor * d_mtrx(ibf, jbf, 3));
                        }
                        for (int ibnd_loc = 0; ibnd_loc < nbnd_loc; ibnd_loc++) {
                            int ibnd = spl_nbnd.global_index(ibnd_loc);
                            auto d1  = static_cast<real_type<F>>(main_two_factor * kp__.band_occupancy(ibnd, ispn) *
                                                                 kp__.weight());
                            auto z2  = dij - static_cast<real_type<F>>(kp__.band_energy(ibnd, ispn) * qij);
                            z_beta_phi[ispn](offs + ibf, ibnd_loc) +=
                                    d1 * (z2 * std::conj(beta_phi_chunks[ispn](offs + jbf, ibnd)));
                            if (num_mag_dims == 3) {
                                z_beta_phi[ispn](offs + ibf, ibnd_loc) +=
                                        d1 *
                                        (dij_nd * std::conj(beta_phi_chunks[ispn + spin_factor](offs + jbf, ibnd)));
                            }
                        }
                    }
                }
            }
        }

        if (is_host_memory(mt) && kp__.comm().size() == 1) {
            /* one matrix product instead of one for each component */
            add_nonlocal_host<T, F>(ctx, bp_base__, kp__, icnk, z_beta_phi, collect_res__);
            continue;
        }

        for (int x = 0; x < bp_base__.num_comp(); x++) {
            /* generate chunk for inner product of beta gradient */
            bp_base_gen.generate(beta_coeffs_base, icnk, x);

            for (int ispn = 0; ispn < num_spins; ispn++) {
                int nbnd = kp__.num_occupied_bands(ispn);

                /* inner product of beta gradient and WF */
                auto bp_base_phi_chunk = inner_prod_beta<F>(
                        ctx.spla_context(), mt, ctx.host_memory_t(), is_device_memory(mt), beta_coeffs_base,
                        kp__.spinor_wave_functions(), wf::spin_index(ispn), wf::band_range(0, nbnd));

                splindex_block<> spl_nbnd(nbnd, n_blocks(kp__.comm().size()), block_id(kp__.comm().rank()));

                int nbnd_loc = spl_nbnd.local_size();

                #pragma omp parallel for
                for (int ia_chunk = 0; ia_chunk < beta_coeffs_base.beta_chunk_->num_atoms_; ia_chunk++) {
                    int ia   = beta_coeffs_base.beta_chunk_->desc_(beta_desc_idx::ia, ia_chunk);
                    int offs = beta_coeffs_base.beta_chunk_->desc_(beta_desc_idx::offset, ia_chunk);
                    int nbf  = beta_coeffs_base.beta_chunk_->desc_(beta_desc_idx::nbf, ia_chunk);

                    /* everything = - 2  Re[ occ(k,n) weight(k) beta_phi*(j,n) [Dij - E(n)Qij] beta_base_phi(i,n) ] */
                    for (int ibnd_loc = 0; ibnd_loc < nbnd_loc; ibnd_loc++) {
                        int ibnd = spl_nbnd.global_index(ibnd_loc);
                        for (int ibf = 0; ibf < nbf; ibf++) {
                            collect_res__(x, ia) += std::real(z_beta_phi[ispn](offs + ibf, ibnd_loc) *
                                                              bp_base_phi_chunk(offs + ibf, ibnd));
                        }
                    }
                } // ia_chunk
            } // ispn
        } // x
    }
}

} // namespace sirius

#endif /* __NON_LOCAL_FUNCTOR_HPP__ */
