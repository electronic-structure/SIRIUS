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
