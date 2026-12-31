/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file symmetrize_mt_function.hpp
 *
 *  \brief Symmetrize muffin-tin spheric functions.
 */

#ifndef __SYMMETRIZE_MT_FUNCTION_HPP__
#define __SYMMETRIZE_MT_FUNCTION_HPP__

#include "crystal_symmetry.hpp"
#include "function3d/spheric_function_set.hpp"

namespace sirius {

/// Symmetrize spherical expansion coefficients of the scalar and vector function for atoms of the same symmetry class.
template <typename Index_t>
inline void
symmetrize_mt_function(Crystal_symmetry const& sym__, std::vector<std::vector<mdarray<double, 2>>> const& rotm__,
                       Atom_symmetry_class const& atom_class__, mpi::Grid const& mpi_grid__, int num_mag_dims__,
                       std::vector<Spheric_function_set<double, Index_t>*> frlm__)
{
    PROFILE("sirius::symmetrize_mt_function");

    /* first (scalar) component is always available */
    auto& frlm = *frlm__[0];

    /* get lmax */
    int lmax = frlm.lmax(atom_class__.atom_id(0));

    /* compute maximum lm size */
    int lmmax = sf::lmmax(lmax);

    /* split atoms of the same class over this communicator */
    auto& comm_a = mpi_grid__.communicator(1 << 0);
    /* split radial grid points over this communicator */
    auto& comm_r = mpi_grid__.communicator(1 << 1);

    /* number of atoms belonging to the same symmetry class */
    int na = atom_class__.num_atoms();
    /* number of muffin-tin points */
    int nr = atom_class__.atom_type().num_mt_points();

    /* split atoms of a given symmetry class between MPI ranks */
    splindex_block<Index_t> spl_atoms(na, n_blocks(comm_a.size()), block_id(comm_a.rank()));
    /* split radial grid points */
    splindex_block spl_rgrid(nr, n_blocks(comm_r.size()), block_id(comm_r.rank()));
    int nr_loc = spl_rgrid.local_size();
    int i0_loc = spl_rgrid.global_offset();

    /* symmetry-transformed functions */
    mdarray<double, 4> fsym_loc({lmmax, nr, num_mag_dims__ + 1, spl_atoms.local_size()},
                                get_memory_pool(memory_t::host));
    fsym_loc.zero();

    double alpha = 1.0 / sym__.size();

    if (nr_loc) {
        /* The rotations do not depend on the radial point: add them up for each pair of atoms first. The sum is one
         * sparse matrix (it has blocks of the same l, and most of them are zero at an atom with a high symmetry). */
        struct term_t
        {
            int lm1;
            int lm2;
            double w;
        };
        int nc = num_mag_dims__ + 1;
        #pragma omp parallel for schedule(static)
        for (int iloc = 0; iloc < spl_atoms.local_size(); iloc++) {
            mdarray<double, 5> rsum({2 * lmax + 1, 2 * lmax + 1, lmax + 1, nc, nc});
            /* get global index of the atom */
            int ia = atom_class__.atom_id(spl_atoms.global_offset() + iloc);
            for (int j = 0; j < na; j++) {
                int ja = atom_class__.atom_id(j);
                bool found{false};
                /* loop over crystal symmetries which move atom ja to atom ia */
                for (int i = 0; i < sym__.size(); i++) {
                    if (sym__[i].spg_op.inv_sym_atom[ia] != ja) {
                        continue;
                    }
                    if (!found) {
                        rsum.zero();
                        found = true;
                    }
                    /* full space-group symmetry operation is S{R|t}; S acts on the vector part */
                    auto S = sym__[i].spin_rotation;
                    for (int c2 = 0; c2 < nc; c2++) {
                        for (int c1 = 0; c1 < nc; c1++) {
                            double s{0};
                            if (c1 == 0 && c2 == 0) {
                                s = 1;
                            } else if (c1 > 0 && c2 > 0) {
                                s = (num_mag_dims__ == 1) ? S(2, 2) : S(c1 - 1, c2 - 1);
                            }
                            if (s == 0) {
                                continue;
                            }
                            for (int l = 0; l <= lmax; l++) {
                                auto const& r = rotm__[i][l];
                                for (int m2 = 0; m2 < 2 * l + 1; m2++) {
                                    for (int m1 = 0; m1 < 2 * l + 1; m1++) {
                                        rsum(m1, m2, l, c1, c2) += alpha * s * r(m1, m2);
                                    }
                                }
                            }
                        }
                    }
                }
                if (!found) {
                    continue;
                }
                std::vector<term_t> terms;
                for (int c2 = 0; c2 < nc; c2++) {
                    for (int c1 = 0; c1 < nc; c1++) {
                        terms.clear();
                        for (int l = 0; l <= lmax; l++) {
                            for (int m2 = 0; m2 < 2 * l + 1; m2++) {
                                for (int m1 = 0; m1 < 2 * l + 1; m1++) {
                                    double w = rsum(m1, m2, l, c1, c2);
                                    /* the rest is a rounding error of a sum of numbers of the order of one */
                                    if (std::abs(w) > 1e-14) {
                                        terms.push_back({l * l + m1, l * l + m2, w});
                                    }
                                }
                            }
                        }
                        if (terms.empty()) {
                            continue;
                        }
                        auto const& f = (*frlm__[c2])[ja];
                        for (int ir = 0; ir < nr_loc; ir++) {
                            double const* x = f.at(memory_t::host, 0, ir + i0_loc);
                            double* y       = fsym_loc.at(memory_t::host, 0, ir + i0_loc, c1, iloc);
                            for (auto const& t : terms) {
                                y[t.lm1] += t.w * x[t.lm2];
                            }
                        }
                    }
                }
            }
        }
    }

    /* gather radial grid points */
    for (int i = 0; i < spl_atoms.local_size(); i++) {
        for (int j = 0; j < num_mag_dims__ + 1; j++) {
            double* sbuf = fsym_loc.at(memory_t::host, 0, 0, j, i);
            comm_r.allgather(sbuf, lmmax * nr_loc, lmmax * i0_loc);
        }
    }

    /* gather full function */
    double* sbuf = spl_atoms.local_size() ? fsym_loc.at(memory_t::host) : nullptr;
    auto ld      = lmmax * nr * (num_mag_dims__ + 1);

    mdarray<double, 4> fsym_glob({lmmax, nr, num_mag_dims__ + 1, na}, get_memory_pool(memory_t::host));

    comm_a.allgather(sbuf, fsym_glob.at(memory_t::host), ld * spl_atoms.local_size(), ld * spl_atoms.global_offset());

    /* copy back the result */
    for (int i = 0; i < na; i++) {
        int ia = atom_class__.atom_id(i);
        for (int j = 0; j < num_mag_dims__ + 1; j++) {
            for (int ir = 0; ir < nr; ir++) {
                for (int lm = 0; lm < lmmax; lm++) {
                    (*frlm__[j])[ia](lm, ir) = fsym_glob(lm, ir, j, i);
                }
            }
        }
    }
}

template <typename Index_t>
inline void
symmetrize_mt_function(Unit_cell const& uc__, std::vector<std::vector<mdarray<double, 2>>> const& rotm__,
                       std::vector<std::shared_ptr<mpi::Grid>> const& mpi_grid__, int num_mag_dims__,
                       std::vector<Spheric_function_set<double, Index_t>*> frlm__)
{
    for (int ic = 0; ic < uc__.num_atom_symmetry_classes(); ic++) {
        if (mpi_grid__[ic]) {
            symmetrize_mt_function(uc__.symmetry(), rotm__, uc__.atom_symmetry_class(ic), *mpi_grid__[ic],
                                   num_mag_dims__, frlm__);
        }
    }
}

} // namespace sirius

#endif
