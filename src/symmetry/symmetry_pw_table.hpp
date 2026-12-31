/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file symmetry_pw_table.hpp
 *
 *  \brief Table for the symmetrization of plane-wave coefficients.
 */

#ifndef __SYMMETRY_PW_TABLE_HPP__
#define __SYMMETRY_PW_TABLE_HPP__

#include <array>
#include <complex>
#include <vector>

#include "core/fft/gvec.hpp"
#include "core/memory.hpp"
#include "crystal_symmetry.hpp"

namespace sirius {

/// Symmetrization of plane-wave coefficients with coefficients which are computed once for a geometry.
/** Coefficients of a star of G-vectors are a linear combination of each other (see symmetrize_pw_function_impl()). Many
 *  operations lead to the same G-vector, their phase factors are added up here. Only for scalar functions and collinear
 *  magnetic fields and for G-vectors which are not distributed. */
class Symmetry_pw_table
{
  private:
    struct star_t
    {
        /* end of the terms and of the members of the star in the lists below */
        int end_terms;
        int end_members;
    };

    std::vector<star_t> stars_;

    /// Index of a G-vector; its complement ~ig if the complex conjugate of the coefficient is taken.
    std::vector<int> term_ig_;
    /// Coefficients for the scalar and for the magnetic component.
    std::array<std::vector<std::complex<double>>, 2> term_c_;

    /// First G-vector of each star.
    std::vector<int> star_ig_;

    std::vector<int> member_ig_;
    std::array<std::vector<std::complex<double>>, 2> member_c_;

  public:
    Symmetry_pw_table(Crystal_symmetry const& sym__, fft::Gvec_sym const& gvec_sym__,
                      mdarray<std::complex<double>, 3> const& sym_phase_factors__, int num_mag_dims__)
    {
        int nc  = num_mag_dims__ + 1;
        int ngv = gvec_sym__.count();
        RTE_ASSERT(nc <= 2);

        double const norm = 1 / double(sym__.size());

        auto phase_factor = [&](int isym, r3::vector<int> G) {
            return std::conj(sym_phase_factors__(0, G[0], isym) * sym_phase_factors__(1, G[1], isym) *
                             sym_phase_factors__(2, G[2], isym));
        };

        std::vector<char> is_done(ngv, 0);
        for (auto const& shell : gvec_sym__.gvec_shells()) {
            for (auto igloc : shell) {
                if (is_done[igloc]) {
                    continue;
                }
                auto G      = gvec_sym__.gvec_remapped(igloc);
                int first_t = static_cast<int>(term_ig_.size());
                for (int isym = 0; isym < sym__.size(); isym++) {
                    auto G1 = r3::dot(G, sym__[isym].spg_op.R);
                    int ig1 = gvec_sym__.index_by_gvec(G1);
                    if (ig1 == -1) {
                        /* the set of G-vectors is reduced */
                        ig1 = ~gvec_sym__.index_by_gvec(G1 * (-1));
                    }
                    auto z = phase_factor(isym, G) * norm;

                    int k = first_t;
                    while (k < static_cast<int>(term_ig_.size()) && term_ig_[k] != ig1) {
                        k++;
                    }
                    if (k == static_cast<int>(term_ig_.size())) {
                        term_ig_.push_back(ig1);
                        for (int j = 0; j < nc; j++) {
                            term_c_[j].push_back(0);
                        }
                    }
                    term_c_[0][k] += z;
                    if (nc == 2) {
                        term_c_[1][k] += z * sym__[isym].spin_rotation(2, 2);
                    }
                }
                for (int isym = 0; isym < sym__.size(); isym++) {
                    auto G1 = r3::dot(sym__[isym].spg_op.invRT, G);
                    int ig1 = gvec_sym__.index_by_gvec(G1);
                    if (ig1 != -1 && !is_done[ig1]) {
                        auto z = phase_factor(isym, G1);
                        member_ig_.push_back(ig1);
                        member_c_[0].push_back(z);
                        if (nc == 2) {
                            member_c_[1].push_back(z * sym__[isym].spin_rotation(2, 2));
                        }
                        is_done[ig1] = 1;
                    }
                }
                star_ig_.push_back(igloc);
                stars_.push_back({static_cast<int>(term_ig_.size()), static_cast<int>(member_ig_.size())});
            }
        }
    }

    /// Symmetrize the scalar (j__ = 0) or magnetic (j__ = 1) component in place.
    void
    apply(int j__, std::complex<double>* f__) const
    {
        auto const* tc = term_c_[j__].data();
        /* If the set of G-vectors is reduced and there is no inversion, G and -G belong to different stars, but the terms
         * of both stars are the same coefficients. No coefficient can be changed until all the sums are done. */
        std::vector<std::complex<double>> sum(stars_.size());
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < stars_.size(); k++) {
            double re{0};
            double ti{0};
            for (int it = k ? stars_[k - 1].end_terms : 0; it < stars_[k].end_terms; it++) {
                /* mask is -1 for a conjugate coefficient, otherwise 0 */
                int const mask  = term_ig_[it] >> 31;
                auto const& f   = f__[term_ig_[it] ^ mask];
                double const fr = f.real();
                double const fi = f.imag() * (1 + 2 * mask);
                re += tc[it].real() * fr - tc[it].imag() * fi;
                ti += tc[it].real() * fi + tc[it].imag() * fr;
            }
            sum[k] = std::complex<double>(re, ti);
        }
        this->expand(j__, sum.data(), f__);
    }

    int
    num_stars() const
    {
        return static_cast<int>(stars_.size());
    }

    /// First G-vector of each star.
    auto const&
    star_gvec() const
    {
        return star_ig_;
    }

    /// Number of G-vectors in a star; the stars have no common G-vectors and contain all of them.
    int
    star_size(int k__) const
    {
        return stars_[k__].end_members - (k__ ? stars_[k__ - 1].end_members : 0);
    }

    /// Get all coefficients of a symmetric function from the ones at star_gvec().
    void
    expand(int j__, std::complex<double> const* sum__, std::complex<double>* f__) const
    {
        auto const* mc = member_c_[j__].data();
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < stars_.size(); k++) {
            double re = sum__[k].real();
            double ti = sum__[k].imag();
            for (int im = k ? stars_[k - 1].end_members : 0; im < stars_[k].end_members; im++) {
                f__[member_ig_[im]] = std::complex<double>(mc[im].real() * re - mc[im].imag() * ti,
                                                           mc[im].real() * ti + mc[im].imag() * re);
            }
        }
    }
};

} // namespace sirius

#endif
