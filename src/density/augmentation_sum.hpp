/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file augmentation_sum.hpp
 *
 *  \brief Sums with the augmentation charges Q(G) on the host without the matrix Q(G).
 *
 *  The plane-wave coefficients of the augmentation charge of a pair of projectors are
 *  \f[
 *    Q_{i}({\bf G}) = \frac{4\pi}{\Omega} \sum_{\ell m} (-i)^{\ell} R_{\ell m}({\bf \hat G}) g^{i}_{\ell m}
 *      Q_{\ell}^{p(i)}(G)
 *  \f]
 *  with Gaunt coefficients g and a radial integral that depends only on the pair p of radial functions and on the
 *  length of G. Everything that is needed is a sum over i (density, forces, stress) or over G (matrix D). In a sum over
 *  i the coefficients are first contracted to one function of (l, m) and of the length of G; then only (l, m) is left
 *  for each G-vector: 25 real numbers for s, p and d projectors instead of 342 for 18 projectors.
 */

#ifndef __AUGMENTATION_SUM_HPP__
#define __AUGMENTATION_SUM_HPP__

#include <array>
#include <functional>
#include <memory>
#include <vector>

#include "core/fft/gvec.hpp"
#include "core/la/linalg.hpp"
#include "radial/radial_integrals.hpp"
#include "symmetry/symmetry_pw_table.hpp"
#include "unit_cell/atom_type.hpp"

namespace sirius {

/// Sums over projectors and over G-vectors for atoms of one type.
class Augmentation_sum
{
  private:
    Atom_type const& atom_type_;

    fft::Gvec const& gvec_;

    /// Maximum l of the charge.
    int lmax_;

    /// Total number of (l, m) and the number of those with even l (they come first and give the real part of Q).
    int lmmax_;
    int num_even_;

    /// Position of the first m of each l in the order "even l, odd l".
    std::vector<int> lm_begin_;

    /// Pairs of radial functions with non-zero Gaunt coefficients for each l.
    std::vector<std::vector<int>> rf_pairs_;

    /// Radial integrals for these pairs and all shells of G-vectors.
    std::vector<mdarray<double, 2>> q_;

    /// One Gaunt coefficient.
    struct term_t
    {
        /* packed index of two projectors */
        int xi12;
        int l;
        /* m, starting from 0 */
        int m;
        /* position in rf_pairs_[l] */
        int irf;
        double c;
    };

    std::vector<term_t> terms_;

    /// Weight of a pair of projectors: 1 for equal and 2 for different ones.
    std::vector<double> weight_;

    /// A set of G-vectors.
    struct gvec_set_t
    {
        /* local index of G-vectors ordered by shells and the first G-vector of each shell */
        std::vector<int> order;
        std::vector<int> shell_begin;
        /* real spherical harmonics (with the sign of (-i)^l) for G-vectors ordered by shells */
        mdarray<double, 2> rlm;
    };

    /// All local G-vectors.
    gvec_set_t all_;

    /// One G-vector of each star, see set_stars().
    gvec_set_t stars_;

    /// Element of a symmetrization matrix for functions of (l, m) and of the atom; row and column are m + (2l+1) * atom.
    struct sym_term_t
    {
        int row;
        int col;
        double w;
    };

    /// These matrices for each l, for the scalar and for the magnetic component.
    std::array<std::vector<std::vector<sym_term_t>>, 2> sym_terms_;

    /// Number of shells that are treated together.
    static constexpr int block_size_{64};

    int
    num_shells() const
    {
        return static_cast<int>(all_.shell_begin.size()) - 1;
    }

    /// Radial integrals (or their derivatives) from the tables.
    template <bool jl_deriv>
    std::vector<mdarray<double, 2>>
    radial_values(Radial_integrals_aug<jl_deriv> const& ri__) const;

    /// Sum over pairs of projectors: coefficients for each l with sizes (m and atoms, pairs of radial functions).
    std::vector<mdarray<double, 2>>
    contract(mdarray<double, 3> const& dm__) const;

    /// Contracted functions f(lm, atom) for a block of shells.
    void
    contract_radial(std::vector<mdarray<double, 2>> const& c__, std::vector<mdarray<double, 2>> const& q__, int n__,
                    int s0__, int ns__, mdarray<double, 3>& f__) const;

  public:
    Augmentation_sum(Atom_type const& atom_type__, fft::Gvec const& gvec__, Radial_integrals_aug<false> const& ri__);

    /// Prepare sums over one G-vector of each star.
    /** \param [in] table  Stars of G-vectors.
     *  \param [in] sym    Symmetry operations.
     *  \param [in] rotm   Rotation matrices of real spherical harmonics for each operation and l. */
    void
    set_stars(Symmetry_pw_table const& table__, Crystal_symmetry const& sym__,
              std::vector<std::vector<mdarray<double, 2>>> const& rotm__);

    bool
    has_stars() const
    {
        return !stars_.order.empty();
    }

    /// Values of Q(G) at a given local G-vector.
    std::vector<std::complex<double>>
    values(int igloc__) const;

    /// Compute \f$ S_{j}({\bf G}) = \sum_{i} w_i n_{ij} Q_i({\bf G}) \f$ and call f__(n, igloc, S) for blocks of G-vectors.
    /** The function gets the number of G-vectors, their local indices and S(j, n). The index j counts atoms and then the
     *  components of the density matrix dm__(xi12, atom, component). The function is called by several threads with
     *  different G-vectors. With stars__ only the first G-vector of each star is taken. */
    void
    sum_projectors(mdarray<double, 3> const& dm__,
                   std::function<void(int, int const*, std::complex<double> const*)> const& f__,
                   bool stars__ = false) const;

    /// The same with \f$ \Omega\, \partial Q_i({\bf G}) / \partial G_{\nu} \f$; S has the additional last index nu.
    void
    sum_projectors_deriv(Radial_integrals_aug<true> const& ri_dq__, mdarray<double, 3> const& dm__,
                         std::function<void(int, int const*, std::complex<double> const*)> const& f__) const;

    /// Compute \f$ d_{ij} = {\rm Re} \sum_{\bf G} Q_i^{*}({\bf G}) v_{j}({\bf G}) \f$.
    /** The function f__(n, igloc, v) returns v(j, n) for n G-vectors; j has the order of the last two indices of d__.
     *  With stars__ the function is called for the first G-vector of each star and has to multiply v with the size of the
     *  star; the result is symmetrized. This gives the same sum if v is a symmetric scalar or collinear magnetic field. */
    void
    sum_gvec(std::function<void(int, int const*, std::complex<double>*)> const& f__, mdarray<double, 3>& d__,
             bool stars__ = false) const;
};

} // namespace sirius

#endif
