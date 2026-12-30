/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file compact_mixer.hpp
 *
 *  \brief Density mixer for pseudopotentials with a small history.
 */

#ifndef __COMPACT_MIXER_HPP__
#define __COMPACT_MIXER_HPP__

#include <memory>
#include <vector>

#include "context/config.hpp"
#include "mixer/mixer.hpp"

namespace sirius {

class Density;

/// Mixer of density, magnetization, density matrix and occupation matrix.
/** It does the same as the mixer of Density with several functions, but it keeps in the history only what is
 *  independent: plane-wave coefficients and matrices in one vector. Values on the real-space grid follow from the
 *  plane-wave coefficients, PAW densities from the density matrix. The history is read as a whole in each step and is
 *  much larger than a cache, so its size is what matters.
 *
 *  The starting density can have a part which is not in its plane-wave coefficients (it is made positive on the grid).
 *  All other densities have no such part. The mixed density contains it with a weight, which is an element of the
 *  vector.
 *
 *  Only for one MPI rank and without kinetic energy density. */
class Compact_mixer
{
  private:
    struct Vector
    {
        std::vector<double> x;
        explicit Vector(size_t n__)
            : x(n__, 0)
        {
        }
    };

    int num_comp_;
    int num_gvec_;
    /// Position of the parts in the vector; plane-wave coefficients are at the beginning.
    size_t offs_weight_;
    size_t offs_paw_;
    size_t offs_dm_;
    size_t offs_om_;
    size_t size_;

    /// Indices of coarse G-vectors without G = 0 and their weights in the product of densities.
    std::vector<int> ig_coarse_;
    std::vector<double> w_coarse_;
    bool use_hartree_;
    /// Common factors in the inner products.
    double factor_rho_;
    double factor_mag_;
    double factor_rg_;
    bool reduced_;

    /// Part of the starting density which is missing in the plane-wave coefficients, on the grid and its transform.
    std::vector<std::vector<double>> extra_rg_;
    std::vector<std::vector<double>> extra_pw_;
    /// Its norm outside of the sphere of G-vectors, only for the density.
    double extra_norm_{0};

    /// Metric of coefficients of PAW densities for each atom, see Density::paw_metric().
    struct paw_t
    {
        int ia;
        int num_pairs;
        int lmmax;
        std::vector<int> l_by_lm;
        std::vector<double> const* metric;
    };
    std::vector<paw_t> paw_;

    std::unique_ptr<mixer::Mixer<Vector>> mixer_;

    /// Set sizes and metric, split the starting density; returns the packed starting density.
    Vector
    init(Density& density__);

    void
    pack(Density const& density__, std::vector<double>& x__) const;

    double
    inner(std::vector<double> const& x__, std::vector<double> const& y__) const;

  public:
    Compact_mixer(Density& density__, config_t::mixer_t const& cfg__);

    /// Start from the present density after a small change of atoms or lattice, but keep the history.
    /** If the set of G-vectors has changed, gvec_map__ gives for each new vector the index i of the same one in the old
     *  set as i + 1, as -(i + 1) if the opposite vector was stored there, or 0. Otherwise it is empty. Returns false if
     *  the history can't be used. */
    bool
    restart(Density& density__, std::vector<int> const& gvec_map__);

    /// Mix the density; its plane-wave coefficients and matrices are input, everything is output.
    double
    mix(Density& density__, double rms_min__);
};

} // namespace sirius

#endif
