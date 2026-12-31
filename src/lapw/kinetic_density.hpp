/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef __LAPW_KINETIC_DENSITY_HPP__
#define __LAPW_KINETIC_DENSITY_HPP__

#include "function3d/kinetic_density.hpp"

namespace sirius {

/// A product of two radial functions (q=0) or r-scaled derivatives (q=1), or its first variation.
inline double
lapw_radial_product(mdarray<double, 3> const& rf, mdarray<double, 3> const* dr, int ir, int i, int j, int q)
{
    return dr ? (*dr)(ir, i, q) * rf(ir, j, q) + rf(ir, i, q) * (*dr)(ir, j, q) : rf(ir, i, q) * rf(ir, j, q);
}

/// Use the same AW and LO radial derivatives for the valence tau and its orbital adjoint.
inline Spheric_kinetic_density_operator<std::complex<double>>
lapw_kinetic_density_operator(Radial_grid<double> const& grid__, basis_functions_index const& indexb__,
                              mdarray<double, 3> const& rf__, int lmax__)
{
    int nr = grid__.num_points(), nrf = indexb__.indexr().size();
    if (grid__.first() <= 0 || rf__.size(0) != static_cast<size_t>(nr) || rf__.size(1) != static_cast<size_t>(nrf) ||
        rf__.size(2) != 2) {
        RTE_THROW("invalid scalar LAPW radial basis for kinetic density");
    }
    mdarray<double, 2> radial({nr, nrf}), derivative({nr, nrf});
    for (int j = 0; j < nrf; j++) {
        for (int ir = 0; ir < nr; ir++) {
            radial(ir, j)     = rf__(ir, j, 0);
            derivative(ir, j) = rf__(ir, j, 1) / grid__[ir];
        }
    }
    return {grid__, indexb__, radial, lmax__, radial_wave_function_t::R, {}, derivative};
}

} // namespace sirius

#endif
