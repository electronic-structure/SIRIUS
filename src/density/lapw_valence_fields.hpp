/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef __LAPW_VALENCE_FIELDS_HPP__
#define __LAPW_VALENCE_FIELDS_HPP__

#include "function3d/field4d.hpp"
#include "k_point/k_point_set.hpp"
#include "lapw/lapw_radial_basis.hpp"

namespace sirius {

struct lapw_valence_fields_t
{
    Field4D rho, tau;
};

/// Valence rho and tau from independent PW/LO density matrices in local-k-point order.
/// With a geometry or radial direction, return the basis derivative at fixed matrices.
/// The coefficient derivative is obtained by applying the unperturbed map to dP.
/// Muffin-tin fields use atom-centred coordinates, Fourier fields fractional cell coordinates.
lapw_valence_fields_t
lapw_valence_fields(K_point_set& ks__, LAPW_radial_basis const& basis__,
                    std::vector<mdarray<std::complex<double>, 3>> const& p__,
                    xc_geometry_direction_t const* geometry__                           = nullptr,
                    std::vector<lapw_radial_basis_t::radial_response_t> const* radial__ = nullptr);

} // namespace sirius

#endif
