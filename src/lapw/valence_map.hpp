/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef __LAPW_VALENCE_MAP_HPP__
#define __LAPW_VALENCE_MAP_HPP__

#include "k_point/k_point.hpp"
#include "lapw/matching_coefficients.hpp"

namespace sirius {

inline r3::matrix<double>
lapw_strain(Unit_cell const& uc, xc_geometry_direction_t const& geometry)
{
    r3::matrix<double> da;
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            da(i, j) = geometry.lattice[i + 3 * j];
        }
    }
    return dot(da, uc.inverse_lattice_vectors());
}

/// Map independent coefficients to augmented-wave and local-orbital coefficients of one atom.
inline matrix<std::complex<double>>
lapw_atom_map(K_point<double> const& kp, Atom const& atom, lapw_radial_basis_t const& rb, int lo_offset,
              lapw_radial_basis_t::radial_response_t const* radial, r3::vector<double> const* dx,
              r3::matrix<double> const& strain)
{
    auto const& g = kp.gkvec();
    int naw = atom.type().mt_aw_basis_size(), mt = atom.type().mt_basis_size();
    matrix<std::complex<double>> m({mt, kp.gklo_basis_size()}), alm({g.count(), naw});
    m.zero();
    auto insert = [&]() {
        for (int i = 0; i < naw; ++i)
            for (int j = 0; j < g.count(); ++j)
                m(i, g.offset() + j) += alm(j, i);
    };
    auto const& matching = kp.alm_coeffs_loc();
    if (!radial && !dx) {
        matching.generate<false>(atom, alm, rb);
        insert();
    }
    if (radial) {
        matching.generate_potential_response<false>(atom, *radial, alm, rb);
        insert();
    }
    if (dx) {
        matching.generate_geometry_response<false>(atom, *dx, strain, alm, rb);
        insert();
    }
    kp.comm().allreduce(m.at(memory_t::host), m.size());
    if (!radial && !dx) {
        for (int i = naw; i < mt; ++i) {
            m(i, lo_offset + i - naw) = 1;
        }
    }
    return m;
}

} // namespace sirius

#endif
