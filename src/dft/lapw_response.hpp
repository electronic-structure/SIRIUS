/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef __LAPW_RESPONSE_HPP__
#define __LAPW_RESPONSE_HPP__

#include "density/lapw_valence_fields.hpp"
#include "hamiltonian/lapw_matrix_response.hpp"
#include "hamiltonian/lapw_valence_response.hpp"

namespace sirius {

/// Orbital part of the linearized external-XC SCF iteration. Keep the reference Hamiltonian fixed.
class LAPW_response
{
    Hamiltonian0<double> const& h_;
    K_point_set& ks_;
    LAPW_valence_response spectrum_;
    std::vector<mdarray<std::complex<double>, 3>> occupied_;

  public:
    struct result_t
    {
        Field4D rho, tau;
        double band_energy, core_energy, entropy;
        int iterations{0};
        double residual{0};
    };

    LAPW_response(Hamiltonian0<double> const& h, K_point_set& ks);

    /// Given the changed Hartree potential and raw XC covectors, return the changed physical fields.
    result_t
    potential_response(Periodic_function<double> const& dv, lapw_xc_field_adjoint_t const& dxc,
                       xc_geometry_direction_t const* geometry = nullptr) const;
    /// Solve (I-J) x = rhs with J the full Hartree/XC/orbital SCF derivative at fixed geometry.
    result_t
    solve(Density const& density, result_t const& rhs, double tolerance, int max_iterations) const;

    /// Self-consistent response to independent Cartesian atom and lattice-column changes.
    result_t
    geometry_response(Density const& density, xc_geometry_direction_t const& direction, double tolerance,
                      int max_iterations) const;
    /// Directional derivative of the finite-temperature energy of the converged LAPW calculation.
    double
    free_energy_derivative(Density const& density, xc_geometry_direction_t const& direction, result_t const& response,
                           xc_geometry_derivatives_t const& explicit_xc) const;
};

} // namespace sirius

#endif
