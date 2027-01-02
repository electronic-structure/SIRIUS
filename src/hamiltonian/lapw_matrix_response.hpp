/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef __LAPW_MATRIX_RESPONSE_HPP__
#define __LAPW_MATRIX_RESPONSE_HPP__

#include "hamiltonian.hpp"
#include "potential/potential.hpp"

namespace sirius {

/// Fourier coefficients of the change in interstitial volume fraction at fixed sphere radii.
std::vector<std::complex<double>>
lapw_interstitial_mask_derivative(Unit_cell const& uc, fft::Gvec const& gvec, xc_geometry_direction_t const& direction,
                                  r3::matrix<double> const& strain);

/// First variation of the scalar/collinear external-XC LAPW eigenproblem at fixed sphere radii.
/// Construct collectively on the context. Assembly only uses the current k-point communicator.
class LAPW_matrix_response
{
    Hamiltonian0<double> const& h_;
    xc_geometry_direction_t const* geometry_;
    std::vector<lapw_radial_basis_t::radial_response_t> const* radial_;
    r3::matrix<double> strain_;
    std::vector<std::complex<double>> mask_;
    std::vector<std::vector<std::complex<double>>> potential_, tau_;
    std::vector<std::vector<matrix<std::complex<double>>>> atom_;

  public:
    /// dvs is the full spherical radial-equation potential variation by symmetry class.
    /// dv contributes only its nonspherical MT part and interstitial values.
    LAPW_matrix_response(Hamiltonian0<double> const& h, xc_geometry_direction_t const* geometry,
                         std::vector<lapw_radial_basis_t::radial_response_t> const* radial,
                         std::vector<std::vector<double>> const& dvs, Periodic_function<double> const* dv = nullptr,
                         lapw_xc_field_adjoint_t const* dxc = nullptr);
    void
    apply(K_point<double> const& kp, int spin, la::dmatrix<std::complex<double>>& dh,
          la::dmatrix<std::complex<double>>& ds) const;
};

} // namespace sirius

#endif
