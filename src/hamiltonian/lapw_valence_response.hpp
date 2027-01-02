/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef __LAPW_VALENCE_RESPONSE_HPP__
#define __LAPW_VALENCE_RESPONSE_HPP__

#include "hamiltonian.hpp"
#include "k_point/k_point_set.hpp"

namespace sirius {

/// Linear response of the scalar or collinear generalized eigenproblem at fixed electron count.
class LAPW_valence_response
{
  public:
    using matrix_t    = la::dmatrix<std::complex<double>>;
    using direction_t = std::function<void(K_point<double> const&, int, matrix_t&, matrix_t&)>;

    struct result_t
    {
        /// d(C f C^H) in independent plane-wave/local-orbital order, per local k-point and spin.
        std::vector<mdarray<std::complex<double>, 3>> density;
        double band_energy{0};
        double entropy{0}; // derivative of the smearing contribution to the free energy
    };

    LAPW_valence_response(Hamiltonian0<double> const& h0__, K_point_set& ks__);

    /// Unperturbed C f C^H for the separate derivative of the moving basis functions.
    std::vector<mdarray<std::complex<double>, 3>>
    density_matrices() const;

    /// Fill dH and dS in the reference basis. The unoccupied spectrum contributes to orbital mixing.
    result_t
    apply(direction_t const& direction__) const;

  private:
    struct spectrum_t
    {
        mdarray<std::complex<double>, 2> c;
        std::vector<double> e, f, slope;
    };
    K_point_set& ks_;
    bool fixed_spin_;
    std::vector<std::array<spectrum_t, 2>> spectra_;
};

} // namespace sirius

#endif
