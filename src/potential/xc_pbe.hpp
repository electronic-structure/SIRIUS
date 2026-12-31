/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file xc_pbe.hpp
 *
 *  \brief Vectorised LDA, PBE and PBEsol exchange and correlation.
 *
 *  Libxc computes one point after another; this is a large part of the host work of a small crystal. The
 *  functions below compute the same energy density and first derivatives for a block of points in one vectorised loop.
 *  Thresholds and the treatment of points at the thresholds are those of Libxc 7 and the results agree with Libxc to
 *  rounding (see apps/tests/test_xc_pbe.cpp).
 */

#ifndef __XC_PBE_HPP__
#define __XC_PBE_HPP__

#include <xc.h>
#if (XC_MAJOR_VERSION >= 7)
#include <xc_funcs.h>
#endif

namespace sirius {

namespace pbe {

/// Parameters of the exchange enhancement factor.
struct exchange_t
{
    double kappa;
    double mu;
    double dens_threshold;
    double sigma_threshold;
};

/// Parameters of the gradient correction to correlation.
struct correlation_t
{
    double beta;
    double dens_threshold;
    double sigma_threshold;
    double zeta_threshold;
};

/// Exchange without spin polarisation; arguments as in xc_gga_exc_vxc() of Libxc.
void
exchange(exchange_t const& p__, int n__, double const* rho__, double const* sigma__, double* e__, double* vrho__,
         double* vsigma__);

/// Correlation without spin polarisation.
void
correlation(correlation_t const& p__, int n__, double const* rho__, double const* sigma__, double* e__, double* vrho__,
            double* vsigma__);

/// Compute exc and vxc of the exchange and of the Perdew-Zunger and Perdew-Wang correlation of LDA.
/** Arguments as in xc_lda_exc_vxc() of Libxc. Returns false if the functional is another one, see evaluate(). */
bool
evaluate_lda(xc_func_type const& f__, int n__, double const* rho__, double* e__, double* vrho__);

/// Spin-polarised version; spin components are in separate arrays.
bool
evaluate_lda(xc_func_type const& f__, int n__, double const* rho_up__, double const* rho_dn__, double* e__,
             double* vrho_up__, double* vrho_dn__);

/// Input and output arrays of a spin-polarised calculation.
struct spin_arrays_t
{
    double const* rho_up;
    double const* rho_dn;
    double const* sigma_uu;
    double const* sigma_ud;
    double const* sigma_dd;
    double* vrho_up;
    double* vrho_dn;
    double* vsigma_uu;
    double* vsigma_ud;
    double* vsigma_dd;
    double* e;
};

/// Exchange with spin polarisation.
void
exchange(exchange_t const& p__, int n__, spin_arrays_t const& a__);

/// Correlation with spin polarisation.
void
correlation(correlation_t const& p__, int n__, spin_arrays_t const& a__);

/// Compute exc and its first derivatives with the functions above.
/** Returns false if they do not cover the functional; nothing is done then and Libxc has to be called. */
bool
evaluate(xc_func_type const& f__, int n__, double const* rho__, double const* sigma__, double* e__, double* vrho__,
         double* vsigma__);

/// Spin-polarised version.
bool
evaluate(xc_func_type const& f__, int n__, spin_arrays_t const& a__);

} // namespace pbe

} // namespace sirius

#endif
