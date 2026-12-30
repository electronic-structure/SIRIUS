/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file spline_derivative.hpp
 *
 *  \brief Spline derivative of many functions on the same radial grid.
 */

#ifndef __SPLINE_DERIVATIVE_HPP__
#define __SPLINE_DERIVATIVE_HPP__

#include <algorithm>
#include <cmath>
#include <vector>

#include "core/rte/rte.hpp"
#include "radial/radial_grid.hpp"

namespace sirius {

/// First derivative of many functions, defined on the same radial grid, at the points of this grid.
/** The result for each function is that of Spline::deriv(1, ir) after Spline::interpolate(). The matrix of the spline
 *  equations depends only on the grid: it is eliminated once, with the same pivoting as in Spline, and the inner loops
 *  run over the functions, which are stored contiguously for each radial point.
 *
 *  \param [in]  rgrid Radial grid.
 *  \param [in]  nf    Number of functions.
 *  \param [in]  f     Functions f(i, ir).
 *  \param [in]  ldf   Leading dimension of f.
 *  \param [out] df    Derivatives df(i, ir).
 *  \param [in]  lddf  Leading dimension of df.
 */
inline void
spline_derivative(Radial_grid<double> const& rgrid__, int nf__, double const* f__, int ldf__, double* df__, int lddf__)
{
    int const n = rgrid__.num_points();
    if (n < 4) {
        RTE_THROW("at least four radial points are required");
    }

    /* tridiagonal matrix, see Spline::interpolation_matrix() */
    std::vector<double> dl(n, 0), d(n, 0), du(n, 0);
    for (int i = 0; i < n - 2; i++) {
        d[i + 1] = (rgrid__.x(i + 2) - rgrid__.x(i)) * 2.0;
    }
    for (int i = 0; i < n - 1; i++) {
        du[i] = rgrid__.dx(i);
        dl[i] = rgrid__.dx(i);
    }
    double h0 = rgrid__.dx(0);
    double h1 = rgrid__.dx(1);
    d[0]      = h0 - (h1 / h0) * h1;
    du[0]     = h1 * ((h1 / h0) + 1) + 2 * (h0 + h1);
    h0        = rgrid__.dx(n - 2);
    h1        = rgrid__.dx(n - 3);
    d[n - 1]  = h0 - (h1 / h0) * h1;
    dl[n - 2] = h1 * ((h1 / h0) + 1) + 2 * (h0 + h1);

    /* second derivatives of the splines (right-hand sides at first) */
    std::vector<double> m_data(static_cast<size_t>(nf__) * n);
    auto m = [&](int ir) { return m_data.data() + static_cast<size_t>(nf__) * ir; };
    auto f = [&](int ir) { return f__ + static_cast<size_t>(ldf__) * ir; };

    for (int i = 0; i < n - 2; i++) {
        double const a   = 6.0 / rgrid__.dx(i);
        double const b   = 6.0 / rgrid__.dx(i + 1);
        double const* f0 = f(i);
        double const* f1 = f(i + 1);
        double const* f2 = f(i + 2);
        double* r        = m(i + 1);
        #pragma omp simd
        for (int j = 0; j < nf__; j++) {
            r[j] = (f2[j] - f1[j]) * b - (f1[j] - f0[j]) * a;
        }
    }
    std::copy(m(1), m(1) + nf__, m(0));
    std::copy(m(n - 2), m(n - 2) + nf__, m(n - 1));

    /* forward elimination with partial pivoting */
    for (int i = 0; i < n - 1; i++) {
        double* b0 = m(i);
        double* b1 = m(i + 1);
        if (std::abs(d[i]) >= std::abs(dl[i])) {
            double const mult = dl[i] / d[i];
            d[i + 1] -= mult * du[i];
            dl[i] = 0;
            #pragma omp simd
            for (int j = 0; j < nf__; j++) {
                b1[j] -= mult * b0[j];
            }
        } else {
            double const mult = d[i] / dl[i];
            double const tmp  = d[i + 1];
            d[i]              = dl[i];
            d[i + 1]          = du[i] - mult * tmp;
            du[i]             = tmp;
            /* from now on dl is the second upper diagonal */
            dl[i] = 0;
            if (i < n - 2) {
                dl[i]     = du[i + 1];
                du[i + 1] = -mult * dl[i];
            }
            #pragma omp simd
            for (int j = 0; j < nf__; j++) {
                double const t = b0[j];
                b0[j]          = b1[j];
                b1[j]          = t - mult * b1[j];
            }
        }
    }

    /* back substitution */
    for (int i = n - 1; i >= 0; i--) {
        if (d[i] == 0) {
            RTE_THROW("singular matrix of the spline equations");
        }
        double const di  = 1.0 / d[i];
        double const c1  = (i < n - 1) ? du[i] : 0.0;
        double const c2  = (i < n - 2) ? dl[i] : 0.0;
        double* b        = m(i);
        double const* b1 = m(std::min(i + 1, n - 1));
        double const* b2 = m(std::min(i + 2, n - 1));
        for (int j = 0; j < nf__; j++) {
            b[j] = (b[j] - c1 * b1[j] - c2 * b2[j]) * di;
        }
    }

    for (int i = 0; i < n; i++) {
        /* the last point is the end of the last segment */
        int const k      = std::min(i, n - 2);
        double const h   = rgrid__.dx(k);
        double const hi  = 1.0 / h;
        double const c0  = (i == k) ? -h / 3.0 : h / 6.0;
        double const c1  = (i == k) ? -h / 6.0 : h / 3.0;
        double const* f0 = f(k);
        double const* f1 = f(k + 1);
        double const* m0 = m(k);
        double const* m1 = m(k + 1);
        double* df       = df__ + static_cast<size_t>(lddf__) * i;
        #pragma omp simd
        for (int j = 0; j < nf__; j++) {
            df[j] = (f1[j] - f0[j]) * hi + c0 * m0[j] + c1 * m1[j];
        }
    }
}

} // namespace sirius

#endif // __SPLINE_DERIVATIVE_HPP__
