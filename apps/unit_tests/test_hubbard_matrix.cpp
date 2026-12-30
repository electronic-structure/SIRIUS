/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <cmath>
#include <cstdio>
#include "unit_cell/hubbard_orbitals_descriptor.hpp"
#include "testing.hpp"

using namespace sirius;

/* The spherical averages of the on-site interaction matrix must reproduce the input U and J:
 *   U     = 1 / (2l+1)^2    \sum_{mm'} <mm'|V|mm'>
 *   U - J = 1 / (2l (2l+1)) \sum_{mm'} (<mm'|V|mm'> - <mm'|V|m'm>)
 */
int
test_hubbard_matrix()
{
    double const U{0.3};
    double const J{0.05};
    double const tol{1e-5}; /* F^6(J) is defined with a rounded prefactor */

    int result{0};
    for (int l = 0; l <= 3; l++) {
        hubbard_orbital_descriptor hub(l + 1, l, -1, 0.0, J, U, {J, 0.0, 0.0}, 0.0, 0.0, 0.0, std::vector<double>(),
                                       Spline<double>(), true, -1);

        int const n = 2 * l + 1;
        double direct{0};
        double exchange{0};
        double min_exchange{1e10};
        for (int m1 = 0; m1 < n; m1++) {
            for (int m2 = 0; m2 < n; m2++) {
                direct += hub.hubbard_matrix(m1, m2, m1, m2);
                exchange += hub.hubbard_matrix(m1, m2, m2, m1);
                min_exchange = std::min(min_exchange, hub.hubbard_matrix(m1, m2, m2, m1));
            }
        }
        double const U_avg = direct / (n * n);
        /* J is not defined for a single s orbital */
        double const J_avg = (l == 0) ? J : U_avg - (direct - exchange) / (2 * l * n);

        std::printf("l = %i, U = %.8f, J = %.8f, smallest exchange integral = %.8f\n", l, U_avg, J_avg, min_exchange);

        if (std::abs(U_avg - U) > tol || std::abs(J_avg - J) > tol || min_exchange < -tol) {
            result++;
        }
    }
    return result;
}

int
main(int argn, char** argv)
{
    return call_test(argv[0], test_hubbard_matrix);
}
