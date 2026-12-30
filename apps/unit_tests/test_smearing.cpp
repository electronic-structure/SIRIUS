/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <cmath>
#include <testing.hpp>
#include "core/constants.hpp"
#include "dft/smearing.hpp"

using namespace sirius;

/* Compare with the closed form -w/2 A_n H_{2n}(x/w) exp(-(x/w)^2), A_n = (-1)^n / (n! 4^n sqrt(pi)). */
int
test_methfessel_paxton_entropy()
{
    for (double w : {0.005, 0.01, 0.05}) {
        for (int i = -60; i <= 60; i++) {
            double t  = i * 0.1;
            double t2 = t * t;
            double g  = -0.5 * w * std::exp(-t2) / std::sqrt(pi);

            double ref[] = {g, -g * (4 * t2 - 2) / 4, g * (16 * t2 * t2 - 48 * t2 + 12) / 32};
            for (int n = 0; n <= 2; n++) {
                if (std::abs(smearing::methfessel_paxton::entropy(t * w, w, n) - ref[n]) > 1e-14) {
                    return n + 1;
                }
            }
        }
    }
    return 0;
}

/* The -TS term s(x) and the occupancy f(x) must satisfy s'(x) = x f'(x), otherwise the free energy is not
 * variational with respect to the occupancies. */
int
test_entropy_occupancy_consistency()
{
    using smearing::smearing_t;
    for (auto type : {smearing_t::gaussian, smearing_t::fermi_dirac, smearing_t::cold, smearing_t::methfessel_paxton}) {
        for (double w : {0.005, 0.05}) {
            auto f   = smearing::occupancy(type, w);
            auto s   = smearing::entropy(type, w);
            double h = 1e-4 * w;
            for (int i = -40; i <= 40; i++) {
                double x  = i * 0.1 * w;
                double ds = (s(x + h) - s(x - h)) / (2 * h);
                double df = (f(x + h) - f(x - h)) / (2 * h);
                if (std::abs(ds - x * df) > 1e-6) {
                    return 1;
                }
            }
        }
    }
    return 0;
}

/* First-order Methfessel-Paxton occupancies are negative above the Fermi level and satisfy f(-x) = 1 - f(x). */
int
test_methfessel_paxton_occupancy()
{
    double w = 0.01;
    if (smearing::methfessel_paxton::occupancy(-1.2 * w, w, 1) > -0.03) {
        return 1;
    }
    for (int i = 0; i <= 60; i++) {
        double x = i * 0.1 * w;
        double f = smearing::methfessel_paxton::occupancy(x, w, 1) + smearing::methfessel_paxton::occupancy(-x, w, 1);
        if (std::abs(f - 1) > 1e-14) {
            return 2;
        }
    }
    return 0;
}

/* delta(x) = f'(x) and dxdelta(x) = f''(x), compared in units of 1/w and 1/w^2. */
int
test_methfessel_paxton_derivatives()
{
    using mp = smearing::methfessel_paxton;
    for (int n = 0; n <= 2; n++) {
        for (double w : {0.005, 0.05}) {
            double h = 1e-4 * w;
            for (int i = -40; i <= 40; i++) {
                double x  = i * 0.1 * w;
                double d1 = (mp::occupancy(x + h, w, n) - mp::occupancy(x - h, w, n)) / (2 * h);
                double d2 = (mp::delta(x + h, w, n) - mp::delta(x - h, w, n)) / (2 * h);
                if (std::abs(mp::delta(x, w, n) - d1) * w > 1e-6) {
                    return 1;
                }
                if (std::abs(mp::dxdelta(x, w, n) - d2) * w * w > 1e-6) {
                    return 2;
                }
            }
        }
    }
    return 0;
}

int
main()
{
    int err{0};
    err += call_test("Methfessel-Paxton entropy", test_methfessel_paxton_entropy);
    err += call_test("Methfessel-Paxton occupancy", test_methfessel_paxton_occupancy);
    err += call_test("Methfessel-Paxton derivatives", test_methfessel_paxton_derivatives);
    err += call_test("consistency of entropy and occupancy", test_entropy_occupancy_consistency);
    return std::min(err, 1);
}
