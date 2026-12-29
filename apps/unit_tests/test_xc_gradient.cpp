/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Spin-polarized GGA and meta-GGA functionals have to be finite where the gradients of the spin-up and spin-down
 * densities cancel, and must agree there with the limit of a small total gradient. */

#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <testing.hpp>
#include "potential/xc_functional_base.hpp"

using namespace sirius;

/// Return e, vrho_up, vrho_dn, vsigma_uu, vsigma_ud, vsigma_dd.
static std::array<double, 6>
evaluate(XC_functional_base const& xc__, double rho_up__, double rho_dn__, double s_uu__, double s_ud__, double s_dd__)
{
    std::array<double, 6> r{};
    if (xc__.is_gga()) {
        xc__.get_gga(1, &rho_up__, &rho_dn__, &s_uu__, &s_ud__, &s_dd__, &r[1], &r[2], &r[3], &r[4], &r[5], &r[0]);
    } else {
        double rho[]   = {rho_up__, rho_dn__};
        double sigma[] = {s_uu__, s_ud__, s_dd__};
        double tau[]   = {rho_up__, rho_dn__};
        double vtau[]  = {0, 0};
        xc__.get_meta(1, rho, sigma, tau, &r[1], &r[3], vtau, &r[0]);
        if (!std::isfinite(vtau[0]) || !std::isfinite(vtau[1])) {
            r[0] = std::nan("");
        }
    }
    return r;
}

int
test_xc_gradient()
{
    int err{0};
    /* spin densities and sigma_uu = sigma_dd, as found in the verification tests */
    std::array<double, 3> const points[] = {{7.278178e-03, 7.278178e-03, 1.09352820755508038e-04},
                                            {4.252512e+00, 4.193607e+00, 3.38662956065651023e-05},
                                            {4.302830e+00, 4.273377e+00, 3.68422490810579924e-08}};

    /* not P86: it depends on the square root of the total sigma, and is not within the tolerance at the reference point */
    for (std::string name : {"XC_GGA_X_PBE", "XC_GGA_C_PBE", "XC_GGA_X_PBE_SOL", "XC_GGA_C_PBE_SOL", "XC_GGA_C_PW91",
                             "XC_MGGA_C_SCAN", "XC_MGGA_C_TPSS", "XC_MGGA_C_REVTPSS"}) {
        XC_functional_base xc(name, 1.0, 2);
        for (auto const& p : points) {
            auto s   = p[2];
            auto ref = evaluate(xc, p[0], p[1], s, -s * (1 - 1e-7), s);
            /* zero, and slightly negative total gradient */
            for (double x : {1.0, 1.0 + 4e-16, 1.0 + 1e-12}) {
                auto val = evaluate(xc, p[0], p[1], s, -s * x, s);
                for (int i = 0; i < 6; i++) {
                    if (!std::isfinite(val[i]) || std::abs(val[i] - ref[i]) > 1e-5 * (1 + std::abs(ref[i]))) {
                        std::cout << name << " rho: " << p[0] << " " << p[1] << " sigma: " << s << " x - 1: " << x - 1
                                  << " output " << i << ": " << val[i] << " reference: " << ref[i] << std::endl;
                        err++;
                    }
                }
            }
        }
    }
    return err;
}

int
main(int argn, char** argv)
{
    return call_test("test_xc_gradient", test_xc_gradient);
}
