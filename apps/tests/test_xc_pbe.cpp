/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Compare the vectorised LDA, PBE and PBEsol functionals with Libxc on points from the tail of an atom to its core. */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>
#include <xc.h>

#include "potential/xc_pbe.hpp"

using namespace sirius;

/* largest relative difference of all points for which use__(i) is true */
template <typename F>
static double
diff(std::vector<double> const& a__, std::vector<double> const& b__, int stride__, int offs__, F&& use__, int& where__)
{
    double d{0};
    for (size_t i = 0; i < a__.size(); i++) {
        if (!use__(i)) {
            continue;
        }
        double r = b__[i * stride__ + offs__];
        double x = std::abs(a__[i] - r) / std::max(std::abs(r), 1e-6);
        if (!(x <= d)) {
            d       = x;
            where__ = static_cast<int>(i);
        }
    }
    return d;
}

int
main(int argn, char** argv)
{
    int const n = 200000;
    std::mt19937_64 gen(42);
    std::uniform_real_distribution<double> u(0, 1);

    std::vector<double> up(n), dn(n), rho(n), suu(n), sud(n), sdd(n), sig(n), rho2(2 * n), sig2(3 * n);
    for (int i = 0; i < n; i++) {
        /* total density between 1e-17 and 1e4 */
        double r = std::pow(10.0, -17 + 21 * u(gen));
        /* any polarisation, often complete or zero */
        double z = 2 * u(gen) - 1;
        switch (i % 8) {
            case 0: {
                z = 1;
                break;
            }
            case 1: {
                z = 0;
                break;
            }
            case 2: {
                z = -1 + std::pow(10.0, -16 * u(gen));
                break;
            }
        }
        up[i]  = 0.5 * r * (1 + z);
        dn[i]  = 0.5 * r * (1 - z);
        rho[i] = r;
        /* reduced gradients from 0.001 to 100 */
        auto g    = [&](double r__) { return std::pow(10.0, -3 + 5 * u(gen)) * std::pow(r__, 4.0 / 3); };
        double gu = g(up[i]), gd = g(dn[i]);
        suu[i] = gu * gu;
        sdd[i] = gd * gd;
        sud[i] = gu * gd * (2 * u(gen) - 1);
        sig[i] = suu[i] + 2 * sud[i] + sdd[i];
        if (i % 97 == 0) {
            suu[i] = sdd[i] = sud[i] = sig[i] = 0;
        }
        rho2[2 * i] = up[i], rho2[2 * i + 1] = dn[i];
        sig2[3 * i] = suu[i], sig2[3 * i + 1] = sud[i], sig2[3 * i + 2] = sdd[i];
    }

    int err{0};
    for (int id : {XC_LDA_X, XC_LDA_C_PZ, XC_LDA_C_PW, XC_LDA_C_PW_MOD, XC_GGA_X_PBE, XC_GGA_C_PBE, XC_GGA_X_PBE_SOL,
                   XC_GGA_C_PBE_SOL}) {
        for (int ns : {1, 2}) {
            xc_func_type f;
            xc_func_init(&f, id, ns);
            xc_func_set_dens_threshold(&f, 1e-14);

            std::vector<double> e(n), v(2 * n), s(3 * n), e1(n), vu(n), vd(n), s1(n), s2(n), s3(n);
            auto t0 = std::chrono::steady_clock::now();
            bool const lda = (f.info->family == XC_FAMILY_LDA);
            if (lda) {
                xc_lda_exc_vxc(&f, n, ns == 1 ? rho.data() : rho2.data(), e.data(), v.data());
            } else if (ns == 1) {
                xc_gga_exc_vxc(&f, n, rho.data(), sig.data(), e.data(), v.data(), s.data());
            } else {
                xc_gga_exc_vxc(&f, n, rho2.data(), sig2.data(), e.data(), v.data(), s.data());
            }
            auto t1 = std::chrono::steady_clock::now();
            bool done{false};
            if (lda && ns == 1) {
                done = pbe::evaluate_lda(f, n, rho.data(), e1.data(), vu.data());
            } else if (lda) {
                done = pbe::evaluate_lda(f, n, up.data(), dn.data(), e1.data(), vu.data(), vd.data());
            } else if (ns == 1) {
                done = pbe::evaluate(f, n, rho.data(), sig.data(), e1.data(), vu.data(), s1.data());
            } else {
                done = pbe::evaluate(f, n,
                                     {up.data(), dn.data(), suu.data(), sud.data(), sdd.data(), vu.data(), vd.data(),
                                      s1.data(), s2.data(), s3.data(), e1.data()});
            }
            auto t2 = std::chrono::steady_clock::now();
            if (!done) {
                std::printf("functional %i is not implemented\n", id);
                err++;
                continue;
            }
            auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
            std::printf("functional %i, %i spin(s): Libxc %.0f ns, vectorised %.0f ns per point\n", id, ns,
                        1e9 * sec(t0, t1) / n, 1e9 * sec(t1, t2) / n);
            /* differences of nearly equal numbers lose digits, in Libxc as well as here: exp(x) - 1 at very small
             * densities and derivatives with respect to the polarisation close to +1 and -1 */
            auto hard = [&](int i__) {
                return rho[i__] < 1e-9 || (ns == 2 && std::min(up[i__], dn[i__]) < 1e-6 * rho[i__]);
            };
            auto check = [&](char const* name__, std::vector<double> const& a__, std::vector<double> const& b__,
                             int stride__, int offs__) {
                for (bool h : {false, true}) {
                    int w{0};
                    double d = diff(a__, b__, stride__, offs__, [&](int i__) { return hard(i__) == h; }, w);
                    bool ok  = d < (h ? 1e-6 : 1e-9);
                    std::printf("  %-10s %s relative difference %.2e at rho = %.3e, zeta = %.17f %s\n", name__,
                                h ? "other " : "normal", d, rho[w], (up[w] - dn[w]) / rho[w], ok ? "" : "ERROR");
                    err += !ok;
                }
            };
            check("e", e1, e, 1, 0);
            check("vrho_up", vu, v, ns, 0);
            check("vsigma_uu", s1, s, ns == 1 ? 1 : 3, 0);
            if (ns == 2) {
                check("vrho_dn", vd, v, 2, 1);
                check("vsigma_ud", s2, s, 3, 1);
                check("vsigma_dd", s3, s, 3, 2);
            }
            xc_func_end(&f);
        }
    }
    std::printf(err ? "Failed\n" : "Passed\n");
    return err != 0;
}
