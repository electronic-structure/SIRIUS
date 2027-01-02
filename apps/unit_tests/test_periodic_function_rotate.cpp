/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "testing_context.hpp"
#include "function3d/periodic_function.hpp"
#include "mixer/mixer_functions.hpp"
#include "sirius_init.hpp"
#include "core/json.hpp"

using namespace sirius;

/* rotate() of the mixer must give x' = c x + s y and y' = c y - s x for the values on the real-space grid and for the
   plane-wave coefficients: the inner products of the mixer use one or the other */
static int
test_periodic_function_rotate()
{
    auto conf = R"({"parameters":{"electronic_structure_method":"pseudopotential","use_symmetry":false,
        "pw_cutoff":6.0,"gk_cutoff":2.0,"num_bands":4,"xc_functionals":[]},
        "control":{"processing_unit":"CPU","verbosity":0}})"_json;
    auto ctx  = create_simulation_context(conf, {{7, 0, 0}, {0, 7, 0}, {0, 0, 7}}, 1, {{0, 0, 0}}, false, false);

    Periodic_function<double> x(*ctx);
    Periodic_function<double> y(*ctx);

    /* distinct values of the two functions */
    auto value = [](int f, size_t i) { return std::sin(1.0 + 2 * f + 0.01 * i); };
    auto coeff = [&](int f, size_t i) { return std::complex<double>(value(f, i), value(f + 2, i)); };

    for (size_t i = 0; i < x.rg().values().size(); i++) {
        x.rg().value(i) = value(0, i);
        y.rg().value(i) = value(1, i);
    }
    for (int ig = 0; ig < x.rg().gvec().count(); ig++) {
        x.rg().f_pw_local(ig) = coeff(0, ig);
        y.rg().f_pw_local(ig) = coeff(1, ig);
    }

    double const c{0.6};
    double const s{0.8};
    mixer::periodic_function_property().rotate(c, s, x, y);

    double error_rg{0};
    for (size_t i = 0; i < x.rg().values().size(); i++) {
        error_rg = std::max(error_rg, std::abs(x.rg().value(i) - (c * value(0, i) + s * value(1, i))));
        error_rg = std::max(error_rg, std::abs(y.rg().value(i) - (c * value(1, i) - s * value(0, i))));
    }
    double error_pw{0};
    for (int ig = 0; ig < x.rg().gvec().count(); ig++) {
        error_pw = std::max(error_pw, std::abs(x.rg().f_pw_local(ig) - (c * coeff(0, ig) + s * coeff(1, ig))));
        error_pw = std::max(error_pw, std::abs(y.rg().f_pw_local(ig) - (c * coeff(1, ig) - s * coeff(0, ig))));
    }

    std::printf("max. error: real space %.2e, plane waves %.2e\n", error_rg, error_pw);

    double const tol{1e-12};
    return (error_rg > tol || error_pw > tol) ? 1 : 0;
}

int
main()
{
    sirius::initialize(true);
    int status = call_test("rotate() of a periodic function", test_periodic_function_rotate);
    sirius::finalize();
    return status;
}
