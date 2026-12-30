/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <testing.hpp>
#include "symmetry/lattice.hpp"

/* Lattice symmetries must form a group for any lattice and any tolerance. In a slightly distorted lattice the metric
 * tensor errors of the operations are different and the tolerance can fall in between them. */

using namespace sirius;

/* check the number of operations, the group property and the metric tensor error */
int
check(r3::matrix<double> const& lv__, double tol__, size_t num_sym__)
{
    auto lat_sym = find_lat_sym(lv__, tol__);

    if (lat_sym.size() != num_sym__) {
        std::cout << "wrong number of symmetries: " << lat_sym.size() << ", expected: " << num_sym__
                  << ", tolerance: " << tol__ << std::endl;
        return 1;
    }
    for (auto& R1 : lat_sym) {
        if (metric_tensor_error(lv__, R1) >= tol__) {
            return 2;
        }
        for (auto& R2 : lat_sym) {
            if (std::find(lat_sym.begin(), lat_sym.end(), dot(R1, R2)) == lat_sym.end()) {
                return 3;
            }
        }
    }
    return 0;
}

int
test_lat_sym()
{
    double const a{10.18};

    /* perfect lattices */
    r3::matrix<double> sc({{a, 0, 0}, {0, a, 0}, {0, 0, a}});
    r3::matrix<double> fcc({{0, a, a}, {a, 0, a}, {a, a, 0}});
    r3::matrix<double> hex({{a, -a / 2, 0}, {0, a * std::sqrt(3.0) / 2, 0}, {0, 0, 1.6 * a}});
    /* nearly cubic cells from variable-cell relaxations of Si8; both are close to a rhombohedral lattice */
    auto lv1 = r3::matrix<double>({{1.015897115, 0.000844400, 0.000844613},
                                   {0.000844400, 1.015897079, 0.000843972},
                                   {0.000844613, 0.000843972, 1.015897133}}) *
               a;
    auto lv2 = r3::matrix<double>({{1.045457479, 0.000224576, 0.000223803},
                                   {0.000224576, 1.045457470, 0.000224135},
                                   {0.000223804, 0.000224136, 1.045457402}}) *
               a;

    struct
    {
        r3::matrix<double> lv;
        double tol;
        size_t num_sym;
    } const tests[] = {
            {sc, 1e-6, 48},
            {fcc, 1e-6, 48},
            {hex, 1e-6, 24},
            /* tolerance is larger than all the errors */
            {lv1, 1e-3, 12},
            {lv2, 1e-3, 12},
            /* tolerance is in between the errors: 6 operations are below it, but only 4 of them form a group */
            {lv1, 1e-4, 4},
            {lv2, 1e-4, 4},
            /* tolerance is smaller than all the errors */
            {lv1, 1e-6, 2},
            {lv2, 1e-6, 2}};

    for (auto& t : tests) {
        if (int ierr = check(t.lv, t.tol, t.num_sym)) {
            return ierr;
        }
    }
    return 0;
}

int
main(int argn, char** argv)
{
    return call_test(argv[0], test_lat_sym);
}
