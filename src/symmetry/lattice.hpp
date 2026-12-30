/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file lattice.hpp
 *
 *  \brief Crystal lattice functions.
 */

#include <algorithm>
#include "core/r3/r3.hpp"
#include "core/rte/rte.hpp"

#ifndef __LATTICE_HPP__
#define __LATTICE_HPP__

namespace sirius {

/// Compute a metric tensor.
inline auto
metric_tensor(r3::matrix<double> const& lat_vec__)
{
    return dot(transpose(lat_vec__), lat_vec__);
}

/// Compute error of the symmetry-transformed metric tensor.
inline double
metric_tensor_error(r3::matrix<double> const& lat_vec__, r3::matrix<int> const& R__)
{
    auto mt = metric_tensor(lat_vec__);

    double diff{0};
    auto mt1 = dot(dot(transpose(R__), mt), R__);
    for (int i : {0, 1, 2}) {
        for (int j : {0, 1, 2}) {
            diff = std::max(diff, std::abs(mt1(i, j) - mt(i, j)));
        }
    }
    return diff;
}

/// Check if a set of rotation matrices is closed under multiplication.
/** A finite closed set of matrices with a determinant of +/-1 is a group. */
inline bool
is_group(std::vector<r3::matrix<int>> const& ops__)
{
    for (auto& R1 : ops__) {
        for (auto& R2 : ops__) {
            if (std::find(ops__.begin(), ops__.end(), r3::dot(R1, R2)) == ops__.end()) {
                return false;
            }
        }
    }
    return true;
}

/// Find symmetry operations of the lattice.
/** Operations are selected by comparing the error of the transformed metric tensor with a tolerance. In a slightly
 *  distorted lattice (for example, during the variable-cell relaxation) the errors of the operations are different and
 *  the tolerance can fall in between them. The selected operations then don't form a group. In this case the
 *  operations with the largest error are removed until the rest is a group, which is the same as finding the largest
 *  tolerance below the requested one that gives a group. Identity and inversion have zero error and always remain.
 *
 *  \param [in]  lat_vec   Lattice vectors in column order.
 *  \param [in]  tol       Tolerance for the metric tensor error.
 *  \param [out] mt_error  Maximum metric tensor error of all trial operations.
 */
inline auto
find_lat_sym(r3::matrix<double> const& lat_vec__, double tol__, double* mt_error__ = nullptr)
{
    std::vector<r3::matrix<int>> lat_sym;
    /* metric tensor errors of the selected operations */
    std::vector<double> errors;

    auto r = {-1, 0, 1};

    double mt_error_max{0};

    for (int i00 : r) {
        for (int i01 : r) {
            for (int i02 : r) {
                for (int i10 : r) {
                    for (int i11 : r) {
                        for (int i12 : r) {
                            for (int i20 : r) {
                                for (int i21 : r) {
                                    for (int i22 : r) {
                                        /* build a trial symmetry operation */
                                        r3::matrix<int> R({{i00, i01, i02}, {i10, i11, i12}, {i20, i21, i22}});
                                        /* valid symmetry operation has a determinant of +/- 1 */
                                        if (std::abs(R.det()) == 1) {
                                            auto mt_error = metric_tensor_error(lat_vec__, R);
                                            mt_error_max  = std::max(mt_error_max, mt_error);
                                            /* metric tensor should be invariant under symmetry operation */
                                            if (mt_error < tol__) {
                                                lat_sym.push_back(R);
                                                errors.push_back(mt_error);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (mt_error__) {
        *mt_error__ = mt_error_max;
    }

    if (lat_sym.size() == 0 || lat_sym.size() > 48) {
        std::stringstream s;
        s << "wrong number of lattice symmetries: " << lat_sym.size() << std::endl
          << "  lattice vectors : " << lat_vec__ << std::endl
          << "  tolerance : " << tol__ << std::endl
          << "  metric tensor error : " << mt_error_max;
        RTE_THROW(s);
    }

    /* keep only the operations that form a group */
    while (!is_group(lat_sym)) {
        auto const max_error = *std::max_element(errors.begin(), errors.end());
        for (size_t i = lat_sym.size(); i-- > 0;) {
            if (errors[i] == max_error) {
                lat_sym.erase(lat_sym.begin() + i);
                errors.erase(errors.begin() + i);
            }
        }
    }

    return lat_sym;
}

} // namespace sirius

#endif
