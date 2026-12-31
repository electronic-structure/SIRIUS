/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file symmetry_rg_table.hpp
 *
 *  \brief Points of the regular grid that are equivalent by symmetry.
 */

#ifndef __SYMMETRY_RG_TABLE_HPP__
#define __SYMMETRY_RG_TABLE_HPP__

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "crystal_symmetry.hpp"

namespace sirius {

/// Groups of equivalent points of the regular grid.
/** Only the operations are used which map the grid to itself and do not change the direction of a collinear magnetic
 *  field. A symmetric function has the same value at all points of a group. */
class Symmetry_rg_table
{
  private:
    /// One point of each group.
    std::vector<int> points_;
    /// For each point of the grid: index of its group.
    std::vector<int> group_;

  public:
    Symmetry_rg_table(Crystal_symmetry const& sym__, std::array<int, 3> const& n__)
    {
        /* operations for integer coordinates */
        struct op_t
        {
            std::array<std::array<int, 3>, 3> r;
            std::array<int, 3> t;
        };
        std::vector<op_t> ops;
        for (int isym = 0; isym < sym__.size(); isym++) {
            if (sym__[isym].spin_rotation(2, 2) < 0.5) {
                continue;
            }
            auto const& R = sym__[isym].spg_op.R;
            auto const& t = sym__[isym].spg_op.t;
            op_t op;
            bool ok{true};
            bool identity{true};
            for (int x : {0, 1, 2}) {
                for (int y : {0, 1, 2}) {
                    ok         = ok && (n__[x] * R(x, y)) % n__[y] == 0;
                    op.r[x][y] = n__[x] * R(x, y) / n__[y];
                    identity   = identity && op.r[x][y] == (x == y);
                }
                double s = n__[x] * t[x];
                ok       = ok && std::abs(s - std::round(s)) < 1e-9;
                op.t[x]  = static_cast<int>(std::lround(s) % n__[x]);
                identity = identity && op.t[x] == 0;
            }
            if (ok && !identity) {
                ops.push_back(op);
            }
        }
        if (ops.empty()) {
            return;
        }

        group_    = std::vector<int>(static_cast<size_t>(n__[0]) * n__[1] * n__[2], -1);
        auto wrap = [](int i, int n) {
            i %= n;
            return i < 0 ? i + n : i;
        };
        for (int i2 = 0, i = 0; i2 < n__[2]; i2++) {
            for (int i1 = 0; i1 < n__[1]; i1++) {
                for (int i0 = 0; i0 < n__[0]; i0++, i++) {
                    if (group_[i] >= 0) {
                        continue;
                    }
                    int const k = static_cast<int>(points_.size());
                    points_.push_back(i);
                    group_[i] = k;
                    for (auto const& op : ops) {
                        std::array<int, 3> j;
                        for (int x : {0, 1, 2}) {
                            j[x] = wrap(op.r[x][0] * i0 + op.r[x][1] * i1 + op.r[x][2] * i2 + op.t[x], n__[x]);
                        }
                        int const i3 = j[0] + n__[0] * (j[1] + n__[1] * j[2]);
                        if (group_[i3] < 0) {
                            group_[i3] = k;
                        }
                    }
                }
            }
        }
    }

    /// Number of groups or 0 if there are no equivalent points.
    int
    num_groups() const
    {
        return static_cast<int>(points_.size());
    }

    auto const&
    points() const
    {
        return points_;
    }

    auto const&
    group() const
    {
        return group_;
    }

    /// True if values of the function are equal at equivalent points; f_group__ has the values at points().
    bool
    is_symmetric(double const* f__, double const* f_group__, double tol__) const
    {
        /* blocks: stop early if the function is not symmetric */
        int const nb = 4096;
        int const n  = static_cast<int>(group_.size());
        int num_bad{0};
        #pragma omp parallel for schedule(static) reduction(+ : num_bad)
        for (int i0 = 0; i0 < n; i0 += nb) {
            if (num_bad) {
                continue;
            }
            double d{0};
            int const i1 = std::min(n, i0 + nb);
            #pragma omp simd reduction(max : d)
            for (int i = i0; i < i1; i++) {
                d = std::max(d, std::abs(f__[i] - f_group__[group_[i]]));
            }
            /* not a number is not symmetric */
            num_bad += !(d < tol__);
        }
        return num_bad == 0;
    }
};

} // namespace sirius

#endif
