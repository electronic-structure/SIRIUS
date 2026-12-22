/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef __LAPW_OCCUPIED_CORE_HPP__
#define __LAPW_OCCUPIED_CORE_HPP__

#include "radial/radial_core_solver.hpp"
#include "unit_cell/atom_type.hpp"

namespace sirius {

/// Continue the spherical potential to the free-atom grid for bound core states.
inline auto
core_radial_problem(Atom_type const& type, std::vector<double> const& vs)
{
    auto r    = type.radial_grid().values();
    double dx = type.radial_grid().dx(type.num_mt_points() - 2);
    while (r.back() + dx < type.free_atom_radial_grid().last()) {
        r.push_back(r.back() + dx);
        dx *= 1.025;
    }
    Radial_grid_ext<double> grid(static_cast<int>(r.size()), r.data());
    auto v       = vs;
    double shift = vs.back() - type.free_atom_potential(type.mt_radius());
    for (int i = type.num_mt_points(); i < grid.num_points(); ++i) {
        v.push_back(type.free_atom_potential(grid[i]) + shift);
    }
    return std::pair{std::move(grid), std::move(v)};
}

struct lapw_point_core_t
{
    std::map<int, std::vector<radial_core_state_t>> states;
    std::vector<double> rho, tau, energies;
    double leakage{0}, eigenvalue_sum{0};

    lapw_point_core_t(Atom_type const& type, std::vector<double> const& vs, std::array<std::vector<double>, 2> xc)
        : rho(type.num_mt_points())
        , tau(type.num_mt_points())
        , energies(type.num_atomic_levels())
    {
        if (!type.num_core_electrons()) {
            return;
        }
        auto [grid, v] = core_radial_problem(type, vs);
        for (auto& f : xc) {
            f.resize(grid.num_points(), 0.0);
        }
        std::map<int, int> counts;
        for (int i = 0; i < type.num_atomic_levels(); ++i) {
            auto const& level = type.atomic_level(i);
            if (level.core && level.occupancy > 0) {
                counts[level.l] = std::max(counts[level.l], level.n - level.l);
            }
        }
        std::vector<double> extended_rho(grid.num_points());
        for (auto [l, count] : counts) {
            Radial_core_solver solver(grid, l, type.zn(), v, 0, type.mt_radius(), {},
                                      type.parameters().core_relativity());
            auto shells = solver.solve(count, xc[0], xc[1]);
            for (int n = 0; n < count; ++n) {
                auto& state = shells[n];
                double occupation{0};
                for (int i = 0; i < type.num_atomic_levels(); ++i) {
                    auto const& level = type.atomic_level(i);
                    if (level.core && level.l == l && level.n == n + l + 1) {
                        energies[i] = state.energy;
                        occupation += level.occupancy;
                    }
                }
                if (!occupation) {
                    continue;
                }
                if (!(state.energy < v.back())) {
                    RTE_THROW("unbound occupied LAPW core state");
                }
                eigenvalue_sum += occupation * state.energy;
                for (int ir = 0; ir < grid.num_points(); ++ir) {
                    extended_rho[ir] += occupation * state.rho[ir];
                }
                for (int ir = 0; ir < type.num_mt_points(); ++ir) {
                    tau[ir] += occupation * state.tau[ir];
                }
                states[l].push_back(std::move(state));
            }
        }
        std::copy_n(extended_rho.begin(), rho.size(), rho.begin());
        leakage = fourpi * (Spline<double>(grid, extended_rho).integrate(2) -
                            Spline<double>(type.radial_grid(), rho).integrate(2));
    }

    /// Remove occupied core components without changing the boundary matching of the AW/LO functions.
    void
    project(int l, Radial_grid<double> const& grid, radial_solver_result_t& f) const
    {
        auto it = states.find(l);
        if (it == states.end()) {
            return;
        }
        auto const& c = it->second;
        int n = static_cast<int>(c.size()), nr = grid.num_points();
        la::dmatrix<double> overlap(n, n);
        std::vector<double> alpha(n), w(nr), dw(nr);
        for (int ir = 0; ir < nr; ++ir) {
            double x = grid[ir] / grid.last(), y = 1 - x * x;
            w[ir]  = y * y * y;
            dw[ir] = -6 * x * y * y / grid.last();
        }
        Spline<double> p(grid);
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < nr; ++k) {
                p(k) = c[i].value[k] * f.p[k];
            }
            alpha[i] = p.interpolate().integrate(1);
            for (int j = 0; j <= i; ++j) {
                for (int k = 0; k < nr; ++k) {
                    p(k) = c[i].value[k] * c[j].value[k] * grid[k] * w[k];
                }
                overlap(i, j) = overlap(j, i) = p.interpolate().integrate(1);
            }
        }
        if (la::wrap(la::lib_t::lapack).gesv(n, 1, overlap.at(memory_t::host), n, alpha.data(), n)) {
            RTE_THROW("singular occupied core projection");
        }
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < nr; ++k) {
                f.p[k] -= alpha[j] * grid[k] * w[k] * c[j].value[k];
                f.rdudr[k] -= alpha[j] * grid[k] * (dw[k] * c[j].value[k] + w[k] * c[j].derivative[k]);
            }
        }
    }
};

} // namespace sirius

#endif
