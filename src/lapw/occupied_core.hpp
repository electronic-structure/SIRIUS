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
    std::map<int, std::vector<double>> occupations;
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
                occupations[l].push_back(occupation);
                states[l].push_back(std::move(state));
            }
        }
        std::copy_n(extended_rho.begin(), rho.size(), rho.begin());
        leakage = fourpi * (Spline<double>(grid, extended_rho).integrate(2) -
                            Spline<double>(type.radial_grid(), rho).integrate(2));
    }

    /// Directional derivatives in the same shell order and phase as the occupied orbitals.
    auto
    orbital_response(Atom_type const& type, std::vector<double> const& vs, std::array<std::vector<double>, 2> xc,
                     std::vector<double> dvs, std::array<std::vector<double>, 2> dxc) const
    {
        decltype(states) result;
        if (states.empty()) {
            return result;
        }
        if (dvs.size() != static_cast<size_t>(type.num_mt_points()) || vs.size() != dvs.size()) {
            RTE_THROW("invalid occupied-core potential direction");
        }
        auto [grid, v] = core_radial_problem(type, vs);
        // The free-atom tail follows the potential shift at the muffin-tin boundary.
        double boundary_shift = dvs.back();
        dvs.resize(grid.num_points(), boundary_shift);
        for (int i = 0; i < 2; ++i) {
            if (xc[i].size() != vs.size() || dxc[i].size() != vs.size()) {
                RTE_THROW("invalid occupied-core XC fields");
            }
            xc[i].resize(grid.num_points(), 0.0);
            dxc[i].resize(grid.num_points(), 0.0);
        }
        for (auto const& [l, occupied] : states) {
            Radial_core_solver solver(grid, l, type.zn(), v, 0, type.mt_radius(), {},
                                      type.parameters().core_relativity());
            auto response = solver.solve_response(static_cast<int>(occupied.size()), xc[0], xc[1], dvs, dxc[0], dxc[1],
                                                  &occupied);
            for (auto& shell : response) {
                result[l].push_back(std::move(shell.derivative));
            }
        }
        return result;
    }

    /// Remove occupied core components without changing the boundary matching of the AW/LO functions.
    void
    project(int l, Radial_grid<double> const& grid, radial_solver_result_t& f) const
    {
        project_impl(l, grid, f, nullptr, nullptr);
    }

    /// Project the valence function and differentiate its orthogonality to the moving core subspace.
    void
    project_response(int l, Radial_grid<double> const& grid, radial_solver_result_t& f, radial_solver_result_t& df,
                     decltype(states) const& dcore) const
    {
        project_impl(l, grid, f, &df, &dcore);
    }

  private:
    void
    project_impl(int l, Radial_grid<double> const& grid, radial_solver_result_t& f, radial_solver_result_t* df,
                 decltype(states) const* dcore) const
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
        auto* matrix = overlap.at(memory_t::host);
        std::vector<double> metric;
        if (df) {
            metric.assign(matrix, matrix + n * n);
        }
        if (la::wrap(la::lib_t::lapack).gesv(n, 1, matrix, n, alpha.data(), n)) {
            RTE_THROW("singular occupied core projection");
        }
        auto subtract = [&](radial_solver_result_t& dst, auto const& orbitals, std::vector<double> const& coeff) {
            for (int j = 0; j < n; ++j) {
                for (int k = 0; k < nr; ++k) {
                    dst.p[k] -= coeff[j] * grid[k] * w[k] * orbitals[j].value[k];
                    dst.rdudr[k] -=
                            coeff[j] * grid[k] * (dw[k] * orbitals[j].value[k] + w[k] * orbitals[j].derivative[k]);
                }
            }
        };
        subtract(f, c, alpha);
        if (!df) {
            return;
        }
        auto const& dc = dcore->at(l);
        if (dc.size() != c.size()) {
            RTE_THROW("incompatible occupied-core response");
        }
        subtract(*df, dc, alpha);
        // Differentiate <core | projected valence> = 0 to obtain the change of coefficients.
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < nr; ++k) {
                p(k) = dc[i].value[k] * f.p[k] + c[i].value[k] * df->p[k];
            }
            alpha[i] = p.interpolate().integrate(1);
        }
        if (la::wrap(la::lib_t::lapack).gesv(n, 1, metric.data(), n, alpha.data(), n)) {
            RTE_THROW("singular occupied core projection");
        }
        subtract(*df, c, alpha);
    }
};

} // namespace sirius

#endif
