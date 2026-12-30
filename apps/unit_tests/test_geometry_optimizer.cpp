/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file test_geometry_optimizer.cpp
 *
 *  \brief Relax primitive cells with a pair potential and noise: symmetry must stay; check the meaning of variables.
 */

#include <cmath>
#include <iostream>
#include <random>
#include <sirius.hpp>
#include "symmetry/crystal_symmetry.hpp"
#include "stacked/geometry_optimizer.hpp"
#include "stacked/relax_hint.hpp"
#include "testing.hpp"

using namespace sirius;
using namespace sirius::stacked;
using json = nlohmann::json;

struct result_t
{
    double e{0};
    std::vector<r3::vector<double>> forces;
    r3::matrix<double> stress;
};

/// Morse potential with a smooth cutoff; atoms of one sort attract each other less.
static result_t
evaluate(Geometry const& g__, std::vector<int> const& type__)
{
    double const rc = 13;
    int const na    = static_cast<int>(type__.size());
    result_t res;
    res.forces.resize(na);
    for (int ia = 0; ia < na; ia++) {
        for (int ja = 0; ja < na; ja++) {
            bool same       = type__[ia] == type__[ja];
            double const r0 = same ? 6.5 : 4.8;
            double const d0 = same ? 0.01 : 0.03;
            auto p          = g__.positions[ja] - g__.positions[ia];
            for (int i = -5; i <= 5; i++) {
                for (int j = -5; j <= 5; j++) {
                    for (int k = -5; k <= 5; k++) {
                        auto d         = dot(g__.lattice, p + r3::vector<double>(i, j, k));
                        double const r = d.length();
                        if (r < 1e-8 || r > rc) {
                            continue;
                        }
                        double const x  = std::exp(-0.6 * (r - r0));
                        double const v  = d0 * (x * x - 2 * x);
                        double const dv = -1.2 * d0 * (x * x - x);
                        double const c  = std::pow(std::cos(0.5 * pi * r / rc), 2);
                        double const dc = -0.5 * pi / rc * std::sin(pi * r / rc);
                        double const de = dv * c + v * dc;
                        res.e += 0.5 * v * c;
                        for (int a : {0, 1, 2}) {
                            res.forces[ia][a] += de * d[a] / r;
                            for (int b : {0, 1, 2}) {
                                res.stress(a, b) += 0.5 * de / r * d[a] * d[b];
                            }
                        }
                    }
                }
            }
        }
    }
    res.stress = res.stress * (1.0 / std::abs(g__.lattice.det()));
    return res;
}

struct cell_t
{
    std::string name;
    /* lattice vectors in rows */
    std::vector<std::vector<double>> a;
    std::vector<std::vector<double>> positions;
    std::vector<int> type;
    int num_sym;
};

static std::vector<cell_t>
cells()
{
    double const s = std::sqrt(3.0) / 2;
    std::vector<cell_t> r;
    double a = 5.3;
    r.push_back({"fcc", {{0, a, a}, {a, 0, a}, {a, a, 0}}, {{0, 0, 0}, {0.5, 0.5, 0.5}}, {0, 1}, 48});
    a = 3.9;
    r.push_back({"bcc", {{-a, a, a}, {a, -a, a}, {a, a, -a}}, {{0, 0, 0}}, {0}, 48});
    a = 6.1;
    /* wurtzite with a free parameter */
    r.push_back({"hexagonal",
                 {{a, 0, 0}, {-a / 2, a * s, 0}, {0, 0, 10.5}},
                 {{1. / 3, 2. / 3, 0}, {2. / 3, 1. / 3, 0.5}, {1. / 3, 2. / 3, 0.39}, {2. / 3, 1. / 3, 0.89}},
                 {0, 0, 1, 1},
                 12});
    /* rhombohedral cell with free parameter */
    a = 6.0;
    r.push_back({"rhombohedral",
                 {{a * s, a / 2, 9.0}, {-a * s, a / 2, 9.0}, {0, -a, 9.0}},
                 {{0, 0, 0}, {0.22, 0.22, 0.22}, {0.78, 0.78, 0.78}},
                 {0, 1, 1},
                 12});
    return r;
}

static Geometry
geometry(cell_t const& c__)
{
    Geometry g;
    for (int i : {0, 1, 2}) {
        for (int x : {0, 1, 2}) {
            g.lattice(x, i) = c__.a[i][x];
        }
    }
    for (auto& p : c__.positions) {
        g.positions.push_back(r3::vector<double>(p[0], p[1], p[2]));
    }
    return g;
}

static std::vector<Symmetry_operation>
symmetry(Geometry const& g__, std::vector<int> const& type__)
{
    int na = static_cast<int>(type__.size());
    mdarray<double, 2> pos({3, na}), spins({3, na});
    spins.zero();
    for (int ia = 0; ia < na; ia++) {
        for (int x : {0, 1, 2}) {
            pos(x, ia) = g__.positions[ia][x];
        }
    }
    int nt = 1 + *std::max_element(type__.begin(), type__.end());
    Crystal_symmetry sym(g__.lattice, na, nt, type__, pos, spins, false, 1e-6, true);
    std::vector<Symmetry_operation> r;
    for (int i = 0; i < sym.size(); i++) {
        r.push_back({sym[i].spg_op.Rc, sym[i].spg_op.sym_atom});
    }
    return r;
}

/// Relax a cell; forces and stress get noise without any symmetry.
static int
relax(cell_t const& c__, bool project__, int& num_sym__, double& e__, json const& hint__ = json())
{
    auto g = geometry(c__);
    std::vector<int> zn;
    for (auto t : c__.type) {
        zn.push_back(t ? 17 : 11);
    }
    Geometry_optimizer opt(g, zn, true);
    if (project__) {
        opt.set_symmetry(symmetry(g, c__.type));
    }
    if (!hint__.is_null()) {
        opt.set_hint(hint__);
    }
    std::mt19937 gen(1);
    std::uniform_real_distribution<double> noise(-1e-5, 1e-5);
    int it{0};
    for (; it < 60; it++) {
        auto r = evaluate(g, c__.type);
        double f{0}, s{0};
        for (auto& e : r.forces) {
            for (int x : {0, 1, 2}) {
                f += std::abs(e[x]);
                e[x] += noise(gen);
            }
        }
        for (int x : {0, 1, 2}) {
            for (int y : {0, 1, 2}) {
                s += std::abs(r.stress(x, y));
                r.stress(x, y) += 0.01 * noise(gen);
            }
        }
        e__ = r.e;
        if (f < 1e-4 && s < 1e-5) {
            break;
        }
        g = opt.step(r.e, r.forces, r.stress);
    }
    num_sym__ = static_cast<int>(symmetry(g, c__.type).size());
    return it;
}

/// Hint for a crystal without symmetry from numerical second derivatives with the formulas of apps/prerelax/README.md.
static json
exact_hint(Geometry const& g__, std::vector<int> const& type__)
{
    int const na = static_cast<int>(type__.size());
    int const n  = 3 * na + 6;
    std::vector<std::vector<double>> strain(n, std::vector<double>(6, 0));
    std::vector<std::vector<std::vector<double>>> atoms(
            n, std::vector<std::vector<double>>(na, std::vector<double>(3, 0)));
    for (int i = 0; i < 3 * na; i++) {
        atoms[i][i / 3][i % 3] = 1;
    }
    for (int i = 0; i < 6; i++) {
        strain[3 * na + i][i] = 0.1;
    }
    auto energy = [&](std::vector<double> const& q) {
        int const v[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
        r3::matrix<double> f;
        for (int x : {0, 1, 2}) {
            f(x, x) = 1;
        }
        for (int i = 0; i < 6; i++) {
            f(v[i][0], v[i][1]) += 0.1 * q[3 * na + i];
            if (i > 2) {
                f(v[i][1], v[i][0]) += 0.1 * q[3 * na + i];
            }
        }
        Geometry g = g__;
        g.lattice  = dot(f, g__.lattice);
        for (int ia = 0; ia < na; ia++) {
            auto u          = r3::vector<double>(q[3 * ia], q[3 * ia + 1], q[3 * ia + 2]);
            g.positions[ia] = g__.positions[ia] + dot(inverse(g__.lattice), u);
        }
        return evaluate(g, type__).e;
    };
    double const d = 1e-3;
    std::vector<std::vector<double>> h(n, std::vector<double>(n, 0));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s{0};
            for (int si : {-1, 1}) {
                for (int sj : {-1, 1}) {
                    std::vector<double> q(n, 0);
                    q[i] += si * d;
                    q[j] += sj * d;
                    s += si * sj * energy(q);
                }
            }
            h[i][j] = h[j][i] = s / 4 / d / d;
        }
    }
    /* shift of all atoms: make the matrix positive */
    for (int ia = 0; ia < na; ia++) {
        for (int ja = 0; ja < na; ja++) {
            for (int x : {0, 1, 2}) {
                h[3 * ia + x][3 * ja + x] += 0.02;
            }
        }
    }
    return {{"format", 1}, {"strain", strain}, {"atoms", atoms}, {"hessian", h}};
}

static int
test_symmetry(cmd_args const&)
{
    int err{0};
    for (auto& c : cells()) {
        int num_sym0 = static_cast<int>(symmetry(geometry(c), c.type).size());
        int num_sym1{0}, num_sym2{0};
        double e1{0}, e2{0};
        int n1 = relax(c, true, num_sym1, e1);
        int n2 = relax(c, false, num_sym2, e2);
        std::cout << c.name << ": operations at the start " << num_sym0 << ", projected steps: " << num_sym1
                  << " after " << n1 << " steps, not projected: " << num_sym2 << " after " << n2
                  << " steps, energies: " << e1 << " " << e2 << std::endl;
        if (num_sym0 != c.num_sym || num_sym1 != num_sym0 || n1 >= 60) {
            err++;
        }
    }
    return err;
}

/// With the exact Hessian in each point the steps are those of Newton: the error must go down quadratically.
/** A mistake in the order or in the scale of the variables would make it linear. */
static int
test_hint(cmd_args const&)
{
    auto c = cells()[2];
    /* find the minimum without symmetry */
    auto g = geometry(c);
    std::vector<int> zn{11, 11, 17, 17};
    {
        Geometry_optimizer opt(g, zn, true);
        for (int it = 0; it < 80; it++) {
            auto r = evaluate(g, c.type);
            g      = opt.step(r.e, r.forces, r.stress);
        }
    }
    auto norm = [](result_t const& r) {
        double f{0}, s{0};
        for (auto& e : r.forces) {
            f += e.length();
        }
        for (int x : {0, 1, 2}) {
            for (int y : {0, 1, 2}) {
                s += std::abs(r.stress(x, y));
            }
        }
        return std::make_pair(f, s);
    };
    /* distort all variables, off-diagonal strain as well */
    r3::matrix<double> f;
    double const e[3][3] = {{1.004, 0.002, -0.003}, {0.002, 0.997, 0.004}, {-0.003, 0.004, 1.002}};
    for (int x : {0, 1, 2}) {
        for (int y : {0, 1, 2}) {
            f(x, y) = e[x][y];
        }
    }
    g.lattice = dot(f, g.lattice);
    for (int ia = 0; ia < 4; ia++) {
        g.positions[ia] = g.positions[ia] + r3::vector<double>(0.002 * ia, -0.0015 * ia, 0.001 * ia * ia);
    }
    int err{0};
    auto g1 = g;
    std::pair<double, double> d;
    std::cout << "forces and stress with the exact Hessian:" << std::endl;
    for (int it = 0; it <= 6; it++) {
        auto r = evaluate(g1, c.type);
        d      = norm(r);
        std::cout << "  " << d.first << " " << d.second << std::endl;
        Geometry_optimizer opt(g1, zn, true);
        opt.set_hint(exact_hint(g1, c.type));
        g1 = opt.step(r.e, r.forces, r.stress);
    }
    if (d.first > 1e-9 || d.second > 1e-10) {
        err++;
    }
    Geometry_optimizer opt2(g, zn, true);

    /* a hint which doesn't fit must throw and leave the matrix as it was */
    auto h0 = opt2.hessian();
    for (auto const& bad : {json{{"format", 2}}, json("text"), exact_hint(geometry(cells()[0]), {0, 1})}) {
        bool thrown{false};
        try {
            opt2.set_hint(bad);
        } catch (std::exception const& ex) {
            thrown = true;
            std::cout << "expected: " << ex.what() << std::endl;
        }
        if (!thrown || h0 != opt2.hessian()) {
            err++;
        }
    }
    auto bad             = exact_hint(g, c.type);
    bad["hessian"][3][3] = -1.0;
    try {
        opt2.set_hint(bad);
        err++;
    } catch (std::exception const& ex) {
        std::cout << "expected: " << ex.what() << std::endl;
    }
    if (h0 != opt2.hessian()) {
        err++;
    }
    return err;
}

/* A cubic cell with one atom starts far from the minimum. Energies of different basis sets have different zeros, the
 * basis is renewed after each large strain. */
static int
test_large_strain(cmd_args const&)
{
    double const a0{3};
    int err{0};
    for (double a1 : {2.3 * a0, 0.6 * a0}) {
        Geometry g;
        double a{a1}, basis{a1}, offset{0}, da{0};
        for (int x : {0, 1, 2}) {
            for (int y : {0, 1, 2}) {
                g.lattice(x, y) = (x == y) ? a : 0;
            }
        }
        g.positions = {r3::vector<double>(0, 0, 0)};
        Geometry_optimizer opt(g, {1}, true);
        int n{0};
        while (n < 40) {
            double t = std::exp(-1.5 * (a / a0 - 1));
            double e = 0.1 * (1 - t) * (1 - t);
            da       = 0.1 * 2 * (1 - t) * t * 1.5 / a0;
            if (std::abs(da) < 1e-8) {
                break;
            }
            r3::matrix<double> stress;
            for (int x : {0, 1, 2}) {
                stress(x, x) = da / a / a / 3;
            }
            g        = opt.step(e + offset, {r3::vector<double>(0, 0, 0)}, stress);
            double b = g.lattice(0, 0);
            if (std::abs(b / a - 1) > 0.12) {
                err++;
            }
            a = b;
            n++;
            if (std::abs(a / basis - 1) > 0.1) {
                basis = a;
                offset += 0.05;
                opt.new_basis(true);
            }
        }
        std::cout << "start " << a1 << ", end " << a << ", number of steps " << n << std::endl;
        if (std::abs(a - a0) > 1e-5) {
            err++;
        }
    }
    return err;
}

int
main(int argn, char** argv)
{
    cmd_args args(argn, argv, {});
    sirius::initialize(true);
    int result = call_test("symmetry of primitive cells", test_symmetry, args);
    result += call_test("hint", test_hint, args);
    result += call_test("large strain", test_large_strain, args);
    sirius::finalize();
    return result;
}
