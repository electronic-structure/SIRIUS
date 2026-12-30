/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file test_relax_hint.cpp
 *
 *  \brief Relax a small crystal with a pair potential, with and without a Hessian from relax_hint.
 */

#include <iostream>
#include <sirius.hpp>
#include "stacked/relax_hint.hpp"
#include "testing.hpp"

using namespace sirius;
using json = nlohmann::json;

struct geometry_t
{
    Eigen::MatrixXd r;
    Eigen::Matrix3d lat;
};

struct result_t
{
    double e{0};
    Eigen::MatrixXd f;
    Eigen::Matrix3d stress; // dE/d(strain) / V, positive when the crystal wants to shrink
};

/// Morse potential with a smooth cutoff.
result_t
evaluate(geometry_t const& g__)
{
    double const rc = 13;
    int const na    = static_cast<int>(g__.r.cols());
    result_t res;
    res.f = Eigen::MatrixXd::Zero(3, na);
    res.stress.setZero();
    for (int ia = 0; ia < na; ia++) {
        for (int ja = 0; ja < na; ja++) {
            double const r0 = (ia % 2 == ja % 2) ? 7 : 5;
            double const d0 = (ia % 2 == ja % 2) ? 0.005 : 0.03;
            for (int i = -4; i <= 4; i++) {
                for (int j = -4; j <= 4; j++) {
                    for (int k = -4; k <= 4; k++) {
                        Eigen::Vector3d d = g__.r.col(ja) - g__.r.col(ia) + g__.lat * Eigen::Vector3d(i, j, k);
                        double const r    = d.norm();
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
                        res.f.col(ia) += de * d / r;
                        res.stress += 0.5 * de / r * d * d.transpose();
                    }
                }
            }
        }
    }
    res.stress /= std::abs(g__.lat.determinant());
    return res;
}

geometry_t
start()
{
    geometry_t g;
    g.r.resize(3, 4);
    g.lat << 7.4, 0.1, 0.0, 0.0, 7.1, 0.3, 0.2, 0.0, 9.9;
    Eigen::MatrixXd frac(3, 4);
    frac << 0, 0.52, 0.02, 0.5, 0, 0.5, 0.49, 0.03, 0, 0.01, 0.48, 0.5;
    g.r = g.lat * frac;
    return g;
}

/// Number of steps until forces and stress vanish, or -1.
int
relax(geometry_t& g__, bool relax_cell__, json const& hint__, int max_steps__ = 200)
{
    Eigen::Vector3d a = g__.lat.col(0), b = g__.lat.col(1), c = g__.lat.col(2);
    stacked::Hinted_optimizer opt(g__.r, a, b, c, relax_cell__, hint__);
    for (int i = 0; i < max_steps__; i++) {
        auto r = evaluate(g__);
        if (r.f.cwiseAbs().sum() < 1e-7 && (!relax_cell__ || r.stress.cwiseAbs().sum() < 1e-9)) {
            return i;
        }
        if (relax_cell__) {
            opt.step(g__.r, r.e, r.f, a, b, c, -r.stress);
        } else {
            opt.step(g__.r, r.e, r.f);
        }
        g__.lat << a, b, c;
    }
    return -1;
}

/// Hessian of the pair potential at a geometry in the format of the stream; all modes, no symmetry.
json
make_hint(geometry_t const& g__)
{
    int const na = static_cast<int>(g__.r.cols());
    int const n  = 6 + 3 * na;
    std::vector<std::vector<double>> strain(n, std::vector<double>(6, 0));
    std::vector<std::vector<std::vector<double>>> atoms(
            n, std::vector<std::vector<double>>(na, std::vector<double>(3, 0)));
    int const ix[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
    auto gradient      = [&](int k__, double d__) {
        Eigen::Matrix3d t = Eigen::Matrix3d::Identity();
        geometry_t g      = g__;
        if (k__ < 6) {
            t(ix[k__][0], ix[k__][1]) += 0.05 * d__;
            t(ix[k__][1], ix[k__][0]) = t(ix[k__][0], ix[k__][1]);
        } else {
            g.r.col((k__ - 6) / 3)[(k__ - 6) % 3] += d__;
        }
        g.r    = t * g.r;
        g.lat  = t * g.lat;
        auto r = evaluate(g);
        Eigen::VectorXd dq(n);
        Eigen::Matrix3d de = r.stress * t.inverse() * std::abs(g.lat.determinant());
        Eigen::MatrixXd f  = -t * r.f;
        for (int i = 0; i < 6; i++) {
            dq[i] = 0.05 * (i < 3 ? de(i, i) : de(ix[i][0], ix[i][1]) + de(ix[i][1], ix[i][0]));
        }
        dq.tail(3 * na) = Eigen::Map<Eigen::VectorXd>(f.data(), 3 * na);
        return dq;
    };
    Eigen::MatrixXd h(n, n);
    for (int k = 0; k < n; k++) {
        if (k < 6) {
            strain[k][k] = 0.05;
        } else {
            atoms[k][(k - 6) / 3][(k - 6) % 3] = 1;
        }
        double const d = 1e-4;
        h.col(k)       = (gradient(k, d) - gradient(k, -d)) / (2 * d);
    }
    std::vector<std::vector<double>> hv(n, std::vector<double>(n));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            hv[i][j] = 0.5 * (h(i, j) + h(j, i));
        }
    }
    return json{{"format", 1}, {"strain", strain}, {"atoms", atoms}, {"hessian", hv}};
}

int
test_relax_hint()
{
    for (bool cell : {true, false}) {
        /* the plain guess finds the minimum */
        auto g0 = start();
        int n0  = relax(g0, cell, json());
        auto e0 = evaluate(g0).e;
        /* start near it, with the Hessian of the minimum */
        auto hint  = make_hint(g0);
        auto shift = start();
        geometry_t g1;
        g1.lat  = cell ? Eigen::Matrix3d(0.9 * g0.lat + 0.1 * shift.lat) : g0.lat;
        g1.r    = g1.lat * (0.9 * g0.lat.inverse() * g0.r + 0.1 * shift.lat.inverse() * shift.r);
        auto g2 = g1;
        int n1  = relax(g1, cell, hint);
        int n2  = relax(g2, cell, json());
        auto e1 = evaluate(g1).e;
        std::cout << "cell: " << cell << ", steps from far: " << n0 << ", near with hint: " << n1
                  << ", near without: " << n2 << ", energies: " << e0 << " " << e1 << std::endl;
        if (n0 < 0 || n1 < 0 || n2 < 0 || std::abs(e0 - e1) > 1e-10 || n1 > 8 || 2 * n1 > n2) {
            return 1;
        }
        /* the result of the relaxation does not depend on the hint, even if it is nonsense */
        auto bad = hint;
        for (size_t i = 0; i < bad["hessian"].size(); i++) {
            for (size_t j = 0; j < bad["hessian"].size(); j++) {
                bad["hessian"][i][j] = (i == j) ? 0.01 * (1.0 + i) : 0.003;
            }
        }
        if (relax(g2 = start(), cell, bad) < 0 || std::abs(evaluate(g2).e - e0) > 1e-10) {
            return 2;
        }
        /* wrong number of atoms */
        bad["atoms"][0].erase(0);
        try {
            relax(g2, cell, bad);
            return 3;
        } catch (std::runtime_error const&) {
        }
    }
    return 0;
}

int
main(int argn, char** argv)
{
    sirius::initialize(true);
    int err = call_test(argv[0], test_relax_hint);
    sirius::finalize();
    return err;
}
