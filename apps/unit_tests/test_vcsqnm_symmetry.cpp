/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Variable-cell relaxation has to keep the symmetry of the crystal, also if the lattice vectors are not orthogonal.
 * The crystals are held together by a pair potential, so energy, forces and stress are cheap and exact. */

#include <cmath>
#include <iostream>
#include <sirius_init.hpp>
#include "testing.hpp"
#include "symmetry/crystal_symmetry.hpp"
#include "vcsqnm/periodic_optimizer.hpp"

using namespace sirius;

struct result_t
{
    double energy{0};
    Eigen::MatrixXd forces;
    /* 1/V dE/d(strain) */
    Eigen::Matrix3d stress;
};

/* Morse potential with the minimum at d; it is negligible at the cutoff. */
result_t
pair_potential(Eigen::Matrix3d const& lattice, Eigen::MatrixXd const& r, std::vector<int> const& types, double d)
{
    int const nat = static_cast<int>(types.size());
    double const alpha{1.2}, rcut{24};
    result_t res;
    res.forces = Eigen::MatrixXd::Zero(3, nat);
    res.stress.setZero();
    Eigen::Matrix3d inv = lattice.inverse();
    int n[3];
    for (int x = 0; x < 3; x++) {
        n[x] = static_cast<int>(rcut * inv.row(x).norm()) + 2;
    }
    for (int ia = 0; ia < nat; ia++) {
        for (int ja = 0; ja < nat; ja++) {
            double const depth = (types[ia] == types[ja]) ? 0.002 : 0.01;
            for (int i = -n[0]; i <= n[0]; i++) {
                for (int j = -n[1]; j <= n[1]; j++) {
                    for (int k = -n[2]; k <= n[2]; k++) {
                        Eigen::Vector3d v = r.col(ja) - r.col(ia) + lattice * Eigen::Vector3d(i, j, k);
                        double const s    = v.norm();
                        if (s < 1e-8 || s > rcut) {
                            continue;
                        }
                        double const e = std::exp(-alpha * (s - d));
                        res.energy += 0.5 * depth * (e * e - 2 * e);
                        double const de = depth * 2 * alpha * (e - e * e);
                        res.forces.col(ia) += de * v / s;
                        res.stress += 0.5 * de * v * v.transpose() / s;
                    }
                }
            }
        }
    }
    res.stress /= std::abs(lattice.determinant());
    return res;
}

int
relax(std::string name, r3::matrix<double> L, std::vector<r3::vector<double>> pos, std::vector<int> types, double d)
{
    int nat = static_cast<int>(types.size());
    mdarray<double, 2> positions({3, nat});
    mdarray<double, 2> spins({3, nat});
    spins.zero();
    Eigen::Matrix3d lattice;
    Eigen::MatrixXd frac(3, nat);
    for (int x : {0, 1, 2}) {
        for (int y : {0, 1, 2}) {
            lattice(x, y) = L(x, y);
        }
        for (int ia = 0; ia < nat; ia++) {
            positions(x, ia) = pos[ia][x];
            frac(x, ia)      = pos[ia][x];
        }
    }
    int const num_types = *std::max_element(types.begin(), types.end()) + 1;
    Crystal_symmetry sym(L, nat, num_types, types, positions, spins, false, 1e-6, true);

    Eigen::MatrixXd r = lattice * frac;
    Eigen::Vector3d a = lattice.col(0), b = lattice.col(1), c = lattice.col(2);
    vcsqnm::PES_optimizer::periodic_optimizer opt(nat, a, b, c, 1.0, 10, 2.0, 1e-2, 1e-4);

    double sym_error{0};
    bool converged{false};
    int step{0};
    for (; step < 200; step++) {
        auto res = pair_potential(lattice, r, types, d);
        if (res.stress.cwiseAbs().sum() < 1e-8 && res.forces.cwiseAbs().sum() < 1e-7) {
            converged = true;
            break;
        }
        Eigen::Matrix3d stress = -res.stress;
        opt.step(r, res.energy, res.forces, a, b, c, stress);
        lattice.col(0) = a;
        lattice.col(1) = b;
        lattice.col(2) = c;
        /* metric tensor must be invariant under all operations of the initial crystal */
        Eigen::Matrix3d g = lattice.transpose() * lattice;
        for (int i = 0; i < sym.size(); i++) {
            Eigen::Matrix3d R;
            for (int x : {0, 1, 2}) {
                for (int y : {0, 1, 2}) {
                    R(x, y) = sym[i].spg_op.R(x, y);
                }
            }
            sym_error = std::max(sym_error, (R.transpose() * g * R - g).cwiseAbs().maxCoeff());
        }
    }
    std::cout << name << ", number of symmetries: " << sym.size() << ", steps: " << step << ", converged: " << converged
              << ", error of the metric tensor: " << sym_error << std::endl;
    return (converged && sym_error < 1e-8) ? 0 : 1;
}

int
test_vcsqnm_symmetry(cmd_args const& args__)
{
    int err{0};
    double const s3 = std::sqrt(3.0);
    double const d{5};
    for (double f : {0.95, 1.04}) {
        double a = d * f;
        std::cout << "initial size: " << f << std::endl;
        err += relax("rocksalt, primitive", {{0, a, a}, {a, 0, a}, {a, a, 0}}, {{0, 0, 0}, {0.5, 0.5, 0.5}}, {0, 1}, d);
        err += relax("fcc, primitive",
                     {{0, a / std::sqrt(2), a / std::sqrt(2)},
                      {a / std::sqrt(2), 0, a / std::sqrt(2)},
                      {a / std::sqrt(2), a / std::sqrt(2), 0}},
                     {{0, 0, 0}}, {0}, d);
        double h = a / s3;
        err += relax("bcc, primitive", {{-h, h, h}, {h, -h, h}, {h, h, -h}}, {{0, 0, 0}}, {0}, d);
        err += relax("hcp", {{a, -a / 2, 0}, {0, a * s3 / 2, 0}, {0, 0, 1.55 * a}},
                     {{1.0 / 3, 2.0 / 3, 0.25}, {2.0 / 3, 1.0 / 3, 0.75}}, {0, 0}, d);
        err += relax("rocksalt, conventional", {{2 * a, 0, 0}, {0, 2 * a, 0}, {0, 0, 2 * a}},
                     {{0, 0, 0},
                      {0, 0.5, 0.5},
                      {0.5, 0, 0.5},
                      {0.5, 0.5, 0},
                      {0.5, 0.5, 0.5},
                      {0.5, 0, 0},
                      {0, 0.5, 0},
                      {0, 0, 0.5}},
                     {0, 0, 0, 0, 1, 1, 1, 1}, d);
    }
    return err;
}

int
main(int argn, char** argv)
{
    cmd_args args(argn, argv, {});
    sirius::initialize(true);
    int result = call_test(argv[0], test_vcsqnm_symmetry, args);
    sirius::finalize();
    return result;
}
