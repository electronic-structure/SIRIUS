/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file test_symmetric_sums.cpp
 *
 *  \brief Augmentation charge and D-matrix: sums over all G-vectors and over one G-vector of each star.
 */

#include <sirius.hpp>
#include <testing.hpp>
#include "core/json.hpp"
#include "symmetry/symmetrize_density_matrix.hpp"

using namespace sirius;

static int
test_symmetric_sums(cmd_args const& args__)
{
    auto dict = read_json_from_file(args__.value<std::string>("input", "sirius.json"));

    dict["control"]["processing_unit"] = "cpu";
    Simulation_context ctx(dict, mpi::Communicator::self());
    ctx.initialize();

    auto& uc = ctx.unit_cell();
    std::printf("symmetry operations: %i\n", uc.symmetry().size());
    if (auto const* t = ctx.symmetry_rg_table()) {
        std::printf("points of the regular grid: %i, groups of equivalent points: %i\n", ctx.fft_grid().num_points(),
                    t->num_groups());
    } else {
        std::printf("equivalent points of the regular grid are not used\n");
    }
    auto const* stars = ctx.symmetry_stars();
    if (!stars || !uc.augment()) {
        std::printf("stars of G-vectors are not used\n");
        return 0;
    }
    std::printf("G-vectors: %i, stars: %i\n", ctx.gvec().count(), stars->num_stars());

    Density density(ctx);
    Potential potential(ctx);
    density.initial_density();
    /* any Hermitian matrix which is made symmetric */
    unsigned int seed{12345};
    auto rnd = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<double>(seed) / 4294967296.0 - 0.5;
    };
    density_matrix_t dmat(uc, ctx.num_mag_comp());
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        auto& dm = dmat[ia];
        dm.zero();
        for (int j = 0; j < static_cast<int>(dm.size(2)); j++) {
            for (int i2 = 0; i2 < static_cast<int>(dm.size(1)); i2++) {
                for (int i1 = 0; i1 <= i2; i1++) {
                    std::complex<double> z(rnd(), i1 == i2 ? 0 : rnd());
                    dm(i1, i2, j) = z;
                    dm(i2, i1, j) = std::conj(z);
                }
            }
        }
    }
    symmetrize_density_matrix(uc, ctx.rotm_rlm(), dmat, ctx.num_mag_comp());
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        copy(dmat[ia], density.density_matrix(ia));
    }

    double diff_rho{0};
    double max_rho{0};
    auto rho_all   = density.generate_rho_aug();
    auto rho_stars = density.generate_rho_aug(true);
    for (int iv = 0; iv < ctx.num_mag_dims() + 1; iv++) {
        std::vector<std::complex<double>> f(stars->num_stars());
        std::vector<std::complex<double>> g(ctx.gvec().count(), 1e10);
        for (int k = 0; k < stars->num_stars(); k++) {
            f[k] = rho_stars(stars->star_gvec()[k], iv);
        }
        stars->expand(iv, f.data(), g.data());
        for (int ig = 0; ig < ctx.gvec().count(); ig++) {
            diff_rho = std::max(diff_rho, std::abs(g[ig] - rho_all(ig, iv)));
            max_rho  = std::max(max_rho, std::abs(rho_all(ig, iv)));
        }
    }

    /* D-matrix of a symmetric potential */
    potential.generate(density, true, true);
    double diff_d{0};
    double max_d{0};
    std::vector<mdarray<double, 3>> d;
    potential.generate_d_mtrx(false);
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        auto const& a = potential.d_mtrx(ia);
        d.push_back(mdarray<double, 3>({a.size(0), a.size(1), a.size(2)}));
        for (size_t i = 0; i < a.size(); i++) {
            d[ia][i] = a[i];
            max_d    = std::max(max_d, std::abs(a[i]));
        }
    }
    potential.generate_d_mtrx(true);
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        for (size_t i = 0; i < d[ia].size(); i++) {
            diff_d = std::max(diff_d, std::abs(d[ia][i] - potential.d_mtrx(ia)[i]));
        }
    }
    std::printf("augmentation charge: difference %.1e, largest value %.1e\n", diff_rho, max_rho);
    std::printf("D-matrix           : difference %.1e, largest value %.1e\n", diff_d, max_d);

    return !(diff_rho < 1e-10 * max_rho && diff_d < 1e-10 * max_d);
}

int
main(int argn, char** argv)
{
    cmd_args args(argn, argv, {{"input=", "{string} name of the input file"}});
    sirius::initialize(true);
    int result = call_test("test_symmetric_sums", test_symmetric_sums, args);
    sirius::finalize();
    return result;
}
