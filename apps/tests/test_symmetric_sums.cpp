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
    /* density matrix of free atoms and any Hermitian matrix which is made symmetric */
    unsigned int seed{12345};
    auto rnd = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<double>(seed) / 4294967296.0 - 0.5;
    };
    density_matrix_t dmat(uc, ctx.num_mag_comp());
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        auto& dm = dmat[ia];
        copy(density.density_matrix(ia), dm);
        for (int j = 0; j < static_cast<int>(dm.size(2)); j++) {
            for (int i2 = 0; i2 < static_cast<int>(dm.size(1)); i2++) {
                for (int i1 = 0; i1 <= i2; i1++) {
                    std::complex<double> z(0.1 * rnd(), i1 == i2 ? 0 : 0.1 * rnd());
                    dm(i1, i2, j) += z;
                    if (i1 != i2) {
                        dm(i2, i1, j) += std::conj(z);
                    }
                }
            }
        }
    }
    symmetrize_density_matrix(uc, ctx.rotm_rlm(), dmat, ctx.num_mag_comp());
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        copy(dmat[ia], density.density_matrix(ia));
    }
    density.generate_paw_density();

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

    bool ok = diff_rho < 1e-10 * max_rho && diff_d < 1e-10 * max_d;

    /* the same density without any use of symmetry: XC potential, D-matrix with the PAW part and PAW energy;
     * equal only if the regular grid holds all symmetry operations (a translation by a/2 needs an even size) */
    if (ctx.num_mag_dims() < 3) {
        /* values of the initial density in real space are not exactly those of its plane-wave coefficients */
        for (int iv = 0; iv < ctx.num_mag_dims() + 1; iv++) {
            density.component(iv).rg().fft_transform(1);
        }
        potential.generate(density, true, true);

        dict["parameters"]["use_symmetry"] = false;
        Simulation_context ctx1(dict, mpi::Communicator::self());
        ctx1.initialize();
        if (ctx1.gvec().count() != ctx.gvec().count()) {
            std::printf("different sets of G-vectors\n");
            return 1;
        }
        Density density1(ctx1);
        Potential potential1(ctx1);
        density1.initial_density();
        for (int iv = 0; iv < ctx.num_mag_dims() + 1; iv++) {
            auto& f = density1.component(iv).rg();
            for (int ig = 0; ig < ctx.gvec().count(); ig++) {
                f.f_pw_local(ig) = density.component(iv).rg().f_pw_local(ig);
            }
            f.fft_transform(1);
        }
        for (int ia = 0; ia < uc.num_atoms(); ia++) {
            copy(dmat[ia], density1.density_matrix(ia));
        }
        density1.generate_paw_density();
        potential1.generate(density1, false, true);

        double diff_v{0};
        double max_v{0};
        for (int iv = 0; iv < ctx.num_mag_dims() + 1; iv++) {
            for (int ig = 0; ig < ctx.gvec().count(); ig++) {
                auto const v = potential1.component(iv).rg().f_pw_local(ig);
                max_v        = std::max(max_v, std::abs(v));
                diff_v       = std::max(diff_v, std::abs(v - potential.component(iv).rg().f_pw_local(ig)));
            }
        }
        diff_d = 0;
        max_d  = 0;
        for (int ia = 0; ia < uc.num_atoms(); ia++) {
            for (size_t i = 0; i < potential1.d_mtrx(ia).size(); i++) {
                max_d  = std::max(max_d, std::abs(potential1.d_mtrx(ia)[i]));
                diff_d = std::max(diff_d, std::abs(potential1.d_mtrx(ia)[i] - potential.d_mtrx(ia)[i]));
            }
        }
        double const e1     = potential1.PAW_total_energy(density1);
        double const diff_e = std::abs(potential.PAW_total_energy(density) - e1);
        std::printf("without symmetry: potential %.1e (largest %.1e), D-matrix %.1e (largest %.1e), PAW energy %.1e "
                    "(value %.3f)\n",
                    diff_v, max_v, diff_d, max_d, diff_e, e1);
        ok = ok && diff_v < 1e-10 * max_v && diff_d < 1e-10 * max_d && diff_e <= 1e-10 * std::abs(e1);
    }

    return !ok;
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
