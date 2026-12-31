/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file test_compact_mixer.cpp
 *
 *  \brief Mixer with a compact history against the ordinary mixer of the density.
 */

#include <sirius.hpp>
#include <testing.hpp>
#include "core/json.hpp"
#include "symmetry/symmetrize_density_matrix.hpp"

using namespace sirius;

static int
test_compact_mixer(cmd_args const& args__)
{
    auto dict = read_json_from_file(args__.value<std::string>("input", "sirius.json"));

    dict["control"]["processing_unit"] = "cpu";
    dict["mixer"] = {{"type", "anderson"}, {"beta", 0.4}, {"max_history", 8}, {"use_hartree", true}};
    Simulation_context ctx(dict, mpi::Communicator::self());
    ctx.initialize();
    auto& uc = ctx.unit_cell();
    std::printf("atoms: %i, with PAW: %i\n", uc.num_atoms(), uc.num_paw_atoms());

    Density density0(ctx);
    Density density1(ctx);
    for (auto d : {&density0, &density1}) {
        d->initial_density();
        d->generate_paw_density();
    }
    density0.mixer_init(ctx.cfg().mixer());
    if (!density1.mixer_init(ctx.cfg().mixer(), true)) {
        std::printf("the compact mixer can't be used\n");
        return 1;
    }

    unsigned int seed{12345};
    auto rnd = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<double>(seed) / 4294967296.0 - 0.5;
    };

    bool ok{true};
    for (int iter = 0; iter < 5; iter++) {
        /* New density: a function of the mixed one with some noise, the same for both mixers. The noise is different for
         * each shell of G-vectors: steps which depend on each other linearly make the matrix of the mixer singular. */
        std::vector<double> scale((ctx.num_mag_dims() + 1) * ctx.gvec().num_shells());
        for (auto& e : scale) {
            e = 0.8 + 0.4 * rnd();
        }
        density_matrix_t dmat(uc, ctx.num_mag_comp());
        for (int ia = 0; ia < uc.num_atoms(); ia++) {
            auto& dm = dmat[ia];
            dm.zero();
            for (int j = 0; j < std::min(2, static_cast<int>(dm.size(2))); j++) {
                for (int i2 = 0; i2 < static_cast<int>(dm.size(1)); i2++) {
                    for (int i1 = 0; i1 <= i2; i1++) {
                        std::complex<double> z(0.1 * rnd(), i1 == i2 ? 0 : 0.1 * rnd());
                        dm(i1, i2, j) = z;
                        dm(i2, i1, j) = std::conj(z);
                    }
                }
            }
        }
        symmetrize_density_matrix(uc, ctx.rotm_rlm(), dmat, ctx.num_mag_comp());
        double rms[2];
        int i{0};
        for (auto d : {&density0, &density1}) {
            for (int iv = 0; iv < ctx.num_mag_dims() + 1; iv++) {
                auto& f = d->component(iv).rg();
                for (int ig = ctx.gvec().skip_g0(); ig < ctx.gvec().count(); ig++) {
                    f.f_pw_local(ig) *= scale[ctx.gvec().num_shells() * iv + ctx.gvec().shell(ig)];
                }
                f.fft_transform(1);
            }
            for (int ia = 0; ia < uc.num_atoms(); ia++) {
                auto& dm = d->density_matrix(ia);
                for (size_t k = 0; k < dm.size(); k++) {
                    dm[k] = 0.8 * dm[k] + dmat[ia][k];
                }
            }
            d->generate_paw_density();
            rms[i++] = d->mix();
        }

        double diff_rho{0};
        double max_rho{0};
        for (int iv = 0; iv < ctx.num_mag_dims() + 1; iv++) {
            for (int ig = 0; ig < ctx.gvec().count(); ig++) {
                auto const z = density0.component(iv).rg().f_pw_local(ig);
                max_rho      = std::max(max_rho, std::abs(z));
                diff_rho     = std::max(diff_rho, std::abs(z - density1.component(iv).rg().f_pw_local(ig)));
            }
        }
        double diff_dm{0};
        double max_dm{0};
        for (int ia = 0; ia < uc.num_atoms(); ia++) {
            auto& dm = density0.density_matrix(ia);
            for (size_t k = 0; k < dm.size(); k++) {
                max_dm  = std::max(max_dm, std::abs(dm[k]));
                diff_dm = std::max(diff_dm, std::abs(dm[k] - density1.density_matrix(ia)[k]));
            }
        }
        double const diff_rms = std::abs(rms[1] - rms[0]) / rms[0];
        std::printf("step %i, rms: %.12e, relative difference %.1e; density: difference %.1e, largest value %.1e; "
                    "density matrix: difference %.1e, largest value %.1e\n",
                    iter, rms[0], diff_rms, diff_rho, max_rho, diff_dm, max_dm);
        /* both mixers must use the same quadrature: a small difference in the products can grow in an SCF cycle */
        ok = ok && diff_rms <= 1e-12 && diff_rho <= 1e-12 * max_rho && diff_dm <= 1e-12 * max_dm;
    }

    return !ok;
}

int
main(int argn, char** argv)
{
    cmd_args args(argn, argv, {{"input=", "{string} name of the input file"}});
    sirius::initialize(true);
    int result = call_test("test_compact_mixer", test_compact_mixer, args);
    sirius::finalize();
    return result;
}
