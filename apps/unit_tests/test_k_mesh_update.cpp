/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* A k-mesh that was reduced by symmetry has to follow the crystal when the symmetry gets lower. */

#include <sirius_init.hpp>
#include "core/json.hpp"
#include "testing_context.hpp"
#include "dft/dft_ground_state.hpp"
#include "k_point/k_point_set.hpp"

using namespace sirius;

int
test_k_mesh_update(cmd_args const& args__)
{
    auto conf = R"({
      "control" : {"processing_unit" : "cpu", "verbosity" : 0},
      "parameters" : {
        "electronic_structure_method" : "pseudopotential",
        "xc_functionals" : ["XC_LDA_X", "XC_LDA_C_PZ"],
        "gk_cutoff" : 2.5, "pw_cutoff" : 6.0, "smearing_width" : 0.02, "use_symmetry" : true
      },
      "iterative_solver" : {"min_tolerance" : 1e-13}
    })"_json;

    double const a{5};
    r3::matrix<double> const fcc({{0, a, a}, {a, 0, a}, {a, a, 0}});
    /* the lattice vectors get longer or shorter in one direction; the crystal becomes rhombohedral */
    double const b{0.3};
    r3::matrix<double> const rhombohedral({{b, a, a}, {a, b, a}, {a, a, b}});
    r3::vector<int> const grid(3, 3, 3);
    r3::vector<int> const shift(0, 0, 0);

    auto create = [&](r3::matrix<double> const& L) {
        return create_simulation_context(conf, L, 1, {{0, 0, 0}}, true, false);
    };
    auto energy = [](DFT_ground_state& dft) {
        auto r = dft.find(1e-9, 1e-10, 1e-2, 100, false);
        return r["converged"].get<bool>() ? r["energy"]["total"].get<double>() : 1e10;
    };

    /* the reference: everything is created for the rhombohedral cell */
    auto ctx_ref = create(rhombohedral);
    K_point_set kset_ref(*ctx_ref, grid, shift, true);
    DFT_ground_state dft_ref(kset_ref);
    dft_ref.initial_state();
    double const e_ref = energy(dft_ref);

    auto ctx = create(fcc);
    K_point_set kset(*ctx, grid, shift, true);
    int const nk_fcc = kset.num_kpoints();
    DFT_ground_state dft(kset);
    dft.initial_state();
    energy(dft);

    /* the same symmetry: points are kept */
    ctx->unit_cell().set_lattice_vectors(fcc * 1.01);
    dft.update();
    if (kset.num_kpoints() != nk_fcc) {
        std::cout << "k-points were changed without a reason" << std::endl;
        return 1;
    }

    ctx->unit_cell().set_lattice_vectors(rhombohedral);
    dft.update();
    std::cout << "number of k-points, fcc: " << nk_fcc << ", updated: " << kset.num_kpoints()
              << ", reference: " << kset_ref.num_kpoints() << std::endl;
    if (kset_ref.num_kpoints() <= nk_fcc || kset.num_kpoints() != kset_ref.num_kpoints()) {
        return 2;
    }
    double const e = energy(dft);
    std::cout << "energy, updated: " << e << ", reference: " << e_ref << ", difference: " << e - e_ref << std::endl;
    if (std::abs(e - e_ref) > 1e-7) {
        return 3;
    }
    return 0;
}

int
main(int argn, char** argv)
{
    cmd_args args(argn, argv, {});
    sirius::initialize(true);
    int result = call_test(argv[0], test_k_mesh_update, args);
    sirius::finalize();
    return result;
}
