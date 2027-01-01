/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file test_atom_grid_map.cpp
 *
 *  \brief Compare the list of grid points around each atom with a search over the whole FFT grid.
 *
 *  Simulation_context::init_atoms_to_grid_idx() only looks at a small box around the atom. The box has to contain the
 *  whole sphere for any shape of the unit cell, in particular if the lattice vectors are not orthogonal.
 */

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <sirius_init.hpp>
#include <testing_context.hpp>
#include "core/json.hpp"

using namespace sirius;

int
check_cell(std::string const& label__, r3::matrix<double> L__, std::vector<r3::vector<double>> positions__)
{
    nlohmann::json conf = {{"parameters",
                            {{"electronic_structure_method", "pseudopotential"},
                             {"num_mag_dims", 1},
                             {"pw_cutoff", 12.0},
                             {"gk_cutoff", 4.0},
                             {"use_symmetry", false}}},
                           {"control", {{"processing_unit", "cpu"}, {"verbosity", 0}}}};

    auto ctx = create_simulation_context(conf, L__, static_cast<int>(positions__.size()), positions__, false, false);

    auto const& uc    = ctx->unit_cell();
    auto const& spfft = ctx->spfft<double>();
    auto const Rmt    = ctx->unit_cell().find_mt_radii(1, true);
    int const z_off   = spfft.local_z_offset();

    int result{0};
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        double const R = Rmt[uc.atom(ia).type_id()];

        /* all points of the grid inside the sphere, including the spheres of the periodic images */
        std::vector<int> expected;
        for (int t0 = -2; t0 <= 2; t0++) {
            for (int t1 = -2; t1 <= 2; t1++) {
                for (int t2 = -2; t2 <= 2; t2++) {
                    auto pos = uc.atom(ia).position() + r3::vector<double>(t0, t1, t2);
                    for (int j2 = 0; j2 < spfft.local_z_length(); j2++) {
                        for (int j1 = 0; j1 < spfft.dim_y(); j1++) {
                            for (int j0 = 0; j0 < spfft.dim_x(); j0++) {
                                r3::vector<double> p(double(j0) / spfft.dim_x(), double(j1) / spfft.dim_y(),
                                                     double(j2 + z_off) / spfft.dim_z());
                                if (uc.get_cartesian_coordinates(pos - p).length() < R) {
                                    expected.push_back(ctx->fft_grid().index_by_coord(j0, j1, j2));
                                }
                            }
                        }
                    }
                }
            }
        }

        std::vector<int> found;
        for (auto const& e : ctx->atoms_to_grid_idx_map(ia)) {
            found.push_back(e.first);
        }

        std::sort(expected.begin(), expected.end());
        std::sort(found.begin(), found.end());
        /* a rank can have no points of this sphere, but not all of them */
        int num_points = static_cast<int>(expected.size());
        mpi::Communicator(spfft.communicator()).allreduce(&num_points, 1);
        if (num_points == 0 || found != expected) {
            std::cout << label__ << ", atom " << ia << ": " << found.size() << " grid points found, " << expected.size()
                      << " expected" << std::endl;
            result = 1;
        }
    }
    return result;
}

int
run_test(cmd_args const& args__)
{
    int result{0};
    /* orthogonal lattice vectors */
    result += check_cell("cubic", {{7, 0, 0}, {0, 7, 0}, {0, 0, 7}}, {{0, 0, 0}, {0.5, 0.5, 0.5}});
    /* primitive cells of bcc Fe and fcc Ni */
    result += check_cell("bcc", {{-2.7, 2.7, 2.7}, {2.7, -2.7, 2.7}, {2.7, 2.7, -2.7}}, {{0, 0, 0}});
    result += check_cell("fcc", {{0, 3.3, 3.3}, {3.3, 0, 3.3}, {3.3, 3.3, 0}}, {{0, 0, 0}});
    result += check_cell("hexagonal", {{4.7, 0, 0}, {-2.35, 4.07, 0}, {0, 0, 7.7}},
                         {{1.0 / 3, 2.0 / 3, 0.25}, {2.0 / 3, 1.0 / 3, 0.75}});
    /* no right angle and no symmetry */
    result += check_cell("triclinic", {{8, 0, 0}, {5, 7, 0}, {-4, -2, 6}}, {{0.1, 0.2, 0.3}, {0.6, 0.55, 0.9}});
    return result;
}

int
main(int argn, char** argv)
{
    cmd_args args(argn, argv, {});

    sirius::initialize(true);
    auto result = call_test(argv[0], run_test, args);
    sirius::finalize();
    return result;
}
