/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <testing.hpp>
#include "context/simulation_context.hpp"
#include "density/density.hpp"
#include "mixer/mixer_functions.hpp"
#include "sirius_init.hpp"
#include "core/json.hpp"

using namespace sirius;

/* context with two atoms of a minimal PAW species */
static auto
create_paw_context(int num_mag_dims__)
{
    auto conf = R"({"parameters":{"electronic_structure_method":"pseudopotential","use_symmetry":false,
        "pw_cutoff":6.0,"gk_cutoff":2.0,"num_bands":4,"xc_functionals":[]},
        "control":{"processing_unit":"CPU","verbosity":0}})"_json;
    conf["parameters"]["num_mag_dims"] = num_mag_dims__;

    auto ctx = std::make_unique<Simulation_context>(conf);
    ctx->unit_cell().set_lattice_vectors({{8, 0, 0}, {0, 8, 0}, {0, 0, 8}});
    auto& type = ctx->unit_cell().add_atom_type("He");
    type.zn(2);
    type.is_paw(true);
    int const nr{200};
    type.set_radial_grid(radial_grid_t::lin_exp, nr, 0.001, 3, 6);
    std::vector<double> vloc(nr), rho(nr), wf(nr), core(nr);
    for (int ir = 0; ir < nr; ir++) {
        double r = type.radial_grid(ir);
        vloc[ir] = -2 / std::sqrt(1 + r * r);
        rho[ir]  = 4 * std::exp(-r * r) * r;
        wf[ir]   = r * std::exp(-r * r);
        core[ir] = 0.02 * std::exp(-3 * r * r);
    }
    type.local_potential(vloc);
    type.ps_total_charge_density(rho);
    type.add_ps_atomic_wf(1, angular_momentum(0), wf);
    /* s and p projectors: the PAW density has more than one lm component */
    for (int l = 0; l <= 1; l++) {
        type.add_beta_radial_function(angular_momentum(l), wf);
        type.add_ae_paw_wf(wf);
        type.add_ps_paw_wf(wf);
    }
    matrix<double> dion({2, 2});
    dion.zero();
    type.d_mtrx_ion(dion);
    type.ps_core_charge_density(core);
    type.paw_ae_core_charge_density(core);
    type.paw_wf_occ({2.0, 0.0});
    ctx->unit_cell().add_atom("He", {0, 0, 0});
    ctx->unit_cell().add_atom("He", {0.5, 0.5, 0.5});
    ctx->initialize();
    return ctx;
}

/* rotate() of the mixer must give x' = c x + s y and y' = c y - s x, with the old x in both */
static int
test_paw_density_rotate(int num_mag_dims__)
{
    auto ctx = create_paw_context(num_mag_dims__);
    auto& uc = ctx->unit_cell();

    PAW_density<double> x(uc);
    PAW_density<double> y(uc);

    /* distinct values for every part, component, atom and coefficient */
    auto value = [](int f, int part, int j, int ia, size_t i) {
        return std::sin(1.0 + 2 * f + 0.3 * part + 0.7 * j + 1.1 * ia + 0.01 * i);
    };

    for (auto it : uc.spl_num_paw_atoms()) {
        int ia = uc.paw_atom_index(it.i);
        for (int j = 0; j < num_mag_dims__ + 1; j++) {
            for (size_t i = 0; i < x.ae_density(j, ia).size(); i++) {
                x.ae_density(j, ia)[i] = value(0, 0, j, ia, i);
                y.ae_density(j, ia)[i] = value(1, 0, j, ia, i);
            }
            for (size_t i = 0; i < x.ps_density(j, ia).size(); i++) {
                x.ps_density(j, ia)[i] = value(0, 1, j, ia, i);
                y.ps_density(j, ia)[i] = value(1, 1, j, ia, i);
            }
        }
    }

    double const c{0.6};
    double const s{0.8};
    mixer::paw_density_function_property().rotate(c, s, x, y);

    /* maximum error of x and y for the ae (0) and ps (1) parts */
    double error[2][2] = {{0, 0}, {0, 0}};
    for (auto it : uc.spl_num_paw_atoms()) {
        int ia = uc.paw_atom_index(it.i);
        for (int j = 0; j < num_mag_dims__ + 1; j++) {
            for (int part = 0; part < 2; part++) {
                auto& xf = (part == 0) ? x.ae_density(j, ia) : x.ps_density(j, ia);
                auto& yf = (part == 0) ? y.ae_density(j, ia) : y.ps_density(j, ia);
                for (size_t i = 0; i < xf.size(); i++) {
                    double x0      = value(0, part, j, ia, i);
                    double y0      = value(1, part, j, ia, i);
                    error[part][0] = std::max(error[part][0], std::abs(xf[i] - (c * x0 + s * y0)));
                    error[part][1] = std::max(error[part][1], std::abs(yf[i] - (c * y0 - s * x0)));
                }
            }
        }
    }

    std::printf("num_mag_dims = %i, max. error: ae x %.2e, ae y %.2e, ps x %.2e, ps y %.2e\n", num_mag_dims__,
                error[0][0], error[0][1], error[1][0], error[1][1]);

    double const tol{1e-12};
    return (error[0][0] > tol || error[0][1] > tol || error[1][0] > tol || error[1][1] > tol) ? 1 : 0;
}

static int
test_paw_density_mixing()
{
    int result{0};
    for (int num_mag_dims : {0, 1, 3}) {
        result += test_paw_density_rotate(num_mag_dims);
    }
    return result;
}

int
main()
{
    sirius::initialize(true);
    int status = call_test("rotate() of the PAW density", test_paw_density_mixing);
    sirius::finalize();
    return status;
}
