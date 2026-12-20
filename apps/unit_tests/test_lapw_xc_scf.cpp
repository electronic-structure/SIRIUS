/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <sirius_init.hpp>
#include "dft/dft_ground_state.hpp"
#include "hamiltonian/diagonalize.hpp"
#include "hamiltonian/hamiltonian.hpp"
#include "core/json.hpp"

using namespace sirius;

int
test_lapw_xc_scf(bool collinear, bool reduce, double& total_energy)
{
    auto config                          = R"({"parameters": {
        "electronic_structure_method": "full_potential_lapwlo", "use_symmetry": false,
        "pw_cutoff": 5.0, "gk_cutoff": 1.5, "num_bands": 4, "xc_functionals": [],
        "core_relativity": "none", "valence_relativity": "none", "auto_rmt": 0,
        "lmax_apw": 3, "lmax_rho": 6, "lmax_pot": 6, "smearing_width": 0.01
    }, "control": {"processing_unit": "CPU", "verbosity": 0, "use_second_variation": false},
    "iterative_solver": {"type": "exact", "min_tolerance": 1e-11},
    "mixer": {"type": "linear", "beta": 0.4, "use_hartree": false}})"_json;
    config["parameters"]["num_mag_dims"] = collinear ? 1 : 0;
    config["parameters"]["use_symmetry"] = reduce;
    Simulation_context ctx(config);
    auto& cell = ctx.unit_cell();
    cell.set_lattice_vectors({{6, 0, 0}, {0, 7, 0}, {0, 0, 8}});
    auto label = collinear ? "H" : "He";
    auto& type = cell.add_atom_type(label);
    type.zn(collinear ? 1 : 2);
    type.set_radial_grid(radial_grid_t::power, 201, 1e-5, 1.8, 2.0);
    auto grid = Radial_grid_factory<double>(radial_grid_t::power, 3000, 1e-7, 20.0, 3.0);
    std::vector<double> rho(grid.num_points());
    for (int ir = 0; ir < grid.num_points(); ++ir) {
        rho[ir] = collinear ? std::exp(-2 * grid[ir]) / pi : (16 / pi) * std::exp(-4 * grid[ir]);
    }
    type.free_atom_density(rho);
    type.set_free_atom_radial_grid(std::move(grid));
    for (int l = 0; l <= 3; ++l) {
        type.add_aw_descriptor(l + 1, l, -0.3, 0, 0);
        type.add_aw_descriptor(l + 1, l, -0.3, 1, 0);
    }
    type.add_lo_descriptor(0, 1, 0, -0.7, 0, 0);
    type.add_lo_descriptor(0, 1, 0, -0.7, 1, 0);
    cell.add_atom(label, {0.5, 0.5, 0.5}, {0, 0, collinear ? 0.5 : 0.0});
    auto points = std::make_shared<xc_point_set_t>(ctx);
    std::array<double, 3> centre{3, 3.5, 4};
    auto add = [&](std::array<double, 3> xyz, double weight) {
        if (ctx.comm().rank() == 0) {
            points->coordinates.push_back(xyz);
            points->energy_weights.push_back(weight);
            points->descriptor_weights.push_back(weight);
        }
    };
    constexpr int n = 10;
    for (int z = 0; z < n; ++z) {
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                std::array<double, 3> xyz{6 * (x + 0.5) / n, 7 * (y + 0.5) / n, 8 * (z + 0.5) / n};
                if (std::hypot(xyz[0] - centre[0], xyz[1] - centre[1], xyz[2] - centre[2]) > type.mt_radius()) {
                    add(xyz, 336.0 / (n * n * n));
                }
            }
        }
    }
    // Use radial shells inside the muffin-tin and Cartesian points outside.
    auto const& radial = type.radial_grid();
    for (int ir = 1; ir + 1 < radial.num_points(); ++ir) {
        double r = radial[ir], dr = (radial[ir + 1] - radial[ir - 1]) / 2;
        for (int axis = 0; axis < 3; ++axis) {
            for (int sign : {-1, 1}) {
                auto xyz = centre;
                xyz[axis] += sign * r;
                add(xyz, fourpi * r * r * dr / 6);
            }
        }
    }
    if (!points->coordinates.empty()) {
        points->block_sizes   = {static_cast<int>(points->coordinates.size())};
        points->block_centres = {centre};
    }
    ctx.cb().external_xc_points_ = points;
    int calls{0};
    double strength{1};
    double spin_difference{0};
    ctx.cb().external_xc_ = [&](Simulation_context const& context, xc_callback_input_t const& in,
                                xc_callback_output_t& out) {
        ++calls;
        spin_difference = 0;
        for (int s = 0; s < in.num_spins; ++s) {
            for (int p = 0; p < in.num_points; ++p) {
                int i       = p + s * in.num_points;
                double w    = strength * 0.1 * in.points->energy_weights[p];
                out.vrho[i] = -(0.1 + 0.05 * s) * w * in.rho[i];
                out.vtau[i] = (0.03 + 0.01 * s) * w * in.tau[i];
                out.energy += 0.5 * (in.rho[i] * out.vrho[i] + in.tau[i] * out.vtau[i]);
                for (int x = 0; x < 3; ++x) {
                    int j            = p + in.num_points * (x + 3 * s);
                    out.vgradient[j] = 0.002 * w * in.gradient[j];
                    out.energy += 0.5 * in.gradient[j] * out.vgradient[j];
                }
                if (s == 1) {
                    spin_difference += w * std::abs(in.rho[i] - in.rho[p]);
                }
            }
        }
        context.comm().allreduce(&out.energy, 1);
        context.comm().allreduce(&spin_difference, 1);
    };
    ctx.initialize();
    K_point_set ks(ctx, {2, 2, 1}, {1, 1, 0}, reduce);
    if (ks.num_kpoints() != (reduce ? 1 : 4)) {
        RTE_THROW("Unexpected LAPW k-point reduction");
    }
    DFT_ground_state gs(ks);
    gs.initial_state();
    auto const result     = gs.find(1e-9, 1e-10, 1e-11, 120, false);
    auto const& potential = gs.potential();
    auto c                = potential.lapw_xc_contractions(gs.density());
    auto energy           = potential.energy_exc(gs.density());
    if (!result.at("converged").get<bool>() || !std::isfinite(energy) || std::abs(c.tau) < 1e-8 || calls < 2 ||
        (collinear && spin_difference < 1e-6) || std::abs(c.rho + c.magnetic + c.tau - 2 * energy) > 1e-8) {
        std::cerr << "SCF converged: " << result.at("converged") << ", spin difference: " << spin_difference
                  << ", tau contraction: " << c.tau
                  << ", XC contraction residual: " << c.rho + c.magnetic + c.tau - 2 * energy << '\n';
        return 1;
    }
    total_energy = gs.total_energy() + ks.entropy_sum();
    // At fixed density, occupations and radial basis the band-energy derivative is the valence XC contraction.
    auto basis = potential.create_lapw_basis();
    auto bands = [&](double scale) {
        strength = scale;
        Potential p(ctx);
        p.generate(gs.density(), false, true);
        Hamiltonian0<double> h(p, basis);
        diagonalize<double, double>(h, ks, 1e-11, 1);
        return ks.valence_eval_sum();
    };
    constexpr double eps = 1e-4;
    double plus          = bands(1 + eps);
    double slope         = (plus - bands(1 - eps)) / (2 * eps);
    double expected      = c.rho + c.magnetic + c.tau;
    if (!std::isfinite(slope) || std::abs(slope - expected) > 1e-7) {
        std::cerr << "Band-energy derivative: " << slope << ", valence XC contraction: " << expected << '\n';
        return 1;
    }
    return 0;
}

int
main(int argc, char** argv)
{
    sirius::initialize(1);
    bool collinear = argc > 1 && std::string(argv[1]) == "collinear";
    double full{}, reduced{};
    auto status = test_lapw_xc_scf(collinear, false, full);
    status += test_lapw_xc_scf(collinear, true, reduced);
    if (!(std::abs(full - reduced) < 2e-8)) {
        std::cerr << "LAPW full vs. reduced k-mesh energy difference: " << full - reduced << '\n';
        status = 1;
    }
    sirius::finalize();
    return status;
}
