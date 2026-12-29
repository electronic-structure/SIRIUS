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

enum class Mesh
{
    single,
    full,
    reduced
};

int
test_lapw_xc_scf(bool collinear, bool occupied_core, bool meta, Mesh mesh, double& total_energy)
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
    if (meta) {
        if (occupied_core) {
            config["parameters"]["xc_functionals"] = {"XC_MGGA_X_SCAN", "XC_MGGA_C_SCAN"};
        } else {
            config["parameters"]["xc_functionals"] = {"XC_MGGA_X_TPSS", "XC_MGGA_C_TPSS"};
        }
        if (collinear) {
            config["parameters"]["fixed_mag"] = 0.4;
        }
    }
    bool reduce                          = mesh == Mesh::reduced;
    bool single                          = mesh == Mesh::single;
    config["parameters"]["use_symmetry"] = reduce;
    Simulation_context ctx(config);
    auto& cell = ctx.unit_cell();
    cell.set_lattice_vectors({{6, 0, 0}, {0, 7, 0}, {0, 0, 8}});
    auto label = occupied_core ? "Li" : (collinear ? "H" : "He");
    auto& type = cell.add_atom_type(label);
    type.zn(occupied_core ? 3 : (collinear ? 1 : 2));
    if (occupied_core) {
        type.set_configuration(1, 0, 1, 2, true);
    }
    type.set_radial_grid(radial_grid_t::power, 201, 1e-5, 1.8, 2.0);
    auto grid = Radial_grid_factory<double>(radial_grid_t::power, 3000, 1e-7, 20.0, 3.0);
    std::vector<double> rho(grid.num_points());
    for (int ir = 0; ir < grid.num_points(); ++ir) {
        rho[ir] = collinear ? std::exp(-2 * grid[ir]) / pi : (16 / pi) * std::exp(-4 * grid[ir]);
        if (occupied_core) {
            rho[ir] += 54 * std::exp(-6 * grid[ir]) / pi;
        }
    }
    type.free_atom_density(rho);
    type.set_free_atom_radial_grid(std::move(grid));
    for (int l = 0; l <= 3; ++l) {
        type.add_aw_descriptor(l + 1, l, -0.3, 0, 0);
        type.add_aw_descriptor(l + 1, l, -0.3, 1, 0);
    }
    type.add_lo_descriptor(0, 1, 0, -0.7, 0, 0);
    type.add_lo_descriptor(0, 1, 0, -0.7, 1, 0);
    // Keep the off-centre single-k-point test alongside the symmetry-closed mesh.
    double x0 = single ? 0.41 : 0.5;
    double y0 = single ? 0.43 : 0.5;
    double z0 = single ? 0.46 : 0.5;
    cell.add_atom(label, {x0, y0, z0}, {0, 0, collinear ? 0.5 : 0.0});
    auto points = std::make_shared<xc_point_set_t>(ctx);
    std::array<double, 3> centre{6 * x0, 7 * y0, 8 * z0};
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
                std::array<double, 3> xyz{6 * (x + (single ? 0.37 : 0.5)) / n, 7 * (y + (single ? 0.29 : 0.5)) / n,
                                          8 * (z + (single ? 0.41 : 0.5)) / n};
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
    int calls{0};
    double strength{1};
    double spin_difference{0};
    auto callback = [&](Simulation_context const& context, xc_callback_input_t const& in, xc_callback_output_t& out) {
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
    if (!meta) {
        ctx.cb().external_xc_points_ = points;
        ctx.cb().external_xc_        = callback;
    }
    ctx.initialize();
    auto ks = single ? K_point_set(ctx) : K_point_set(ctx, {2, 2, 1}, {1, 1, 0}, reduce);
    if (single) {
        ks.add_kpoint({0.07, -0.03, 0.02}, 1);
        ks.initialize();
    } else if (ks.num_kpoints() != (reduce ? 1 : 4)) {
        RTE_THROW("Unexpected LAPW k-point reduction");
    }
    DFT_ground_state gs(ks);
    gs.initial_state();
    auto const result     = gs.find(1e-9, 1e-10, 1e-11, 120, false);
    total_energy          = gs.total_energy() + ks.entropy_sum();
    auto const& potential = gs.potential();
    auto c                = potential.lapw_xc_contractions(gs.density());
    auto energy           = potential.energy_exc(gs.density());
    double expected_xc    = 2 * energy;
    if (meta) {
        auto scaled = [&](double h) {
            Density d(ctx);
            copy(gs.density(), d);
            for (int s = 0; s < ctx.num_spins(); ++s) {
                d.component(s) *= 1 + h;
                d.kinetic_density().component(s) *= 1 + h;
            }
            Potential p(ctx);
            p.generate(d, false, true);
            return p.energy_exc(d);
        };
        expected_xc = (scaled(1e-5) - scaled(-1e-5)) / 2e-5;
        std::cout << "Libxc XC contraction residual: " << c.rho + c.magnetic + c.tau - expected_xc << '\n';
    }
    if (!result.at("converged").get<bool>() || !std::isfinite(energy) || std::abs(c.tau) < 1e-8 ||
        (!meta && (calls < 2 || (collinear && spin_difference < 1e-6))) ||
        !(std::abs(c.rho + c.magnetic + c.tau - expected_xc) < 1e-8)) {
        std::cerr << "SCF converged: " << result.at("converged") << ", spin difference: " << spin_difference
                  << ", tau contraction: " << c.tau
                  << ", XC contraction residual: " << c.rho + c.magnetic + c.tau - expected_xc << '\n';
        return 1;
    }
    // At fixed density, occupations and radial basis the band-energy derivative is the valence XC contraction.
    auto basis = potential.create_lapw_basis();
    double core_term{0}, max_overlap{0};
    if (occupied_core && ctx.comm().rank() == 0) {
        auto const& rb    = basis->radial_basis(atom_index_t::global(0));
        auto const& core  = *rb.point_core_;
        auto const& shell = core.states.at(0).at(0);
        Spline<double> product(radial);
        for (int order = 0; order < type.indexr().max_order(0); ++order) {
            auto idx = type.indexr().index_of(angular_momentum(0), order);
            for (int ir = 0; ir < radial.num_points(); ++ir) {
                product(ir) = shell.value[ir] * rb.radial_function(ir, idx);
            }
            max_overlap = std::max(max_overlap, std::abs(product.interpolate().integrate(2)));
        }
        auto const& xc = potential.lapw_point_xc()->core[0];
        for (size_t ir = 0; ir < core.rho.size(); ++ir) {
            core_term += core.rho[ir] * xc[0][ir] + core.tau[ir] * xc[1][ir];
        }
    }
    ctx.comm().bcast(&max_overlap, 1, 0);
    if (max_overlap > 1e-7) {
        std::cerr << "Li 1s core-valence overlap: " << max_overlap << '\n';
        return 1;
    }
    ctx.comm().bcast(&core_term, 1, 0);
    auto bands = [&](double scale) {
        strength = scale;
        if (meta) {
            ctx.cfg().unlock();
            ctx.cfg().parameters().xc_functionals_weight({scale, scale});
            ctx.cfg().lock();
        }
        Potential p(ctx);
        p.generate(gs.density(), false, true);
        Hamiltonian0<double> h(p, basis);
        diagonalize<double, double>(h, ks, 1e-11, 1);
        return ks.valence_eval_sum();
    };
    constexpr double eps = 1e-4;
    double plus          = bands(1 + eps);
    double slope         = (plus - bands(1 - eps)) / (2 * eps);
    double expected      = c.rho + c.magnetic + c.tau - core_term;
    std::cout << "Band-energy derivative error: " << slope - expected << '\n';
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
    std::string mode   = argc > 1 ? argv[1] : "scalar";
    bool meta          = argc > 2 && std::string(argv[2]) == "meta";
    bool occupied_core = mode == "core";
    bool collinear     = mode == "collinear" || occupied_core;
    auto run           = [&](Mesh mesh, double& energy) {
        return test_lapw_xc_scf(collinear, occupied_core, meta, mesh, energy);
    };
    double original{}, full{}, reduced{};
    auto status = run(Mesh::single, original);
    // Libxc meta-GGAs require an unreduced mesh.
    if (!meta) {
        status += run(Mesh::full, full);
        status += run(Mesh::reduced, reduced);
        if (!(std::abs(full - reduced) < 2e-8)) {
            std::cerr << "LAPW full vs. reduced k-mesh energy difference: " << full - reduced << '\n';
            status = 1;
        }
    }
    sirius::finalize();
    return status;
}
