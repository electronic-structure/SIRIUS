/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <sirius_init.hpp>
#include <testing.hpp>
#include "dft/energy.hpp"
#include "dft/dft_ground_state.hpp"
#include "hamiltonian/hamiltonian.hpp"
#include "core/json.hpp"
#ifdef SIRIUS_USE_PUGIXML
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unistd.h>
#endif

using namespace sirius;

#ifdef SIRIUS_USE_PUGIXML
int
test_upf_core_tau()
{
    Simulation_parameters params;
    params.electronic_structure_method("pseudopotential");
    auto read = [&](std::string const& data, bool nlcc = true) {
        char file[] = "test_core_tau_XXXXXX.upf";
        int fd      = mkstemps(file, 4);
        if (fd == -1) {
            RTE_THROW("cannot create UPF test file");
        }
        close(fd);
        std::ofstream(file) << R"(<UPF version="2.0.1"><PP_HEADER element="He" pseudo_type="NC" z_valence="2"
            mesh_size="4" number_of_proj="0" core_correction=")"
                            << (nlcc ? "T" : "F") << R"("/>
            <PP_MESH><PP_R>0.1 0.2 0.3 0.4</PP_R></PP_MESH><PP_LOCAL>-4 -3 -2 -1</PP_LOCAL>
            <PP_NLCC>1 0.5 0.25 0</PP_NLCC><PP_RHOATOM>0 1 1 0</PP_RHOATOM>)"
                            << data << "</UPF>";
        Atom_type type(params, 0, "He", "");
        try {
            type.read_input(std::string(file));
        } catch (...) {
            std::remove(file);
            throw;
        }
        std::remove(file);
        return type;
    };
    std::string tag = R"(<PP_TAUMOD type="real" size="4" convention="hartree_per_volume">)";
    auto valid      = tag + "0.75 0.5 0.25 0</PP_TAUMOD>";
    auto type       = read(valid);
    type.check_ps_core_kinetic_density();
    if (type.ps_core_kinetic_density() != std::vector<double>{0.75, 0.5, 0.25, 0}) {
        RTE_THROW("UPF model-core tau changed during import");
    }
    // Loading for ordinary DFT must succeed even when external XC cannot use the core.
    for (auto const& legacy :
         {read(""), read("<PP_TAUATOM>1 1 1 1</PP_TAUATOM>"), read("<PP_TAUMOD>1 1 1 1</PP_TAUMOD>"),
          read(R"(<PP_TAUMOD convention="unknown">1 1 1 1</PP_TAUMOD>)"), read(valid, false)}) {
        try {
            legacy.check_ps_core_kinetic_density();
        } catch (std::exception const&) {
            continue;
        }
        RTE_THROW("external XC accepted inconsistent or missing UPF model-core tau");
    }
    auto bad_size = valid;
    bad_size.replace(bad_size.find("4"), 1, "4.5");
    for (auto const& data : {valid + valid, bad_size, tag + "1 2 3</PP_TAUMOD>", tag + "1 2 3 -1</PP_TAUMOD>",
                             tag + "1 2 3 4 junk</PP_TAUMOD>"}) {
        try {
            read(data);
        } catch (std::exception const&) {
            continue;
        }
        RTE_THROW("invalid UPF PP_TAUMOD accepted");
    }
    return 0;
}
#endif

// A nonlocal tau moment couples all point rows, including a descriptor-only row.
void
functional(Simulation_context const& ctx, xc_callback_input_t const& in, xc_callback_output_t& out)
{
    int nr = in.num_points;
    mpi::Communicator comm(in.points ? ctx.comm().native() : ctx.spfft<double>().communicator());
    double moment{0}, energy{0};
    for (int s = 0; s < in.num_spins; s++) {
        for (int p = 0; p < nr; p++) {
            moment += (in.points ? in.points->descriptor_weights[p] : in.point_weight) * in.tau[p + nr * s];
        }
    }
    comm.allreduce(&moment, 1);
    // The coupling constant must not hide additional cell dependence from the geometry callback.
    constexpr double moment_scale = 1.0 / 720;
    for (int s = 0; s < in.num_spins; s++) {
        int block{0}, start{0};
        for (int p = 0; p < nr; p++) {
            int j    = p + nr * s;
            double n = in.rho[j], t = in.tau[j];
            double w     = in.points ? in.points->energy_weights[p] : in.point_weight;
            double d     = in.points ? in.points->descriptor_weights[p] : in.point_weight;
            double scale = in.points ? 1 : 1 / in.point_weight;
            double local = 0.7 * n * n + 0.3 * t * t + 0.2 * n * t;
            double position{0};
            if (in.points) {
                if (p - start == in.points->block_sizes[block]) {
                    start = p;
                    block++;
                }
                for (int x = 0; x < 3; x++) {
                    double r = in.points->coordinates[p][x] - in.points->block_centres[block][x];
                    position += 0.002 * r * r;
                    if (out.geometry) {
                        out.geometry->coordinates[p][x] += 0.004 * w * n * r;
                        out.geometry->block_centres[block][x] -= 0.004 * w * n * r;
                    }
                }
            }
            local += position * n;
            energy += w * local;
            out.vrho[j] = scale * w * (1.4 * n + 0.2 * t + position);
            out.vtau[j] = scale * (w * (0.6 * t + 0.2 * n) + d * 0.4 * moment * moment_scale);
            for (int x = 0; x < 3; x++) {
                int k = p + nr * (x + 3 * s);
                energy += w * 0.1 * in.gradient[k] * in.gradient[k];
                local += 0.1 * in.gradient[k] * in.gradient[k];
                out.vgradient[k] = scale * w * 0.2 * in.gradient[k];
            }
            if (out.geometry) {
                out.geometry->energy_weights[p] += local;
                out.geometry->descriptor_weights[p] += 0.4 * moment * moment_scale * t;
            }
        }
    }
    comm.allreduce(&energy, 1);
    out.energy = energy + 0.2 * moment * moment * moment_scale;
}

struct Geometry
{
    r3::vector<double> displacement;
    int mu{-1}, nu{-1};
    double strain{0}, energy{0};
    std::array<std::array<double, 5>, 2> fields{};
};

struct Orbital_result
{
    double energy;
    double scf_energy{0};
    std::vector<std::complex<double>> hpsi;
};

// Rotate a spinor with a nonzero relative phase. Subtraction cancels the ionic SOC
// and isolates the derivative of the point functional, including both transverse fields.
int
test_spinor_xc(Simulation_context& ctx, K_point_set& ks)
{
    Density density(ctx);
    Potential potential(ctx);
    // Break the fourfold symmetry of the trial state so transverse gradients probe the transpose.
    r3::vector<int> second = ctx.use_symmetry() ? r3::vector<int>{1, 1, 1} : r3::vector<int>{0, 0, 1};
    auto phase             = std::polar(1.0, 0.63);
    auto evaluate          = [&](double angle) {
        for (auto it : ks.spl_num_kpoints()) {
            auto kp   = ks.get<double>(it.i);
            auto& psi = kp->spinor_wave_functions();
            psi.zero(memory_t::host);
            for (int b = 0; b < ctx.num_bands(); b++) {
                kp->band_occupancy(b, 0, b == 0 ? 1 : 0);
            }
            for (int ig = 0; ig < kp->gkvec().count(); ig++) {
                auto g = kp->gkvec().gvec(gvec_index_t::local(ig));
                if (g == r3::vector<int>{} || g == second) {
                    psi.pw_coeffs(ig, wf::spin_index(0), wf::band_index(0)) = std::sqrt(0.5) * std::cos(angle);
                    psi.pw_coeffs(ig, wf::spin_index(1), wf::band_index(0)) = std::sqrt(0.5) * phase * std::sin(angle);
                }
            }
        }
        ks.sync_band<double, sync_band_t::occupancy>();
        density.generate<double>(ks, false, true, true);
        potential.generate(density, false, true);
        return potential.energy_exc(density);
    };
    auto contraction = [&](double angle) {
        Hamiltonian0<double> h0(potential);
        double result{0};
        for (auto it : ks.spl_num_kpoints()) {
            auto kp = ks.get<double>(it.i);
            wf::Wave_functions<double> hp(kp->gkvec_sptr(), wf::num_mag_dims(3), wf::num_bands(1), memory_t::host);
            h0(*kp).apply_h_s<std::complex<double>>(wf::spin_range(0, 2), wf::band_range(0, 1),
                                                    kp->spinor_wave_functions(), &hp, nullptr);
            for (int ig = 0; ig < kp->gkvec().count(); ig++) {
                auto g  = kp->gkvec().gvec(gvec_index_t::local(ig));
                auto dn = hp.pw_coeffs(ig, wf::spin_index(1), wf::band_index(0));
                if (angle == 0) {
                    result += std::norm(dn);
                } else if (g == r3::vector<int>{} || g == second) {
                    auto up = hp.pw_coeffs(ig, wf::spin_index(0), wf::band_index(0));
                    result +=
                            std::sqrt(2.0) * std::real(-std::sin(angle) * up + std::cos(angle) * std::conj(phase) * dn);
                }
            }
        }
        ctx.comm().allreduce(&result, 1);
        return result;
    };
    double angle = 0.37, h = 1e-5;
    double plus = evaluate(angle + h), minus = evaluate(angle - h);
    evaluate(angle);
    auto& tau             = density.kinetic_density();
    double t              = tau.scalar().integrate().total;
    double transverse     = std::abs(tau.vector(2).integrate().total - t * phase.imag() * std::sin(2 * angle));
    double d              = contraction(angle);
    ctx.cb().external_xc_ = [](auto const&, auto const&, auto&) {};
    evaluate(angle);
    d -= contraction(angle);
    evaluate(0);
    double flip  = contraction(0);
    double error = std::abs(d - (plus - minus) / (2 * h));
    if (ctx.comm().rank() == 0) {
        std::cout << "spinor XC derivative error: " << error << ", transverse tau error: " << transverse
                  << ", SOC spin-flip norm: " << std::sqrt(flip) << '\n';
    }
    return !(error < 1e-9 && std::abs(d) > 1e-9 && (ctx.so_correction() ? flip > 1e-14 : flip < 1e-20) &&
             transverse < 1e-12);
}

struct Spinor_mesh
{
    bool soc;
    std::vector<double> fields;
    double energy{0};
};

int
test_spinor_mesh(Simulation_context& ctx, Spinor_mesh& reference)
{
    ctx.unit_cell().add_atom("He", {0, 0, 0}, {0, 0, 1});
    ctx.unit_cell().add_atom("He", {0, 0, 0.35});
    auto q = std::make_shared<xc_point_set_t>(ctx);
    for (int ia = ctx.comm().rank(); ia < 2; ia += ctx.comm().size()) {
        auto centre = dot(ctx.unit_cell().lattice_vectors(), ctx.unit_cell().atom(ia).position());
        q->block_centres.push_back(centre);
        q->block_sizes.push_back(8);
        for (double x : {-0.8, 0.8}) {
            for (double y : {-0.8, 0.8}) {
                for (double z : {-0.8, 0.8}) {
                    q->coordinates.push_back(centre + r3::vector<double>{x, y, z});
                    q->energy_weights.push_back(40);
                    q->descriptor_weights.push_back(44);
                }
            }
        }
    }
    ctx.cb().external_xc_points_ = q;
    std::vector<double> fields;
    ctx.cb().external_xc_ = [&](auto const& c, auto const& in, auto& out) {
        if (in.num_spins != 4) {
            RTE_THROW("expected four spinor components");
        }
        int n = 4 * in.num_points;
        if (n) {
            fields.insert(fields.end(), in.rho, in.rho + n);
            fields.insert(fields.end(), in.gradient, in.gradient + 3 * n);
            fields.insert(fields.end(), in.tau, in.tau + n);
        }
        functional(c, in, out);
    };
    ctx.initialize();
    bool reduce = ctx.use_symmetry();
    K_point_set mesh(ctx, {2, 2, 2}, {1, 1, 1}, reduce);
    // Fourfold stars about z. The two kz planes are not related by magnetic symmetry.
    if (mesh.num_kpoints() != (reduce ? 2 : 8)) {
        RTE_THROW("unexpected spinor k-point reduction");
    }
    for (auto it : mesh.spl_num_kpoints()) {
        auto kp   = mesh.get<double>(it.i);
        auto& psi = kp->spinor_wave_functions();
        psi.zero(memory_t::host);
        for (int b = 0; b < ctx.num_bands(); b++) {
            kp->band_occupancy(b, 0, b == 0 ? 1 : 0);
        }
        // Fold the full mesh onto +/-1/4 and rotate the relative spinor phase only with SOC.
        auto k = kp->vk();
        r3::vector<int> shift;
        for (int x = 0; x < 3; x++) {
            shift[x] = -std::lround(k[x]);
        }
        int sx      = k[0] + shift[0] > 0 ? 1 : -1;
        int sy      = k[1] + shift[1] > 0 ? 1 : -1;
        auto phase  = std::polar(1.0, 0.63 + (reference.soc ? std::atan2(sy, sx) : 0));
        auto second = shift + r3::vector<int>{sx, sy, 1};
        for (int ig = 0; ig < kp->gkvec().count(); ig++) {
            auto g = kp->gkvec().gvec(gvec_index_t::local(ig));
            if (g == shift || g == second) {
                psi.pw_coeffs(ig, wf::spin_index(0), wf::band_index(0)) = std::sqrt(0.35);
                psi.pw_coeffs(ig, wf::spin_index(1), wf::band_index(0)) = std::sqrt(0.15) * phase;
            }
        }
    }
    mesh.sync_band<double, sync_band_t::occupancy>();
    Density density(ctx);
    Potential potential(ctx);
    double error{0};
    // Test the point projector in isolation, then together with PW symmetrization.
    for (bool project_pw : {false, true}) {
        fields.clear();
        density.generate<double>(mesh, project_pw, true, true);
        potential.generate(density, project_pw, true);
        double energy = potential.energy_exc(density);
        if (!reduce) {
            reference.fields      = std::move(fields);
            reference.energy      = energy;
            ctx.cb().external_xc_ = functional;
            return 0;
        }
        if (fields.size() != reference.fields.size() || fields.size() != 20 * q->coordinates.size()) {
            error = 1;
            continue;
        }
        auto compare = [&](double delta) {
            error = std::isfinite(delta) ? std::max(error, std::abs(delta)) : std::numeric_limits<double>::infinity();
        };
        compare(energy - reference.energy);
        for (size_t i = 0; i < fields.size(); i++) {
            compare(fields[i] - reference.fields[i]);
        }
    }
    ctx.comm().allreduce<double, mpi::op_t::max>(&error, 1);
    if (ctx.comm().rank() == 0) {
        std::cout << "full and reduced spinor fields and XC energy error: " << error << '\n';
    }
    ctx.cb().external_xc_ = functional;
    K_point_set trial(ctx);
    trial.add_kpoint({0.13, -0.17, 0.07}, 1);
    trial.initialize();
    int failures = test_spinor_xc(ctx, trial);
    return failures + !(error < 1e-12);
}

int
test_external_xc(bool gamma, int mag, bool points, bool nlcc, Geometry* deformation, bool symmetry = false,
                 device_t device = device_t::CPU, Orbital_result* sample = nullptr, Spinor_mesh* mesh = nullptr)
{
    auto conf                          = R"({"parameters": {
        "electronic_structure_method":"pseudopotential", "use_symmetry":false,
        "pw_cutoff":8.0, "gk_cutoff":2.6, "num_bands":4, "xc_functionals":[]
    }, "control":{"mpi_grid_dims":[1,1], "processing_unit":"CPU", "verbosity":0}})"_json;
    conf["control"]["processing_unit"] = device == device_t::GPU ? "GPU" : "CPU";
    conf["parameters"]["gamma_point"]  = gamma;
    conf["parameters"]["num_mag_dims"] = mag;
    conf["parameters"]["use_symmetry"] = symmetry;
    if (symmetry && mag != 3) {
        conf["iterative_solver"] = {{"type", "exact"}, {"min_tolerance", 1e-11}};
        conf["mixer"]            = {{"type", "linear"}, {"beta", 0.4}, {"use_hartree", false}};
    }
    double charge                      = mesh ? 3 : mag == 3 ? 1 : (gamma || symmetry) ? 0 : 0.25;
    conf["parameters"]["extra_charge"] = charge;
    // Cover both FFT replication and a distributed FFT with the same test executable.
    if (!points || !gamma) {
        conf["control"]["mpi_grid_dims"] = {mpi::Communicator::world().size(), 1};
    }
    Simulation_context ctx(conf);
    r3::matrix<double> lattice{{8, 0, 0}, {0, 9, 0}, {0, 0, 10}};
    if (mesh) {
        lattice(1, 1) = 8;
    }
    if (deformation && deformation->mu >= 0) {
        auto base = lattice;
        for (int j = 0; j < 3; j++) {
            lattice(deformation->mu, j) += deformation->strain * base(deformation->nu, j);
        }
    }
    ctx.unit_cell().set_lattice_vectors(lattice);
    auto atom = dot(lattice, r3::vector<double>{0.2, 0.3, 0.4});
    if (deformation) {
        atom += deformation->displacement;
    }
    auto& type = ctx.unit_cell().add_atom_type("He");
    type.zn(2);
    type.set_radial_grid(radial_grid_t::lin_exp, 400, 0.0, 20.0, 6);
    // A smooth Coulomb-tail PP also exercises the charged-cell G=0 stress contribution.
    std::vector<double> rho(400), orbital(400), vlocal(400), core(400), core_tau(400);
    for (int ir = 0; ir < 400; ir++) {
        double r    = type.radial_grid(ir);
        rho[ir]     = 4 * std::exp(-r * r) * r;
        orbital[ir] = std::exp(-r);
        vlocal[ir]  = r > 0 ? -2 * std::erf(r / 0.8) / r : -4 / (std::sqrt(pi) * 0.8);
        if (nlcc) {
            core[ir]     = 0.025 * std::exp(-2 * r * r);
            core_tau[ir] = 0.015 * std::exp(-3 * r * r);
        }
    }
    type.local_potential(vlocal);
    type.ps_core_charge_density(core);
    if (nlcc) {
        type.ps_core_kinetic_density(core_tau);
    }
    type.ps_total_charge_density(rho);
    type.add_ps_atomic_wf(1, angular_momentum(0), orbital);
    ctx.cb().external_xc_spinor_ = mag == 3;
    if (mag == 3 && (!mesh || mesh->soc)) {
        type.spin_orbit_coupling(true);
        for (int i = 0; i < 400; i++) {
            auto r     = type.radial_grid(i);
            orbital[i] = r * r * std::exp(-r * r);
        }
        type.add_beta_radial_function(angular_momentum(1, -1), orbital);
        type.add_beta_radial_function(angular_momentum(1, 1), orbital);
        matrix<double> d({2, 2});
        d.zero();
        d(0, 0) = 0.4;
        d(1, 1) = 0.1;
        type.d_mtrx_ion(d);
    } else {
        type.d_mtrx_ion(matrix<double>({0, 0}));
    }
    if (mesh) {
        return test_spinor_mesh(ctx, *mesh);
    }
    ctx.unit_cell().add_atom("He", dot(r3::inverse(lattice), atom));
    std::array<std::array<double, 5>, 2> probe{};
    ctx.cb().external_xc_ = [&](auto const& c, auto const& in, auto& out) {
        if (in.points && in.num_points && mag != 3) {
            for (int s = 0; s < in.num_spins; s++) {
                auto n   = in.num_points;
                probe[s] = {in.rho[n * s], in.gradient[n * (3 * s)], in.gradient[n * (3 * s + 1)],
                            in.gradient[n * (3 * s + 2)], in.tau[n * s]};
            }
        }
        functional(c, in, out);
    };
    std::vector<r3::vector<double>> fractions;
    if (points) {
        auto q = std::make_shared<xc_point_set_t>(ctx);
        // A single owner deliberately leaves every other context rank empty.
        if (ctx.comm().rank() == 0) {
            for (int z = 0; z < 4; z++) {
                for (int y = 0; y < 4; y++) {
                    for (int x = 0; x < 4; x++) {
                        r3::vector<double> f{0.037 + x / 4.0, 0.029 + y / 4.0, 0.041 + z / 4.0};
                        if (symmetry) {
                            f = {0.2 + (x - 1.5) / 4, 0.3 + (y - 1.5) / 4, 0.4 + (z - 1.5) / 4};
                        } else if (x + y + z == 0) {
                            f = {1.237, 0.329, 0.441}; // Descriptor-only point near a periodic image of the core.
                        }
                        fractions.push_back(f);
                        auto r = dot(lattice, f) + atom - r3::vector<double>{1.6, 2.7, 4.0};
                        q->coordinates.push_back({r[0], r[1], r[2]});
                        q->energy_weights.push_back(ctx.unit_cell().omega() / 64);
                        q->descriptor_weights.push_back(1.1 * ctx.unit_cell().omega() / 64);
                    }
                }
            }
            if (!symmetry) {
                q->energy_weights[0] = 0;
            }
            q->block_sizes   = {64};
            q->block_centres = {{atom[0], atom[1], atom[2]}};
        }
        ctx.cb().external_xc_points_   = q;
        ctx.cb().external_xc_geometry_ = functional;
        ctx.cb().external_xc_pullback_ = [&fractions](auto const& c, auto const& q, auto const& d, auto& out) {
            auto inverse = r3::inverse(c.unit_cell().lattice_vectors());
            for (size_t p = 0; p < q.coordinates.size(); p++) {
                double volume =
                        q.energy_weights[p] * d.energy_weights[p] + q.descriptor_weights[p] * d.descriptor_weights[p];
                for (int x = 0; x < 3; x++) {
                    out.atoms[0][x] += d.coordinates[p][x];
                    for (int y = 0; y < 3; y++) {
                        out.lattice[x + 3 * y] += d.coordinates[p][x] * fractions[p][y] + volume * inverse(y, x);
                    }
                }
            }
            for (auto const& centre : d.block_centres) {
                for (int x = 0; x < 3; x++) {
                    out.atoms[0][x] += centre[x];
                }
            }
            c.comm().allreduce(out.atoms[0].data(), 3);
            c.comm().allreduce(out.lattice.data(), 9);
        };
    }
    ctx.initialize();
    K_point_set ks(ctx);
    ks.add_kpoint(gamma ? r3::vector<double>{0, 0, 0} : r3::vector<double>{0.13, -0.17, 0.07}, 1);
    ks.initialize();
    if (mag == 3) {
        return test_spinor_xc(ctx, ks);
    }
    auto coefficient = [&](r3::vector<int> g, double angle, bool derivative) {
        std::complex<double> a{0}, b{0};
        if (g[1] == 0 && g[2] == 0 && (gamma ? std::abs(g[0]) == 2 : g[0] == 2)) {
            a = gamma ? std::sqrt(0.5) : 1;
        }
        if (g[0] == 0 && g[2] == 0 && (gamma ? std::abs(g[1]) == 1 : g[1] == 1)) {
            b = std::polar(gamma ? std::sqrt(0.5) : 1.0, gamma && g[1] < 0 ? -0.4 : 0.4);
        }
        return derivative ? -std::sin(angle) * a + std::cos(angle) * b : std::cos(angle) * a + std::sin(angle) * b;
    };
    Density density(ctx);
    Potential potential(ctx);
    auto evaluate = [&](double step) {
        for (auto it : ks.spl_num_kpoints()) {
            auto kp   = ks.get<double>(it.i);
            auto& psi = kp->spinor_wave_functions();
            psi.zero(memory_t::host);
            for (int s = 0; s < ctx.num_spins(); s++) {
                kp->band_occupancy(0, s, (mag ? (s ? 0.8 : 1.2) : 2.0) * (1 - charge / 2));
                for (int b = 1; b < ctx.num_bands(); b++) {
                    kp->band_occupancy(b, s, 0);
                }
                for (int ig = 0; ig < kp->gkvec().count(); ig++) {
                    auto g = kp->gkvec().gvec(gvec_index_t::local(ig));
                    psi.pw_coeffs(ig, wf::spin_index(s), wf::band_index(0)) =
                            coefficient(g, 0.37 + 0.1 * s + step, false);
                }
            }
        }
        ks.sync_band<double, sync_band_t::occupancy>();
        density.generate<double>(ks, false, true, true);
        potential.generate(density, false, true);
        return density.kinetic_density().scalar().integrate().total + 0.5 * potential.energy_vha() +
               energy_vloc(density, potential) + potential.energy_exc(density) + potential.ewald_energy();
    };
    double center = evaluate(0), derivative{0};
    if (deformation) {
        deformation->energy = center;
        deformation->fields = probe;
        return 0;
    }
    Hamiltonian0<double> h0(potential);
    for (auto it : ks.spl_num_kpoints()) {
        auto kp = ks.get<double>(it.i);
        auto hk = h0(*kp);
        wf::Wave_functions<double> hphi(kp->gkvec_sptr(), wf::num_mag_dims(mag), wf::num_bands(1), memory_t::host);
        auto psi_mem  = kp->spinor_wave_functions().memory_guard(ctx.processing_unit_memory_t(), wf::copy_to::device);
        auto hpsi_mem = hphi.memory_guard(ctx.processing_unit_memory_t());
        for (int s = 0; s < ctx.num_spins(); s++) {
            if (gamma) {
                hk.apply_h_s<double>(wf::spin_range(s), wf::band_range(0, 1), kp->spinor_wave_functions(), &hphi,
                                     nullptr);
            } else {
                hk.apply_h_s<std::complex<double>>(wf::spin_range(s), wf::band_range(0, 1), kp->spinor_wave_functions(),
                                                   &hphi, nullptr);
            }
            if (device == device_t::GPU) {
                hphi.copy_to(memory_t::host);
            }
            double expectation{0};
            for (int ig = 0; ig < kp->gkvec().count(); ig++) {
                auto g        = kp->gkvec().gvec(gvec_index_t::local(ig));
                double factor = gamma && dot(g, g) ? 2 : 1;
                auto h        = hphi.pw_coeffs(ig, wf::spin_index(s), wf::band_index(0));
                if (sample) {
                    sample->hpsi.push_back(h);
                }
                auto c = coefficient(g, 0.37 + 0.1 * s, false);
                auto d = coefficient(g, 0.37 + 0.1 * s, true);
                derivative += 2 * kp->weight() * kp->band_occupancy(0, s) * factor * std::real(std::conj(d) * h);
                expectation += factor * std::real(std::conj(c) * h);
            }
            kp->comm().allreduce(&expectation, 1);
            kp->band_energy(0, s, expectation);
        }
    }
    ctx.comm().allreduce(&derivative, 1);
    ks.sync_band<double, sync_band_t::energy>();
    int failures{0};
    auto check = [&](char const* name, double error, double tolerance) {
        if (ctx.comm().rank() == 0) {
            std::cout << name << ": " << error << '\n';
        }
        failures += !std::isfinite(error) || error > tolerance;
    };
    if (nlcc) {
        Geometry valence;
        test_external_xc(gamma, mag, points, false, &valence);
        double error{0};
        if (ctx.comm().rank() == 0) {
            r3::vector<double> d{0.037 * 8, 0.029 * 9, 0.041 * 10};
            double r2 = r3::dot(d, d);
            double n = 0.025 * std::exp(-2 * r2), t = 0.015 * std::exp(-3 * r2);
            std::array<double, 5> expected{n, -4 * n * d[0], -4 * n * d[1], -4 * n * d[2], t};
            for (int s = 0; s < ctx.num_spins(); s++) {
                for (size_t j = 0; j < expected.size(); j++) {
                    error = std::max(error,
                                     std::abs(probe[s][j] - valence.fields[s][j] - expected[j] / ctx.num_spins()));
                }
            }
        }
        ctx.comm().allreduce<double, mpi::op_t::max>(&error, 1);
        check("frozen core density, gradient and tau at an image point", error, 2e-7);
    }
    check("XC total-energy accounting", std::abs(ks_energy(ctx, ks, density, potential) - center), 2e-10);
    check("orbital kinetic-energy contraction",
          std::abs(energy_kin(ctx, ks, density, potential) - density.kinetic_density().scalar().integrate().total),
          2e-10);
    double h = 5e-5;
    check("nonlocal XC orbital derivative", std::abs((evaluate(h) - evaluate(-h)) / (2 * h) - derivative), 6e-9);
    if (sample) {
        sample->energy = center;
        if (mag) {
            DFT_ground_state gs(ks);
            gs.initial_state();
            failures += !gs.find(1e-8, 1e-10, 1e-11, 120, false).at("converged").get<bool>();
            sample->scf_energy = free_energy(ctx, ks, gs.density(), gs.potential());
        }
        return failures;
    }
    if (symmetry) {
        auto mesh_energy = [&](bool reduce) {
            K_point_set mesh(ctx, {2, 1, 1}, {1, 0, 0}, reduce);
            if (mesh.num_kpoints() != (reduce ? 1 : 2)) {
                RTE_THROW("unexpected number of k-points in the external XC symmetry test");
            }
            DFT_ground_state gs(mesh);
            gs.initial_state();
            if (!gs.find(1e-10, 1e-11, 1e-11, 150, false).at("converged").get<bool>()) {
                RTE_THROW("external XC symmetry test did not converge");
            }
            return free_energy(ctx, mesh, gs.density(), gs.potential());
        };
        check("full and irreducible point XC energies", std::abs(mesh_energy(false) - mesh_energy(true)), 2e-9);
        auto q = std::make_shared<xc_point_set_t>(*ctx.cb().external_xc_points_);
        if (!q->descriptor_weights.empty()) {
            q->descriptor_weights.front() *= 2;
        }
        ctx.cb().external_xc_points_ = q;
        try {
            evaluate(0);
            return failures + 1;
        } catch (std::exception const& error) {
            return failures +
                   (std::string(error.what()).find("closed under the crystal symmetry") == std::string::npos);
        }
    }
    if (points) {
        evaluate(0);
        Force force(ctx, density, potential, ks);
        auto const& forces = force.calc_forces_total(false);
        Stress stress(ctx, density, potential, ks);
        auto sigma  = stress.calc_stress_total();
        double step = 1e-5;
        r3::vector<double> direction{0.3, -0.2, 0.4};
        Geometry plus, minus;
        plus.displacement  = step * direction;
        minus.displacement = -step * direction;
        test_external_xc(gamma, mag, points, nlcc, &plus);
        test_external_xc(gamma, mag, points, nlcc, &minus);
        double projection{0};
        for (int x = 0; x < 3; x++) {
            projection += forces(x, 0) * direction[x];
        }
        check("external XC atomic force", std::abs(projection + (plus.energy - minus.energy) / (2 * step)), 2e-8);
        for (int nu : {0, 1}) {
            plus    = Geometry{};
            minus   = Geometry{};
            plus.mu = minus.mu = 0;
            plus.nu = minus.nu = nu;
            plus.strain        = step;
            minus.strain       = -step;
            test_external_xc(gamma, mag, points, nlcc, &plus);
            test_external_xc(gamma, mag, points, nlcc, &minus);
            check("external XC normal/shear stress",
                  std::abs(ctx.unit_cell().omega() * sigma(0, nu) - (plus.energy - minus.energy) / (2 * step)), 2e-8);
        }
        auto pullback                  = ctx.cb().external_xc_pullback_;
        ctx.cb().external_xc_pullback_ = [](auto const& c, auto const&, auto const&, auto&) {
            if (c.comm().rank() == 0) {
                throw std::runtime_error("test quadrature failure");
            }
        };
        bool rejected{false};
        try {
            potential.external_xc_geometry(density);
        } catch (std::exception const&) {
            rejected = true;
        }
        check("collective quadrature failure", rejected ? 0 : 1, 0);
        ctx.cb().external_xc_pullback_ = pullback;
    }
    ctx.cb().external_xc_ = [](auto const&, auto const&, auto&) { throw std::runtime_error("test callback failure"); };
    bool rejected{false};
    try {
        potential.generate(density, false, true);
    } catch (std::exception const&) {
        rejected = true;
    }
    check("collective callback failure", rejected ? 0 : 1, 0);
    return failures;
}

// A single row gives a deliberately non-invariant covector on the reconstructed fields.
// Compare the derivative of its energy with H(with probe) - H(with zero XC).
double
augmented_orbital_error(Simulation_context& ctx, K_point_set& ks, Density& density, Potential& potential)
{
    auto shift = [&](double angle) {
        for (auto it : ks.spl_num_kpoints()) {
            auto kp = ks.get<double>(it.i);
            for (int ig = 0; ig < kp->gkvec().count(); ig++) {
                int gx = kp->gkvec().gvec(gvec_index_t::local(ig))[0];
                kp->spinor_wave_functions().pw_coeffs(ig, wf::spin_index(0), wf::band_index(0)) *=
                        std::polar(1.0, angle * gx);
            }
        }
        density.generate<double>(ks, false, true, true);
        potential.generate(density, false, true);
        return potential.energy_exc(density);
    };
    auto contraction = [&]() {
        Hamiltonian0<double> h0(potential);
        double result{0};
        for (auto it : ks.spl_num_kpoints()) {
            auto kp   = ks.get<double>(it.i);
            auto& psi = kp->spinor_wave_functions();
            wf::Wave_functions<double> hpsi(kp->gkvec_sptr(), wf::num_mag_dims(ctx.num_mag_dims()), wf::num_bands(1),
                                            memory_t::host);
            h0(*kp).apply_h_s<std::complex<double>>(wf::spin_range(0), wf::band_range(0, 1), psi, &hpsi, nullptr);
            for (int ig = 0; ig < kp->gkvec().count(); ig++) {
                int gx = kp->gkvec().gvec(gvec_index_t::local(ig))[0];
                auto d = std::complex<double>(0, gx) * psi.pw_coeffs(ig, wf::spin_index(0), wf::band_index(0));
                result += 2 * kp->weight() * kp->band_occupancy(0, 0) *
                          std::real(std::conj(d) * hpsi.pw_coeffs(ig, wf::spin_index(0), wf::band_index(0)));
            }
        }
        ctx.comm().allreduce(&result, 1);
        return result;
    };
    ctx.cb().external_xc_ = [](auto const& c, auto const& in, auto& out) {
        if (c.comm().rank() == 0) {
            // An interior point of the first atom, inside the augmentation radius.
            int p            = 21;
            double w         = in.points->energy_weights[p];
            out.energy       = w * (in.rho[p] + 0.3 * in.gradient[p] + 0.7 * in.tau[p]);
            out.vrho[p]      = w;
            out.vgradient[p] = 0.3 * w;
            out.vtau[p]      = 0.7 * w;
        }
        c.comm().allreduce(&out.energy, 1);
    };
    double h = 1e-5;
    shift(0.31);
    double plus  = shift(h);
    double minus = shift(-2 * h);
    shift(h);
    double projected      = contraction();
    ctx.cb().external_xc_ = [](auto const&, auto const&, auto&) {};
    potential.generate(density, false, true);
    return std::abs((plus - minus) / (2 * h) - (projected - contraction()));
}

int
test_augmented_geometry(bool paw, bool strain, bool symmetry, bool use_gpu)
{
    double orbital_error{0}, stress_error{0};
    r3::matrix<double> reduced_stress;
    auto calculate = [&](double displacement, bool derivative, bool reduce = true, bool charge_augmentation = true,
                         device_t device = device_t::CPU) {
        auto config = R"({"parameters":{"electronic_structure_method":"pseudopotential","use_symmetry":false,
            "pw_cutoff":8.0,"gk_cutoff":2.6,"num_bands":4,"xc_functionals":[],
            "num_mag_dims":1,"fixed_mag":0.6,"smearing_width":0.01},
            "control":{"processing_unit":"CPU","verbosity":0},
            "mixer":{"type":"linear","beta":0.4,"use_hartree":false},
            "iterative_solver":{"type":"exact","min_tolerance":1e-11}})"_json;
        config["control"]["mpi_grid_dims"]   = {mpi::Communicator::world().size(), 1};
        config["parameters"]["use_symmetry"] = symmetry && reduce;
        if (device == device_t::GPU) {
            config["control"]["processing_unit"] = "GPU";
            config["iterative_solver"]["type"]   = "davidson";
        }
        if (symmetry) {
            config["parameters"]["pw_cutoff"] = 6.0;
            config["parameters"]["gk_cutoff"] = 1.9;
            if (paw) {
                config["parameters"]["num_mag_dims"] = 0;
                config["parameters"]["fixed_mag"]    = 0;
            }
        }
        Simulation_context ctx(config);
        ctx.unit_cell().set_lattice_vectors({{8, 0, 0}, {0, 9, 0}, {0, 0, 10}});
        auto& type = ctx.unit_cell().add_atom_type("He");
        type.zn(2);
        type.is_paw(paw);
        constexpr int nr = 400;
        type.set_radial_grid(radial_grid_t::lin_exp, nr, 0.001, 3, 6);
        std::vector<double> v(nr), rho(nr), orbital(nr), ae(nr), ps(nr), beta(nr), q(nr), core(nr), tau(nr), t(nr);
        std::vector<double> q2(nr), t2(nr);
        for (int ir = 0; ir < nr; ir++) {
            double r    = type.radial_grid(ir);
            v[ir]       = -2 / std::sqrt(1 + r * r);
            rho[ir]     = 4 * std::exp(-r * r) * r;
            orbital[ir] = std::exp(-r);
            ae[ir]      = r * std::exp(-r * r);
            ps[ir]      = r * std::exp(-0.8 * r * r);
            beta[ir]    = 0.2 * r * std::exp(-2 * r * r);
            q[ir]       = 0.05 * r * r * std::exp(-2 * r * r);
            core[ir]    = 0.02 * std::exp(-3 * r * r);
            tau[ir]     = 0.03 * std::exp(-3 * r * r);
            t[ir]       = 0.07 * r * r * (1 + r * r) * std::exp(-3 * r * r);
            if (symmetry) {
                ae[ir] *= r;
                ps[ir] *= r;
                beta[ir] *= 5 * r;
                q2[ir] = q[ir] * r * r;
                t2[ir] = t[ir] * r * r;
            }
        }
        type.local_potential(v);
        type.ps_total_charge_density(rho);
        type.add_ps_atomic_wf(1, angular_momentum(0), orbital);
        type.add_beta_radial_function(angular_momentum(symmetry ? 1 : 0), beta);
        if (charge_augmentation) {
            type.add_q_radial_function(0, 0, 0, q);
            if (symmetry) {
                type.add_q_radial_function(0, 0, 2, q2);
            }
        }
        matrix<double> dion({1, 1});
        dion.zero();
        type.d_mtrx_ion(dion);
        type.ps_core_charge_density(core);
        if (paw) {
            type.add_ae_paw_wf(ae);
            type.add_ps_paw_wf(ps);
            type.paw_ae_core_charge_density(core);
            type.paw_ae_core_kinetic_density(tau);
            type.paw_wf_occ({2.0});
        } else {
            type.ps_core_kinetic_density(tau);
            type.add_kinetic_augmentation(0, 0, 0, t);
            if (symmetry) {
                type.add_kinetic_augmentation(0, 0, 2, t2);
            }
        }
        ctx.unit_cell().add_atom("He", {0.2, 0.3, 0.4});
        std::array<double, 3> direction{0.7, -0.4, 0.2};
        r3::matrix<double> deformation{{0.3, 0.1, -0.07}, {0.1, -0.2, 0.06}, {-0.07, 0.06, 0.15}};
        if (symmetry) {
            direction   = {1, 0, 0};
            deformation = {{0.3, 0, 0}, {0, -0.2, 0}, {0, 0, 0.15}};
        }
        ctx.cb().external_xc_ = functional;
        {
            std::array<double, 3> lengths{8, 9, 10};
            if (strain) {
                auto lattice = ctx.unit_cell().lattice_vectors();
                lattice += dot(deformation, lattice) * displacement;
                ctx.unit_cell().set_lattice_vectors(lattice);
            } else {
                ctx.unit_cell().atom(0).set_position({0.2 + displacement * direction[0] / lengths[0],
                                                      0.3 + displacement * direction[1] / lengths[1],
                                                      0.4 + displacement * direction[2] / lengths[2]});
            }
            ctx.unit_cell().add_atom("He", symmetry ? r3::vector<double>{0.55, 0.3, 0.4}
                                                    : r3::vector<double>{0.48, 0.51, 0.59});
            auto const& lattice = ctx.unit_cell().lattice_vectors();
            auto q              = std::make_shared<xc_point_set_t>(ctx);
            // Atom-following blocks sample the full cell. Unoccupied point ranks
            // and k-point ranks must still participate in the geometry pullback.
            for (int ia = 0; ia < 2; ia++) {
                if (ctx.comm().rank() == (symmetry ? ia % ctx.comm().size() : 0)) {
                    auto r      = ctx.unit_cell().atom(ia).position();
                    auto centre = dot(lattice, r);
                    q->block_centres.push_back({centre[0], centre[1], centre[2]});
                    q->block_sizes.push_back(64);
                    for (int z = 0; z < 4; z++) {
                        for (int y = 0; y < 4; y++) {
                            for (int x = 0; x < 4; x++) {
                                std::array<double, 4> f{-0.32, -0.04, 0.04, 0.32};
                                auto offset = symmetry ? r3::vector<double>{f[x], f[y], f[z]}
                                                       : r3::vector<double>{0.037 + x / 4.0, 0.029 + y / 4.0,
                                                                            0.041 + z / 4.0};
                                auto p      = dot(lattice, r + offset);
                                q->coordinates.push_back({p[0], p[1], p[2]});
                                q->energy_weights.push_back(lattice.det() / 128);
                                q->descriptor_weights.push_back(lattice.det() / 128);
                            }
                        }
                    }
                }
            }
            ctx.cb().external_xc_points_   = q;
            ctx.cb().external_xc_geometry_ = functional;
            ctx.cb().external_xc_pullback_ = [symmetry](auto const& c, auto const& points, auto const& d,
                                                        auto& result) {
                int offset{0};
                auto inverse = r3::inverse(c.unit_cell().lattice_vectors());
                for (size_t b = 0; b < points.block_sizes.size(); b++) {
                    int ia = symmetry ? c.comm().rank() + b * c.comm().size() : b;
                    for (int x = 0; x < 3; x++) {
                        result.atoms[ia][x] += d.block_centres[b][x];
                        for (int i = 0; i < points.block_sizes[b]; i++) {
                            int p = offset + i;
                            result.atoms[ia][x] += d.coordinates[p][x];
                            r3::vector<double> relative;
                            for (int j = 0; j < 3; j++) {
                                relative[j] = points.coordinates[p][j] - points.block_centres[b][j];
                            }
                            auto fractional = dot(inverse, relative);
                            for (int j = 0; j < 3; j++) {
                                result.lattice[x + 3 * j] += d.coordinates[p][x] * fractional[j] +
                                                             (d.energy_weights[p] * points.energy_weights[p] +
                                                              d.descriptor_weights[p] * points.descriptor_weights[p]) *
                                                                     inverse(j, x);
                            }
                        }
                    }
                    offset += points.block_sizes[b];
                }
                for (auto& r : result.atoms) {
                    c.comm().allreduce(r.data(), 3);
                }
                c.comm().allreduce(result.lattice.data(), 9);
            };
        };
        ctx.initialize();
        if (!charge_augmentation) {
            validate_external_xc_context(ctx);
            RTE_THROW("incomplete augmented XC setup was accepted");
        }
        auto ks = symmetry ? K_point_set(ctx, {2, 2, 1}, {1, 1, 0}, reduce) : K_point_set(ctx);
        if (symmetry) {
            // The two independent sign flips make this more than a time-reversal pair.
            if (ks.num_kpoints() != (reduce ? 1 : 4)) {
                RTE_THROW("unexpected augmented XC k-mesh size");
            }
        } else {
            ks.add_kpoint({0.07, 0.03, 0.02}, 0.4);
            ks.add_kpoint({-0.06, 0.02, -0.04}, 0.6);
            ks.initialize();
        }
        DFT_ground_state gs(ks);
        gs.initial_state();
        if (!gs.find(1e-11, 1e-12, 1e-11, 150, false).at("converged").get<bool>()) {
            RTE_THROW("augmented XC geometry test did not converge");
        }
        double value{0};
        if ((derivative || !reduce) && strain) {
            auto sigma = gs.stress().calc_stress_total();
            if (reduce) {
                reduced_stress = sigma;
            }
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    value += ctx.unit_cell().omega() * sigma(i, j) * deformation(i, j);
                    if (!reduce) {
                        stress_error = std::max(stress_error, std::abs(reduced_stress(i, j) - sigma(i, j)));
                    }
                }
            }
        } else if (derivative) {
            auto const& f = gs.forces().calc_forces_total();
            for (int i = 0; i < 3; i++) {
                value -= f(i, 0) * direction[i];
            }
        }
        double energy = free_energy(ctx, ks, gs.density(), gs.potential());
        if (symmetry && derivative) {
            orbital_error = augmented_orbital_error(ctx, ks, gs.density(), gs.potential());
        }
        return std::array<double, 2>{energy, value};
    };
    if (symmetry && paw) {
        try {
            calculate(0, false, true, false);
        } catch (std::exception const& error) {
            if (std::string(error.what()).find("PAW point symmetry requires charge augmentation") ==
                std::string::npos) {
                throw;
            }
        }
    }
    double h    = 1e-4;
    double fd   = (calculate(h, false)[0] - calculate(-h, false)[0]) / (2 * h);
    auto centre = calculate(0, true);
    if (use_gpu && symmetry) {
        double gpu_energy = calculate(0, false, true, true, device_t::GPU)[0];
        double difference = std::abs(gpu_energy - centre[0]);
        if (mpi::Communicator::world().rank() == 0) {
            std::cout << "CPU/GPU augmented XC energy difference: " << difference << '\n';
        }
        if (!(difference < 1e-8)) {
            return 1;
        }
    }
    double error      = std::abs(fd - centre[1]);
    double mesh_error = symmetry ? std::abs(centre[0] - calculate(0, false, false)[0]) : 0;
    if (mpi::Communicator::world().rank() == 0) {
        std::cout << "Augmented XC geometry derivative error: " << error << '\n';
        if (symmetry) {
            std::cout << "Full vs irreducible energy error: " << mesh_error << '\n'
                      << "Augmented XC orbital derivative error: " << orbital_error << '\n';
            if (strain) {
                std::cout << "Full vs irreducible stress error: " << stress_error << '\n';
            }
        }
    }
    return !(error <= 2e-6 && mesh_error <= 2e-9 && orbital_error <= 6e-9 && stress_error <= 2e-9);
}

int
main(int argc, char** argv)
{
    sirius::initialize(1);
    auto cpu = [](bool gamma, int mag, bool points, bool nlcc, bool symmetry) {
        return test_external_xc(gamma, mag, points, nlcc, nullptr, symmetry);
    };
    int failures = call_test("external XC, FFT collinear", cpu, false, 1, false, false, false);
#ifdef SIRIUS_USE_PUGIXML
    failures += call_test("external XC, UPF model-core tau", test_upf_core_tau);
#endif
    failures += call_test("external XC, point Gamma", cpu, true, 0, true, false, false);
    failures += call_test("external XC, symmetry-closed PW points", cpu, false, 0, true, false, true);
    failures += call_test("external XC, point collinear with NLCC", cpu, false, 1, true, true, false);
    failures += call_test("external XC, spinor points with SOC", cpu, false, 3, true, false, false);
    auto spinor_mesh = [](bool soc) {
        Spinor_mesh reference{soc, {}};
        return test_external_xc(false, 3, true, false, nullptr, false, device_t::CPU, nullptr, &reference) ||
               test_external_xc(false, 3, true, false, nullptr, true, device_t::CPU, nullptr, &reference);
    };
    failures += call_test("external XC, spinor symmetry", spinor_mesh, false);
    failures += call_test("external XC, spinor symmetry with SOC", spinor_mesh, true);
    int use_gpu = acc::num_devices() > 0;
    mpi::Communicator::world().allreduce<int, mpi::op_t::min>(&use_gpu, 1);
    failures += call_test("PAW external XC forces", test_augmented_geometry, true, false, false, use_gpu != 0);
    failures += call_test("ultrasoft external XC stress", test_augmented_geometry, false, true, false, use_gpu != 0);
    failures += call_test("PAW external XC symmetry", test_augmented_geometry, true, false, true, use_gpu != 0);
    failures += call_test("ultrasoft external XC symmetry", test_augmented_geometry, false, true, true, use_gpu != 0);
    if (use_gpu) {
        for (int mag : {0, 1}) {
            Orbital_result cpu_result, gpu_result;
            failures += test_external_xc(!mag, mag, true, false, nullptr, false, device_t::CPU, &cpu_result);
            failures += test_external_xc(!mag, mag, true, false, nullptr, false, device_t::GPU, &gpu_result);
            double diff =
                    cpu_result.hpsi.size() == gpu_result.hpsi.size() ? 0 : std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < std::min(cpu_result.hpsi.size(), gpu_result.hpsi.size()); ++i) {
                double d = std::abs(cpu_result.hpsi[i] - gpu_result.hpsi[i]);
                diff     = std::isfinite(d) ? std::max(diff, d) : std::numeric_limits<double>::infinity();
            }
            mpi::Communicator::world().allreduce<double, mpi::op_t::max>(&diff, 1);
            double de = std::abs(cpu_result.energy - gpu_result.energy);
            if (mpi::Communicator::world().rank() == 0) {
                std::cout << "CPU/GPU point XC energy and Hamiltonian differences: " << de << ", " << diff << '\n';
            }
            failures += !(de < 2e-10 && diff < 2e-10 && std::abs(cpu_result.scf_energy - gpu_result.scf_energy) < 1e-8);
        }
    }
    sirius::finalize();
    return std::min(failures, 1);
}
