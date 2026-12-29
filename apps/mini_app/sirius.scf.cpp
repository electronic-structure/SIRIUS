/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <core/sirius_version.hpp>
#include <sirius_init.hpp>
#include <cfenv>
#include "core/profiler.hpp"
#include "core/json.hpp"
#include "dft/lattice_relaxation.hpp"
#include "hamiltonian/diagonalize.hpp"
#include "k_point/get_wave_function_value.hpp"

using namespace sirius;
using json   = nlohmann::json;
namespace fs = std::filesystem;

const std::string aiida_output_file = "output_aiida.json";

struct task_t
{
    static const int ground_state_new         = 0;
    static const int ground_state_restart     = 1;
    static const int k_point_path             = 2;
    static const int eos                      = 3;
    static const int read_config              = 4;
    static const int ground_state_new_relax   = 5;
    static const int ground_state_new_vcrelax = 6;
    static const int fixed_mag                = 7;
    static const int plot_wf                  = 8;
    static const int molecular_dynamics       = 9;
};

void
json_output_common(json& dict__)
{
    dict__["git_hash"]         = sirius::git_hash();
    dict__["comm_world_size"]  = mpi::Communicator::world().size();
    dict__["threads_per_rank"] = omp_get_max_threads();
}

void
rewrite_relative_paths(json& dict__, fs::path const& working_directory = fs::current_path())
{
    // the json.unit_cell.atom_files[] dict might contain relative paths,
    // which should be relative to the json file. So better make them
    // absolute such that the simulation context does not have to be
    // aware of paths.
    if (!dict__.count("unit_cell")) {
        return;
    }

    auto& section = dict__["unit_cell"];

    if (!section.count("atom_files")) {
        return;
    }

    auto& atom_files = section["atom_files"];

    for (auto& label : atom_files.items()) {
        label.value() = working_directory / std::string(label.value());
    }
}

auto
preprocess_json_input(std::string fname__)
{
    if (fname__.find("{") == std::string::npos) {
        // If it's a file, set the working directory to that file.
        auto json = read_json_from_file(fname__);
        rewrite_relative_paths(json, fs::path{fname__}.parent_path());
        return json;
    } else {
        // Raw JSON input
        auto json = read_json_from_string(fname__);
        rewrite_relative_paths(json);
        return json;
    }
}

struct Task_input
{
    cmd_args const& args;
    fs::path file{};
    int verbosity{0};

    auto
    create_context() const
    {
        auto fname = file.string();
        auto ctx   = isHDF5(fname) ? std::make_unique<Simulation_context>(fname)
                                   : std::make_unique<Simulation_context>(preprocess_json_input(fname));

        auto& inp = ctx->cfg().parameters();
        if (inp.gamma_point() && !(inp.ngridk()[0] * inp.ngridk()[1] * inp.ngridk()[2] == 1)) {
            RTE_THROW("this is not a Gamma-point calculation")
        }

        ctx->import(args);
        return ctx;
    }

    void
    initialize_context(Simulation_context& ctx)
    {
        ctx.initialize();
        verbosity = ctx.verbosity();
    }
};

void
compare_with_reference(Simulation_context& ctx, json const& result, std::string const& ref_file)
{
    json dict_ref;
    std::ifstream(ref_file) >> dict_ref;

    double e1 = result["energy"]["total"].get<double>();
    double e2 = dict_ref["ground_state"]["energy"]["total"].get<double>();

    if (std::abs(e1 - e2) > 1e-5) {
        std::cout << "total energy is different: " << e1 << " computed vs. " << e2 << " reference" << std::endl;
        ctx.comm().abort(1);
    }
    if (result.count("magnetisation") && dict_ref["ground_state"].count("magnetisation")) {
        double max_diff{0};
        auto t1 = result["magnetisation"]["total"].get<std::vector<double>>();
        auto t2 = dict_ref["ground_state"]["magnetisation"]["total"].get<std::vector<double>>();
        for (int x : {0, 1, 2}) {
            max_diff = std::max(max_diff, std::abs(t1[x] - t2[x]));
        }
        auto v1 = result["magnetisation"]["atoms"].get<std::vector<std::vector<double>>>();
        auto v2 = dict_ref["ground_state"]["magnetisation"]["atoms"].get<std::vector<std::vector<double>>>();
        if (v1.size() != v2.size()) {
            std::cout << "length of atomic magnetisations is different" << std::endl;
            ctx.comm().abort(4);
        }
        for (size_t i = 0; i < v1.size(); i++) {
            for (int x : {0, 1, 2}) {
                max_diff = std::max(max_diff, std::abs(v1[i][x] - v2[i][x]));
            }
        }
        if (max_diff > 1e-4) {
            std::cout << "magnetisations is different!" << std::endl;
            ctx.comm().abort(5);
        }
    }
    if (result.count("md_steps") && dict_ref["ground_state"].count("md_steps")) {
        auto& s1 = result["md_steps"];
        auto& s2 = dict_ref["ground_state"]["md_steps"];
        bool ok  = (s1.size() == s2.size());
        for (size_t i = 0; ok && i < s1.size(); i++) {
            /* a worse initial guess does not change the converged result, therefore the first residual of the density
             * is also checked; it can be smaller than the reference value */
            ok = std::abs(s1[i]["energy"].get<double>() - s2[i]["energy"].get<double>()) < 1e-5 &&
                 s1[i]["initial_rms"].get<double>() < 1.5 * s2[i]["initial_rms"].get<double>();
        }
        if (!ok) {
            std::cout << "MD steps are different!" << std::endl;
            std::cout << "  reference: " << s2 << "\n";
            std::cout << "  computed: " << s1 << "\n";
            ctx.comm().abort(6);
        }
    }
    if (result.count("stress") && dict_ref["ground_state"].count("stress")) {
        double diff{0};
        auto s1 = result["stress"].get<std::vector<std::vector<double>>>();
        auto s2 = dict_ref["ground_state"]["stress"].get<std::vector<std::vector<double>>>();
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                diff += std::abs(s1[i][j] - s2[i][j]);
            }
        }
        if (diff > 1e-5) {
            std::cout << "total stress is different!" << std::endl;
            std::cout << "  reference: " << dict_ref["ground_state"]["stress"] << "\n";
            std::cout << "  computed: " << result["stress"] << "\n";
            ctx.comm().abort(2);
        }
    }
    if (result.count("forces") && dict_ref["ground_state"].count("forces")) {
        double diff{0};
        auto s1 = result["forces"].get<std::vector<std::vector<double>>>();
        auto s2 = dict_ref["ground_state"]["forces"].get<std::vector<std::vector<double>>>();
        for (int i = 0; i < ctx.unit_cell().num_atoms(); i++) {
            for (int j = 0; j < 3; j++) {
                diff += std::abs(s1[i][j] - s2[i][j]);
            }
        }
        if (diff > 1e-6) {
            std::cout << "total force is different!" << std::endl;
            std::cout << "  reference: " << dict_ref["ground_state"]["forces"] << "\n";
            std::cout << "  computed: " << result["forces"] << "\n";
            ctx.comm().abort(3);
        }
    }
}

auto
get_stress(DFT_ground_state& dft)
{
    std::vector<std::vector<double>> result(3, std::vector<double>(3));
    auto st = dft.stress().stress_total();
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            result[i][j] = st(j, i);
        }
    }
    return result;
}

auto
get_forces(DFT_ground_state& dft)
{
    std::vector<std::vector<double>> result(dft.ctx().unit_cell().num_atoms(), std::vector<double>(3));
    auto& ft = dft.forces().forces_total();
    for (int i = 0; i < dft.ctx().unit_cell().num_atoms(); i++) {
        for (int j = 0; j < 3; j++) {
            result[i][j] = ft(j, i);
        }
    }
    return result;
}

/// Run different flavours of the ground state.
auto
ground_state(Simulation_context& ctx, int task_id, cmd_args const& args, int write_output)
{
    print_memory_usage(ctx.out(), FILE_LINE);

    if (ctx.verbosity() >= 2) {
        switch (task_id) {
            case task_t::ground_state_new: {
                ctx.out() << "+----------------------+" << std::endl
                          << "| new SCF ground state |" << std::endl
                          << "+----------------------+" << std::endl;
                break;
            }
            case task_t::ground_state_restart: {
                ctx.out() << "+--------------------------+" << std::endl
                          << "| restart SCF ground state |" << std::endl
                          << "+--------------------------+" << std::endl;
                break;
            }
            case task_t::ground_state_new_relax: {
                ctx.out() << "+---------------------------------------------+" << std::endl
                          << "| new SCF ground state with atomic relaxation |" << std::endl
                          << "+---------------------------------------------+" << std::endl;
                break;
            }
            case task_t::ground_state_new_vcrelax: {
                ctx.out() << "+---------------------------------------------------------+" << std::endl
                          << "| new SCF ground state with atomic and lattice relaxation |" << std::endl
                          << "+---------------------------------------------------------+" << std::endl;
                break;
            }
            case task_t::molecular_dynamics: {
                ctx.out() << "+--------------------+" << std::endl
                          << "| molecular dynamics |" << std::endl
                          << "+--------------------+" << std::endl;
                break;
            }
            default: {
                break;
            }
        }
    }

    auto& inp = ctx.cfg().parameters();

    std::string ref_file = args.value<std::string>("test_against", "");
    /* don't write output if we compare against the reference calculation */
    bool write_state = (ref_file.size() == 0);

    bool const reduce_kp = ctx.use_symmetry() && ctx.cfg().parameters().use_ibz();
    K_point_set kset(ctx, ctx.cfg().parameters().ngridk(), ctx.cfg().parameters().shiftk(), reduce_kp);

    DFT_ground_state dft(kset);

    print_memory_usage(ctx.out(), FILE_LINE);

    auto& potential = dft.potential();
    auto& density   = dft.density();

    /* in case of restart, read density from file */
    if (task_id == task_t::ground_state_restart) {
        auto fname = args.value<fs::path>("input", storage_file_name);
        if (!isHDF5(fname)) {
            fname = storage_file_name;
        }
        if (!file_exists(fname)) {
            RTE_THROW("storage file is not found");
        }
        density.load(fname);
        density.generate_paw_density();
        potential.generate(density, ctx.use_symmetry(), true);
        if (!ctx.full_potential()) {
            Hamiltonian0<double> H0(potential);
            initialize_subspace(kset, H0);
        }
    } else {
        dft.initial_state();
    }

    json result;

    Lattice_relaxation lr(dft);

    switch (task_id) {
        case task_t::ground_state_new:
        case task_t::ground_state_restart: {
            /* launch the calculation */
            result = dft.find(inp.density_tol(), inp.energy_tol(), ctx.cfg().iterative_solver().energy_tolerance(),
                              inp.num_dft_iter(), write_state);

            /* compute stress tensor */
            if (ctx.cfg().control().print_stress() && !ctx.full_potential()) {
                dft.stress().calc_stress_total();
                auto out = dft.ctx().out(0, __func__);
                dft.stress().print_info(out, dft.ctx().verbosity());
                result["stress"] = get_stress(dft);
            }
            /* compute forces */
            if (ctx.cfg().control().print_forces()) {
                dft.forces().calc_forces_total();
                auto out = dft.ctx().out(0, __func__);
                dft.forces().print_info(out, dft.ctx().verbosity());
                result["forces"] = get_forces(dft);
            }
            break;
        }
        case task_t::ground_state_new_relax: {
            result = lr.find(ctx.cfg().vcsqnm().num_steps(), ctx.cfg().vcsqnm().forces_tol());
            break;
        }
        case task_t::ground_state_new_vcrelax: {
            result = lr.find(ctx.cfg().vcsqnm().num_steps(), ctx.cfg().vcsqnm().forces_tol(),
                             ctx.cfg().vcsqnm().stress_tol());
            break;
        }
        case task_t::molecular_dynamics: {
            auto extrapolate = args.value<std::string>("extrapolate", "wf+rho");
            std::unique_ptr<md::MDExtrapolation> extrapolation;
            if (extrapolate == "wf" || extrapolate == "rho" || extrapolate == "wf+rho") {
                extrapolation = std::make_unique<md::LinearWfcExtrapolation>(extrapolate != "rho", extrapolate != "wf");
            } else if (extrapolate != "none") {
                RTE_THROW("wrong type of extrapolation: " + extrapolate);
            }
            result           = lr.md(args.value<int>("num_md_steps", 5), args.value<double>("dt2_over_m", 0.01),
                                     extrapolation.get());
            result["forces"] = get_forces(dft);
            break;
        }
        default: {
            RTE_OUT(ctx.out()) << "task " << task_id << " is not handeled" << std::endl;
            break;
        }
    }

    if (write_state && write_output) {
        json dict;
        json_output_common(dict);

        dict["task"]                                   = task_id;
        dict["context"]                                = ctx.serialize();
        dict["ground_state"]                           = result;
        dict["counters"]                               = json::object();
        dict["counters"]["local_operator_num_applied"] = ctx.num_loc_op_applied();
        dict["counters"]["band_evp_work_count"]        = ctx.evp_work_count();

        if (ctx.comm().rank() == 0) {
            std::string output_file = args.value<std::string>("output", std::string("output_") + ctx.start_time_tag() +
                                                                                std::string(".json"));
            write_json_to_file(dict, output_file);
        }

        // if (args.exist("aiida_output")) {
        //     json dict;
        //     json_output_common(dict);
        //     dict["task"] = static_cast<int>(task);
        //     if (result >= 0) {
        //         dict["task_status"] = "converged";
        //         dict["num_scf_iterations"] =  result;
        //     } else {
        //         dict["task_status"] = "unconverged";
        //     }
        //     dict["volume"] = ctx.unit_cell().omega() * std::pow(bohr_radius, 3);
        //     dict["volume_units"] = "angstrom^3";
        //     dict["energy"] = dft.total_energy() * ha2ev;
        //     dict["energy_units"] = "eV";
        //     if (ctx.comm().rank() == 0) {
        //         std::ofstream ofs(aiida_output_file, std::ofstream::out | std::ofstream::trunc);
        //         ofs << dict.dump(4);
        //     }
        // }
    }

    if (ctx.cfg().control().verification() >= 1) {
        dft.check_scf_density();
    }

    auto repeat_update = args.value<int>("repeat_update", 0);
    if (repeat_update) {
        auto lv = ctx.unit_cell().lattice_vectors();
        auto a  = std::pow(ctx.unit_cell().omega(), 1.0 / 3);
        for (int i = 0; i < repeat_update; i++) {
            double t = static_cast<double>(i) / repeat_update;
            auto lv1 = lv;
            for (int x : {0, 1, 2}) {
                lv1(x, 0) = lv(x, 0) + 0.15 * a * std::sin(t * twopi);
                lv1(x, 1) = lv(x, 1) + 0.15 * a * std::cos(t * twopi);
            }
            ctx.unit_cell().set_lattice_vectors(lv1);
            dft.update();
            auto r1 = dft.find(inp.density_tol(), inp.energy_tol(), ctx.cfg().iterative_solver().energy_tolerance(),
                               inp.num_dft_iter(), write_state);
            if (ctx.cfg().control().print_stress() && !ctx.full_potential()) {
                dft.stress().calc_stress_total();
                r1["stress"] = get_stress(dft);
            }
            if (ctx.cfg().control().print_forces()) {
                dft.forces().calc_forces_total();
                r1["forces"] = get_forces(dft);
            }
        }
    }

    if (ref_file.size() != 0) {
        compare_with_reference(ctx, result, ref_file);
    }

    /* wait for all */
    ctx.comm().barrier();

    return result;
}

/// Total energy as a function of volume.
void
run_eos_task(Task_input& input)
{
    auto vs0            = input.args.value<double>("volume_scale0", 0.94);
    auto vs1            = input.args.value<double>("volume_scale1", 1.06);
    auto s0             = std::pow(vs0, 1.0 / 3);
    auto s1             = std::pow(vs1, 1.0 / 3);
    auto num_eos_points = input.args.value<int>("num_eos_points", 7);

    int write_output{0};

    json dict;
    json_output_common(dict);
    dict["result"] = {};

    std::vector<double> volume;
    std::vector<double> energy;
    for (int i = 0; i < num_eos_points; i++) {
        double vs = vs0 + i * (vs1 - vs0) / (num_eos_points - 1);
        double s  = std::pow(vs, 1.0 / 3);
        auto ctx  = input.create_context();
        /* scale lattice vectors */
        auto lv = ctx->unit_cell().lattice_vectors() * s;
        ctx->unit_cell().set_lattice_vectors(lv);
        input.initialize_context(*ctx);
        ctx->out() << "EOS step : " << i << ", lattice scale : " << s << std::endl
                   << "lattice scale range : " << s0 << " " << s1 << std::endl
                   << "volume scale range  : " << vs0 << " " << vs1 << std::endl;
        auto e = ground_state(*ctx, task_t::ground_state_new, input.args, write_output);
        dict["result"] += e;
        volume.push_back(ctx->unit_cell().omega());
        energy.push_back(e["energy"]["free"].get<double>());
    }
    if (mpi::Communicator::world().rank() == 0) {
        if (input.verbosity >= 1) {
            std::cout << "final result:" << std::endl;
            for (int i = 0; i < num_eos_points; i++) {
                std::cout << "volume: " << volume[i] << ", energy: " << energy[i] << std::endl;
            }
        }
        dict["volume"] = volume;
        dict["energy"] = energy;
        write_json_to_file(dict, "output_eos.json");
    }
}

/// Total energy as a function of fixed magnetizaion.
void
run_fixed_mag_task(Task_input& input)
{
    auto num_eos_points = input.args.value<int>("num_eos_points", 7);

    int write_output{0};

    json dict;
    json_output_common(dict);
    dict["result"] = {};

    std::vector<double> fixed_mag;
    std::vector<double> energy;
    for (int i = 0; i < num_eos_points; i++) {
        double scale = static_cast<double>(i) / (num_eos_points - 1);
        auto ctx     = input.create_context();
        auto mag     = (i == 0) ? 1e-8 : ctx->cfg().parameters().fixed_mag() * scale;
        ctx->cfg().parameters().fixed_mag(mag);
        input.initialize_context(*ctx);
        ctx->out() << "EOS step : " << i << ", fixed magnetic moment : " << mag << std::endl;
        auto e = ground_state(*ctx, task_t::ground_state_new, input.args, write_output);
        dict["result"] += e;
        fixed_mag.push_back(mag);
        energy.push_back(e["energy"]["free"].get<double>());
    }
    if (mpi::Communicator::world().rank() == 0) {
        if (input.verbosity >= 1) {
            std::cout << "final result:" << std::endl;
            for (int i = 0; i < num_eos_points; i++) {
                std::cout << "magnetisation: " << fixed_mag[i] << ", energy: " << energy[i] << std::endl;
            }
        }
        dict["fixed_mag"] = fixed_mag;
        dict["energy"]    = energy;
        write_json_to_file(dict, "output_eos.json");
    }
}

void
run_k_point_path_task(Task_input& input)
{
    auto ctx = input.create_context();
    ctx->cfg().iterative_solver().energy_tolerance(1e-12);
    ctx->gamma_point(false);
    input.initialize_context(*ctx);

    Potential potential(*ctx);

    Density density(*ctx);

    K_point_set ks(*ctx);

    json inp;
    std::ifstream(input.file) >> inp;

    /* list of pairs (label, k-point vector) */
    std::vector<std::pair<std::string, std::vector<double>>> vertex;

    auto labels = inp["kpoints_path"].get<std::vector<std::string>>();
    for (auto e : labels) {
        auto v = inp["kpoints_rel"][e].get<std::vector<double>>();
        vertex.push_back({e, v});
    }

    std::vector<double> x_axis;
    std::vector<std::pair<double, std::string>> x_ticks;

    /* first point */
    x_axis.push_back(0);
    x_ticks.push_back({0, vertex[0].first});
    ks.add_kpoint(&vertex[0].second[0], 1.0);

    double t{0};
    for (size_t i = 0; i < vertex.size() - 1; i++) {
        r3::vector<double> v0      = r3::vector<double>(vertex[i].second);
        r3::vector<double> v1      = r3::vector<double>(vertex[i + 1].second);
        r3::vector<double> dv      = v1 - v0;
        r3::vector<double> dv_cart = dot(ctx->unit_cell().reciprocal_lattice_vectors(), dv);
        int np                     = std::max(10, static_cast<int>(30 * dv_cart.length()));
        for (int j = 1; j <= np; j++) {
            r3::vector<double> v = v0 + dv * static_cast<double>(j) / np;
            ks.add_kpoint(&v[0], 1.0);
            t += dv_cart.length() / np;
            x_axis.push_back(t);
        }
        x_ticks.push_back({t, vertex[i + 1].first});
    }

    ks.initialize();

    density.load(storage_file_name);
    potential.generate(density, ctx->use_symmetry(), true);
    Hamiltonian0<double> H0(potential, potential.create_lapw_basis());
    if (!ctx->full_potential()) {
        initialize_subspace(ks, H0);
        if (ctx->hubbard_correction()) {
            RTE_THROW("fix me");
            // potential.U().compute_occupation_matrix(ks); // TODO: this is wrong; U matrix should come form the
            // saved file potential.U().calculate_hubbard_potential_and_energy(potential.U().occupation_matrix());
        }
    }
    sirius::diagonalize<double, double>(H0, ks, ctx->cfg().iterative_solver().energy_tolerance(),
                                        ctx->cfg().iterative_solver().num_steps());

    ks.sync_band<double, sync_band_t::energy>();
    if (mpi::Communicator::world().rank() == 0) {
        json dict;
        dict["header"]                 = {};
        dict["header"]["x_axis"]       = x_axis;
        dict["header"]["x_ticks"]      = std::vector<json>();
        dict["header"]["num_bands"]    = ctx->num_bands();
        dict["header"]["num_mag_dims"] = ctx->num_mag_dims();
        for (auto& e : x_ticks) {
            json j;
            j["x"]     = e.first;
            j["label"] = e.second;
            dict["header"]["x_ticks"].push_back(j);
        }
        dict["bands"] = std::vector<json>();

        for (int ik = 0; ik < ks.num_kpoints(); ik++) {
            json bnd_k;
            bnd_k["kpoint"] = std::vector<double>(3, 0);
            for (int x = 0; x < 3; x++) {
                bnd_k["kpoint"][x] = ks.get<double>(ik)->vk()[x];
            }
            std::vector<double> bnd_e;

            for (int ispn = 0; ispn < ctx->num_spinors(); ispn++) {
                for (int j = 0; j < ctx->num_bands(); j++) {
                    bnd_e.push_back(ks.get<double>(ik)->band_energy(j, ispn));
                }
            }
            // ks.get_band_energies(ik, bnd_e.data());
            bnd_k["values"] = bnd_e;
            dict["bands"].push_back(bnd_k);
        }
        write_json_to_file(dict, "bands.json");
    }
}

void
run_gs_task(Task_input& input, int task_id)
{
    auto ctx = input.create_context();
    input.initialize_context(*ctx);
    int write_output{1};
    ground_state(*ctx, task_id, input.args, write_output);
}

void
run_plot_wf_task(Task_input& input)
{
    auto ctx = input.create_context();
    input.initialize_context(*ctx);

    /* create Potential instance */
    Potential potential(*ctx);

    /* create density instance */
    Density density(*ctx);

    /* load density */
    density.load(storage_file_name);
    potential.generate(density, ctx->use_symmetry(), true);

    auto lapw_basis = potential.create_lapw_basis();
    /* we need to create Hamiltonian to recompute radial functions */
    Hamiltonian0<double> H0(potential, lapw_basis);

    bool const reduce_kp = ctx->use_symmetry() && ctx->cfg().parameters().use_ibz();
    K_point_set kset(*ctx, ctx->cfg().parameters().ngridk(), ctx->cfg().parameters().shiftk(), reduce_kp);
    kset.load(storage_file_name);

    nlohmann::json dict;
    std::vector<double> t;
    std::vector<double> val_abs;
    std::vector<double> val_re;
    std::vector<double> val_im;
    for (int i = 0; i < 200; i++) {
        double x              = i / 199.0;
        r3::vector<double> rc = x * (ctx->unit_cell().lattice_vector(0) + ctx->unit_cell().lattice_vector(1) +
                                     ctx->unit_cell().lattice_vector(2));
        auto val = get_wave_function_value(*kset.get<double>(0), kset.get<double>(0)->spinor_wave_functions(), rc,
                                           wf::band_index(0), wf::spin_index(0), *lapw_basis);

        t.push_back(rc.length());
        val_abs.push_back(std::abs(val));
        val_re.push_back(std::real(val));
        val_im.push_back(std::imag(val));
    }
    dict["t"]       = t;
    dict["val_abs"] = val_abs;
    dict["val_re"]  = val_re;
    dict["val_im"]  = val_im;
    write_json_to_file(dict, "psi_r_v2.json");
}

/// Run a task selected on the command line.
void
run_tasks(Task_input& input)
{
    /* get the task id */
    int task_id = input.args.value<int>("task", 0);

    input.file = input.args.value<fs::path>("input", "sirius.json");
    if (fs::is_directory(input.file)) {
        input.file /= "sirius.json";
    }
    if (!fs::exists(input.file)) {
        if (mpi::Communicator::world().rank() == 0) {
            std::cout << "input file does not exist" << std::endl;
        }
        return;
    }

    switch (task_id) {
        case task_t::ground_state_new:
        case task_t::ground_state_restart:
        case task_t::ground_state_new_relax:
        case task_t::ground_state_new_vcrelax:
        case task_t::molecular_dynamics: {
            run_gs_task(input, task_id);
            break;
        }
        case task_t::eos: {
            run_eos_task(input);
            break;
        }
        case task_t::fixed_mag: {
            run_fixed_mag_task(input);
            break;
        }
        case task_t::k_point_path: {
            run_k_point_path_task(input);
            break;
        }
        case task_t::plot_wf: {
            run_plot_wf_task(input);
            break;
        }
    }
}

int
main(int argn, char** argv)
{
    std::feclearexcept(FE_ALL_EXCEPT);
    cmd_args args(argn, argv,
                  {{"input=", "{string} input file name"},
                   {"output=", "{string} output file name"},
                   {"task=", "{int} task id"},
                   {"aiida_output", "write output for AiiDA"},
                   {"test_against=", "{string} json file with reference values"},
                   {"num_md_steps=", "{int} number of molecular dynamics steps"},
                   {"dt2_over_m=", "{double} square of the time step divided by the mass of the atoms (a.u.)"},
                   {"extrapolate=", "{string} initial guess of the MD steps: none, wf, rho or wf+rho"},
                   {"repeat_update=", "{int} number of times to repeat update()"},
                   {"fpe", "enable check of floating-point exceptions using GNUC library"},
                   {"control.processing_unit=", ""},
                   {"control.verbosity=", ""},
                   {"control.verification=", ""},
                   {"control.mpi_grid_dims=", ""},
                   {"control.std_evp_solver_name=", ""},
                   {"control.gen_evp_solver_name=", ""},
                   {"control.fft_mode=", ""},
                   {"control.memory_usage=", ""},
                   {"parameters.ngridk=", ""},
                   {"parameters.gamma_point=", ""},
                   {"parameters.pw_cutoff=", ""},
                   {"parameters.gk_cutoff=", ""},
                   {"iterative_solver.orthogonalize=", ""},
                   {"iterative_solver.early_restart=",
                    "{double} value between 0 and 1 to control the early restart ratio in Davidson"},
                   {"iterative_solver.energy_tolerance=", "{double} starting tolerance of iterative solver"},
                   {"iterative_solver.num_steps=", "{int} number of steps in iterative solver"},
                   {"mixer.type=", "{string} mixer name (anderson, anderson_stable, broyden2, linear)"},
                   {"mixer.beta=", "{double} mixing parameter"},
                   {"volume_scale0=", "{double} starting volume scale for EOS calculation"},
                   {"volume_scale1=", "{double} final volume scale for EOS calculation"},
                   {"num_eos_points=", "{int} number of EOS points"}});

#if defined(_GNU_SOURCE)
    if (args.exist("fpe")) {
        feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW);
    }
#endif

    sirius::initialize(1);

    int my_rank = mpi::Communicator::world().rank();

    bool exception_thrown{false};
    Task_input input{args};
    try {
        run_tasks(input);
    } catch (std::exception const& e) {
        std::cout << e.what() << std::endl;
        exception_thrown = true;
    } catch (...) {
        std::cout << "unknown exception" << std::endl;
        exception_thrown = true;
    }

    if (exception_thrown) {
        mpi::Communicator::world().abort(-1);
    }

    sirius::finalize(true /* MPI finalize */, false /* device reset */);

    if (my_rank == 0) {
        auto timing_result = global_rtgraph_timer.process().flatten(1).sort_nodes();
        if (input.verbosity == 1 && !timing_result.get_timings("sirius").empty()) {
            std::stringstream out;
            out << "Timing summary (inclusive)" << std::endl
                << hbar(64, '-') << std::endl
                << std::left << std::setw(28) << "Routine" << std::right << std::setw(8) << "Calls" << std::setw(14)
                << "Total (s)" << std::setw(14) << "Average (s)" << std::endl
                << hbar(64, '-') << std::endl;
            const char* timers[][2] = {{"SIRIUS", "sirius"},
                                       {"Initialization", "sirius::Simulation_context::initialize"},
                                       {"Initial state", "sirius::DFT_ground_state::initial_state"},
                                       {"SCF", "sirius::DFT_ground_state::scf_loop"},
                                       {"Diagonalization", "sirius::diagonalize"},
                                       {"Density generation", "sirius::Density::generate"},
                                       {"Density mixing", "sirius::Density::mix"},
                                       {"Potential generation", "sirius::Potential::generate"}};
            for (auto const& timer : timers) {
                auto times = timing_result.get_timings(timer[1]);
                if (times.empty()) {
                    continue;
                }
                double total{0};
                for (double time : times) {
                    total += time;
                }
                out << std::left << std::setw(28) << timer[0] << std::right << std::setw(8) << times.size()
                    << std::fixed << std::setprecision(6) << std::setw(14) << total << std::setw(14)
                    << total / times.size() << std::endl;
            }
            out << hbar(64, '-') << std::endl;
            std::cout << out.str();
        } else if (input.verbosity >= 2) {
            std::cout << timing_result.print({rt_graph::Stat::Count, rt_graph::Stat::Total, rt_graph::Stat::Percentage,
                                              rt_graph::Stat::SelfPercentage, rt_graph::Stat::Median,
                                              rt_graph::Stat::Min, rt_graph::Stat::Max});
        }
        std::ofstream ofs("timers.json", std::ofstream::out | std::ofstream::trunc);
        ofs << timing_result.json();
    }
    if (std::fetestexcept(FE_DIVBYZERO)) {
        std::cout << "FE_DIVBYZERO exception\n";
    }
    if (std::fetestexcept(FE_INVALID)) {
        std::cout << "FE_INVALID exception\n";
    }
    if (std::fetestexcept(FE_UNDERFLOW)) {
        std::cout << "FE_UNDERFLOW exception\n";
    }
    if (std::fetestexcept(FE_OVERFLOW)) {
        std::cout << "FE_OVERFLOW exception\n";
    }

    return exception_thrown ? -1 : 0;
}
