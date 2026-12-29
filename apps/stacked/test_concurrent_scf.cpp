/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file test_concurrent_scf.cpp
 *
 *  \brief Several independent ground states in one process, one thread per crystal.
 *
 *  Each input is first computed alone and then together with all the others in different threads. The results must be
 *  identical to the last bit. Best run also with the thread sanitizer.
 */

#include <atomic>
#include <filesystem>
#include <thread>
#include "core/cmd_args.hpp"
#include "core/json.hpp"
#include "core/omp.hpp"
#include "core/power.hpp"
#include "core/profiler.hpp"
#include "core/string_tools.hpp"
#include "dft/dft_ground_state.hpp"
#include "sirius_init.hpp"

using namespace sirius;

struct result_t
{
    double etot{0};
    double forces{0};
    double stress{0};
    std::string error;
};

static result_t
run_scf(std::string const& fname__, int num_dft_iter__)
{
    result_t r;
    try {
        auto dict = read_json_from_file(fname__);
        auto path = std::filesystem::path(fname__).parent_path();
        for (auto& e : dict["unit_cell"]["atom_files"].items()) {
            e.value() = (path / e.value().get<std::string>()).string();
        }
        dict["control"]["verbosity"]       = 0;
        dict["control"]["processing_unit"] = "cpu";

        auto comm = mpi::Communicator::self().duplicate();
        Simulation_context ctx(dict, comm);
        ctx.initialize();
        auto& p = ctx.cfg().parameters();
        K_point_set kset(ctx, p.ngridk(), p.shiftk(), ctx.use_symmetry() && p.use_ibz());
        DFT_ground_state dft(kset);
        dft.initial_state();
        dft.find(p.density_tol(), p.energy_tol(), ctx.cfg().iterative_solver().energy_tolerance(),
                 num_dft_iter__ > 0 ? num_dft_iter__ : p.num_dft_iter(), false);
        r.etot = dft.total_energy();
        if (!ctx.full_potential() && !ctx.so_correction()) {
            auto& f = dft.forces().calc_forces_total();
            for (int ia = 0; ia < ctx.unit_cell().num_atoms(); ia++) {
                for (int x : {0, 1, 2}) {
                    r.forces += std::abs(f(x, ia));
                }
            }
            auto s = dft.stress().calc_stress_total();
            for (int x : {0, 1, 2}) {
                r.stress += std::abs(s(x, x));
            }
        }
    } catch (std::exception const& e) {
        r.error = e.what();
    }
    return r;
}

int
main(int argn, char** argv)
{
    cmd_args args(argn, argv,
                  {{"input=", "{string} comma separated list of input files"},
                   {"num_threads=", "{int} number of threads"},
                   {"num_dft_iter=", "{int} number of SCF steps"},
                   {"skip_alone", "do not compute the reference values"}});
    auto input       = split(args.value<std::string>("input"), ',');
    int num_threads  = args.value<int>("num_threads", 4);
    int num_dft_iter = args.value<int>("num_dft_iter", 0);

    omp_set_num_threads(1);
    sirius::initialize(1);

    std::vector<result_t> alone(input.size());
    std::vector<result_t> together(input.size());

    if (!args.exist("skip_alone")) {
        for (size_t i = 0; i < input.size(); i++) {
            alone[i] = run_scf(input[i], num_dft_iter);
        }
    }

    std::atomic<int> next{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < num_threads; t++) {
        threads.emplace_back([&]() {
            omp_set_num_threads(1);
            rt_graph::Timer timer(1000);
            thread_rtgraph_timer()    = &timer;
            power::Profile::enabled() = false;
            for (size_t i = next++; i < input.size(); i = next++) {
                together[i] = run_scf(input[i], num_dft_iter);
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }

    int num_err{0};
    for (size_t i = 0; i < input.size(); i++) {
        auto const& a = alone[i];
        auto const& b = together[i];
        bool ok       = args.exist("skip_alone") ||
                        (a.etot == b.etot && a.forces == b.forces && a.stress == b.stress && a.error == b.error);
        num_err += !ok;
        std::printf("%s : %.12f %.12f | %.3e %.3e | %.3e %.3e %s %s\n", input[i].c_str(), a.etot, b.etot, a.forces,
                    b.forces, a.stress, b.stress, ok ? "OK" : "FAIL", b.error.c_str());
    }
    std::printf("%s\n", num_err ? "FAILED" : "PASSED");

    sirius::finalize(1);
    return num_err != 0;
}
