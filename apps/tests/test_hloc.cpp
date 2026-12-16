/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <algorithm>
#include <limits>
#include <optional>
#include <type_traits>
#include <context/simulation_context.hpp>
#include <function3d/smooth_periodic_function.hpp>
#include <hamiltonian/local_operator.hpp>
#include <sirius_init.hpp>
#include <testing.hpp>
#include "core/json.hpp"
#ifdef SIRIUS_CUDA
#include "test_hloc_cufft.hpp"
#endif

using namespace sirius;

constexpr double veff_value = 2.71828;

template <typename T, typename Apply>
void
benchmark(char const* name, wf::Wave_functions<T> const& phi, wf::Wave_functions<T>& hphi, int repeat, Apply apply)
{
    auto const& world = mpi::Communicator::world();
    auto const& gv    = phi.gkvec();
    int nb            = phi.num_wf().get();
    int groups        = world.size() / gv.comm().size();
    for (int iter = 0; iter < repeat; iter++) {
        hphi.zero(memory_t::host);
        // Start all independent groups together. Include wave-function transfers and redistribution.
        world.barrier();
        auto t0 = MPI_Wtime();
        apply();
        double elapsed = MPI_Wtime() - t0;
        world.allreduce<double, mpi::op_t::max>(&elapsed, 1);

        double diff{0};
        #pragma omp parallel for reduction(+ : diff)
        for (int i = 0; i < nb; i++) {
            for (int j = 0; j < phi.ld(); j++) {
                auto gc  = gv.gvec_cart(gvec_index_t::global(gv.offset() + j));
                auto ref = static_cast<T>(veff_value + 0.5 * dot(gc, gc)) *
                           phi.pw_coeffs(j, wf::spin_index(0), wf::band_index(i));
                diff += std::norm(ref - hphi.pw_coeffs(j, wf::spin_index(0), wf::band_index(i)));
            }
        }
        gv.comm().allreduce(&diff, 1);
        double rms = std::sqrt(diff / nb / gv.num_gvec());
        if (!std::isfinite(rms)) {
            rms = std::numeric_limits<double>::infinity();
        }
        world.allreduce<double, mpi::op_t::max>(&rms, 1);
        if (world.rank() == 0) {
            printf("%s run %d: %.6f s, %.2f bands/s aggregate, max group RMS: %.6e\n", name, iter + 1, elapsed,
                   double(nb) * groups / elapsed, rms);
        }
        if (rms > (std::is_same_v<T, float> ? 1e-5 : 1e-12)) {
            RTE_THROW(std::string(name) + " RMS is too large");
        }
    }
}

#ifdef SIRIUS_CUDA
template <typename T>
void
test_cufft(Simulation_context const& ctx, wf::Wave_functions<T>& phi, wf::Wave_functions<T>& hphi, int num_bands,
           int batch_size, int repeat)
{
    // Each rank transforms complete bands. For a single-rank group the FFT layout aliases the input.
    auto const& comm = ctx.comm();
    auto gv          = std::make_shared<fft::Gvec_fft>(phi.gkvec(), mpi::Communicator::self(), comm);
    auto const& grid = ctx.fft_coarse_grid();
    int ng           = gv->count();
    int nr           = grid.num_points();
    mdarray<int, 1> index({ng});
    mdarray<T, 1> ekin({ng});
    mdarray<T, 1> veff({nr});
    auto const& g = gv->gvec_array();
    for (int j = 0; j < ng; j++) {
        index[j] = grid.index_by_freq(g(0, j), g(1, j), g(2, j));
        auto gc  = gv->gkvec_cart(j);
        ekin[j]  = 0.5 * dot(gc, gc);
    }
    std::fill_n(veff.at(memory_t::host), nr, static_cast<T>(veff_value));
    auto& device = get_memory_pool(memory_t::device);
    index.allocate(device).copy_to(memory_t::device);
    ekin.allocate(device).copy_to(memory_t::device);
    veff.allocate(device).copy_to(memory_t::device);

    // Reuse the dense buffer and both plan sizes across blocks and repetitions.
    int local_bands = splindex_block<>(num_bands, n_blocks(comm.size()), block_id(comm.rank())).local_size();
    int batch       = std::min(batch_size, local_bands);
    mdarray<std::complex<T>, 2> buffer({nr, batch}, device);
    std::optional<Hloc_cufft_plan<T>> full, tail;
    if (batch) {
        full.emplace(grid[0], grid[1], grid[2], batch);
        if (int remainder = local_bands % batch) {
            tail.emplace(grid[0], grid[1], grid[2], remainder);
        }
    }
    if (mpi::Communicator::world().rank() == 0) {
        printf("cuFFT max batch size      : %d\n", batch);
    }
    benchmark("cuFFT", phi, hphi, repeat, [&]() {
        PROFILE("test_hloc::cuFFT");
        // Match the SpFFT transfer granularity for local FFTs. With multiple ranks, the
        // host all-to-all must assemble complete wave-functions before uploading them.
        auto wf_mem  = comm.size() == 1 ? memory_t::device : memory_t::host;
        auto fft_mem = comm.size() == 1 ? memory_t::host : memory_t::device;
        auto mg_phi  = phi.memory_guard(wf_mem, wf::copy_to::device);
        auto mg_hphi = hphi.memory_guard(wf_mem, wf::copy_to::host);
        for (int i = 0; i < 4; i++) {
            wf::band_range br(i * num_bands, (i + 1) * num_bands);
            wf::Wave_functions_fft<T> in(gv, phi, wf::spin_index(0), br, wf::shuffle_to::fft_layout);
            wf::Wave_functions_fft<T> out(gv, hphi, wf::spin_index(0), br, wf::shuffle_to::wf_layout);
            if (!in.num_wf_local()) {
                continue;
            }
            auto mg1 = in.memory_guard(fft_mem, wf::copy_to::device);
            auto mg2 = out.memory_guard(fft_mem, wf::copy_to::host);
            for (int j = 0; j < local_bands; j += batch) {
                auto& plan = (local_bands - j < batch) ? *tail : *full;
                plan.apply(ng, index.at(memory_t::device), ekin.at(memory_t::device), veff.at(memory_t::device),
                           in.at(memory_t::device, 0, wf::band_index(j)),
                           out.at(memory_t::device, 0, wf::band_index(j)), buffer.at(memory_t::device));
            }
        }
    });
}
#endif

template <typename T>
void
test_hloc_impl(Simulation_context& ctx__, int num_bands__, int batch_size, int repeat)
{
    auto gvec     = ctx__.gvec_coarse_sptr();
    auto gvec_fft = ctx__.gvec_coarse_fft_sptr();
    auto& fft     = ctx__.spfft_coarse<T>();

    if (mpi::Communicator::world().rank() == 0) {
        printf("independent groups        : %i\n", mpi::Communicator::world().size() / ctx__.comm().size());
        printf("MPI ranks per group       : %i\n", ctx__.comm().size());
        printf("total number of G-vectors : %i\n", gvec->num_gvec());
        printf("local number of G-vectors : %i\n", gvec->count());
        printf("FFT grid size             : %i %i %i\n", fft.dim_x(), fft.dim_y(), fft.dim_z());
        printf("number of FFT threads     : %i\n", omp_get_max_threads());
        printf("SpFFT groups per MPI grid : %i\n", gvec_fft->comm_ortho_fft().size());
        printf("SpFFT comm size           : %i\n", gvec_fft->comm_fft().size());
        printf("number of z-columns       : %i\n", gvec->num_zcol());
        printf("fft_mode                  : %s\n", ctx__.cfg().control().fft_mode().c_str());
    }

    wf::Wave_functions<T> phi(gvec, wf::num_mag_dims(0), wf::num_bands(4 * num_bands__), memory_t::host_pinned);
    #pragma omp parallel for
    for (int i = 0; i < 4 * num_bands__; i++) {
        for (int j = 0; j < phi.ld(); j++) {
            phi.pw_coeffs(j, wf::spin_index(0), wf::band_index(i)) = random<std::complex<T>>();
        }
        if (gvec->offset() == 0 && phi.ld()) {
            phi.pw_coeffs(0, wf::spin_index(0), wf::band_index(i)) = 1.0;
        }
    }
    wf::Wave_functions<T> hphi(gvec, wf::num_mag_dims(0), wf::num_bands(4 * num_bands__), memory_t::host_pinned);

    {
        Local_operator<T> hloc(ctx__, fft, gvec_fft, veff_value);
        hloc.prepare_k(*gvec_fft);
        auto mem = ctx__.processing_unit() == device_t::GPU ? memory_t::device : memory_t::host;
        benchmark("SpFFT", phi, hphi, repeat, [&]() {
            auto mg1 = phi.memory_guard(mem, wf::copy_to::device);
            auto mg2 = hphi.memory_guard(mem, wf::copy_to::host);
            for (int i = 0; i < 4; i++) {
                hloc.apply_h(fft, gvec_fft, wf::spin_range(0), phi, hphi,
                             wf::band_range(i * num_bands__, (i + 1) * num_bands__));
            }
        });
    }
    if (mpi::Communicator::world().rank() == 0) {
        std::cout << "number of hamiltonian applications : " << ctx__.num_loc_op_applied() << std::endl;
    }
#ifdef SIRIUS_CUDA
    if (ctx__.processing_unit() == device_t::GPU && batch_size > 0) {
        if (gvec->reduced()) {
            if (mpi::Communicator::world().rank() == 0) {
                std::cout << "Skipping complex cuFFT comparison for reduced G-vectors. Use --reduce_gvec=0.\n";
            }
        } else {
            test_cufft(ctx__, phi, hphi, num_bands__, batch_size, repeat);
        }
    }
#endif
}

int
test_hloc(cmd_args const& args)
{
    auto mpi_grid_dims = args.value("mpi_grid_dims", std::vector<int>({1, 1}));
    auto num_groups    = args.value<int>("num_groups", 1);
    auto batch_size    = args.value<int>("batch_size", 16);
    auto cutoff        = args.value<double>("cutoff", 10.0);
    auto reduce_gvec   = args.value<int>("reduce_gvec", 0);
    auto num_bands     = args.value<int>("num_bands", 10);
    auto use_gpu       = args.value<int>("use_gpu", 0);
    auto repeat        = args.value<int>("repeat", 3);
    auto fp32          = args.exist("fp32");

    auto const& world = mpi::Communicator::world();
    if (mpi_grid_dims.size() != 2 || mpi_grid_dims[0] < 1 || mpi_grid_dims[1] < 1 || num_groups < 1 ||
        world.size() % num_groups || world.size() / num_groups != 1LL * mpi_grid_dims[0] * mpi_grid_dims[1]) {
        RTE_THROW("Expected MPI size = mpi_grid_dims[0] * mpi_grid_dims[1] * num_groups with positive dimensions");
    }
    if (num_bands < 1 || num_bands > std::numeric_limits<int>::max() / 4 || repeat < 1 || batch_size < 0 ||
        batch_size > 65535) {
        RTE_THROW("Expected positive num_bands and repeat, and batch_size in [0, 65535]");
    }
    // A context distributes its coarse G-vectors over its entire communicator.
    auto group = world.split(world.rank() / (world.size() / num_groups));

    auto json_conf                          = R"({
      "parameters" : {
        "electronic_structure_method" : "pseudopotential",
        "use_symmetry" : false
      }
    })"_json;
    json_conf["control"]["processing_unit"] = use_gpu ? "GPU" : "CPU";
    json_conf["control"]["mpi_grid_dims"]   = mpi_grid_dims;
    json_conf["control"]["reduce_gvec"]     = bool(reduce_gvec);
    json_conf["parameters"]["pw_cutoff"]    = cutoff + 1;
    json_conf["parameters"]["gk_cutoff"]    = cutoff / 2.0;
    json_conf["parameters"]["gamma_point"]  = bool(reduce_gvec);

    Simulation_context ctx(json_conf, group);
    ctx.unit_cell().set_lattice_vectors({{10, 0, 0}, {0, 10, 0}, {0, 0, 10}});
    ctx.initialize();
    if (fp32) {
#if defined(SIRIUS_USE_FP32)
        test_hloc_impl<float>(ctx, num_bands, batch_size, repeat);
#else
        RTE_THROW("Not compiled with FP32 support");
#endif
    } else {
        test_hloc_impl<double>(ctx, num_bands, batch_size, repeat);
    }
    return 0;
}

int
main(int argn, char** argv)
{
    cmd_args args(argn, argv,
                  {{"mpi_grid_dims=", "{int int} dimensions of MPI grid per group"},
                   {"num_groups=", "{int} independent k-point groups (default 1)"},
                   {"batch_size=", "{int} max cuFFT batch for full G-vectors on CUDA (default 16, 0 disables)"},
                   {"cutoff=", "{double} wave-functions cutoff"},
                   {"reduce_gvec=", "{int} 0: use full set of G-vectors, 1: use reduced set of G-vectors"},
                   {"num_bands=", "{int} bands per block (four blocks per group)"},
                   {"use_gpu=", "{int} 0: CPU only, 1: hybrid CPU+GPU"},
                   {"gpu_ptr=", "{int} 0: start from CPU, 1: start from GPU"},
                   {"repeat=", "{int} number of repetitions"},
                   {"t_file=", "{string} name of timing output file"},
                   {"fp32", "use FP32 arithmetics"}});

    sirius::initialize(1);
    int result = call_test("test_hloc", test_hloc, args);
    if (result && mpi::Communicator::world().size() > 1) {
        // A rank-local GPU failure can leave other groups waiting at the next timing barrier.
        mpi::Communicator::world().abort(result);
    }
    sirius::finalize(1);
    return result;
}
