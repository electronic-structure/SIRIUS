/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file simulation_context.cpp
 *
 *  \brief Implementation of Simulation_context class.
 */

#if defined(SIRIUS_CPU_INFO)
#include <sched.h>
#endif
#include <atomic>
#include <mutex>
#include <gsl/gsl_sf_bessel.h>
#include <xc.h>
#include "core/profiler.hpp"
#include "core/env/env.hpp"
#include "core/omp.hpp"
#include "core/omp_exception.hpp"
#include "core/rte/rte.hpp"
#include "core/sirius_version.hpp"
#include "core/ostream_tools.hpp"
#include "simulation_context.hpp"
#include "core/json.hpp"
#include "symmetry/lattice.hpp"
#include "symmetry/crystal_symmetry.hpp"
#include "symmetry/check_gvec.hpp"
#include "potential/xc_functional.hpp"
#include "core/la/linalg_spla.hpp"
#include "lapw/step_function.hpp"

namespace sirius {

/// Create a grid of SpFFT. The communicator is duplicated by SpFFT and it is not needed for a single rank.
/** Up to version 1.1.1 the grid without a communicator allocates too little memory on the GPU for real functions
 *  (https://github.com/eth-cscs/SpFFT/pull/65), so it is used only on the host. */
template <typename G>
static std::unique_ptr<G>
create_spfft_grid(int nx__, int ny__, int nz__, int num_zcol__, int local_nz__, SpfftProcessingUnitType pu__,
                  int num_threads__, mpi::Communicator const& comm__)
{
    if (comm__.size() == 1 && pu__ == SPFFT_PU_HOST) {
        return std::make_unique<G>(nx__, ny__, nz__, num_zcol__, pu__, num_threads__);
    }
    return std::make_unique<G>(nx__, ny__, nz__, num_zcol__, local_nz__, pu__, num_threads__, comm__.native(),
                               SPFFT_EXCH_DEFAULT);
}

template <>
spfft::Transform&
Simulation_context::spfft<double>()
{
    return *spfft_transform_;
}

template <>
spfft::Transform const&
Simulation_context::spfft<double>() const
{
    return *spfft_transform_;
}

template <>
spfft::Transform&
Simulation_context::spfft_coarse<double>()
{
    return *spfft_transform_coarse_;
}

template <>
spfft::Transform const&
Simulation_context::spfft_coarse<double>() const
{
    return *spfft_transform_coarse_;
}

template <>
spfft::Grid&
Simulation_context::spfft_grid_coarse<double>()
{
    return *spfft_grid_coarse_;
}

#if defined(SIRIUS_USE_FP32)
template <>
spfft::TransformFloat&
Simulation_context::spfft<float>()
{
    return *spfft_transform_float_;
}

template <>
spfft::TransformFloat const&
Simulation_context::spfft<float>() const
{
    return *spfft_transform_float_;
}

template <>
spfft::TransformFloat&
Simulation_context::spfft_coarse<float>()
{
    return *spfft_transform_coarse_float_;
}

template <>
spfft::TransformFloat const&
Simulation_context::spfft_coarse<float>() const
{
    return *spfft_transform_coarse_float_;
}

template <>
spfft::GridFloat&
Simulation_context::spfft_grid_coarse<float>()
{
    return *spfft_grid_coarse_float_;
}
#endif

void
Simulation_context::init_fft_grid()
{
    if (!(cfg().control().fft_mode() == "serial" || cfg().control().fft_mode() == "parallel")) {
        RTE_THROW("wrong FFT mode");
    }

    auto rlv = unit_cell().reciprocal_lattice_vectors();

    /* create FFT driver for dense mesh (density and potential) */
    auto fft_grid = cfg().settings().fft_grid_size();
    if (fft_grid[0] * fft_grid[1] * fft_grid[2] == 0) {
        fft_grid_ = fft::get_min_grid(pw_cutoff(), rlv);
        cfg().settings().fft_grid_size(fft_grid_);
    } else {
        /* else create a grid with user-specified dimensions */
        fft_grid_ = fft::Grid(fft_grid);
    }

    /* create FFT grid for coarse mesh */
    if (cfg().settings().use_coarse_fft_grid()) {
        fft_coarse_grid_ = fft::get_min_grid(2 * gk_cutoff(), rlv);
    } else {
        fft_coarse_grid_ = fft_grid_;
    }
}

double
Simulation_context::ewald_lambda() const
{
    auto gmax   = pw_cutoff();
    auto charge = unit_cell().num_electrons();
    double lambda{1.0};
    double upper_bound{0};

    for (int i = 10; i > 0; i--) {
        lambda = i * 0.1;
        upper_bound =
                charge * charge * std::sqrt(2.0 * lambda / twopi) * std::erfc(gmax * std::sqrt(1.0 / (4.0 * lambda)));
        if (upper_bound < 1e-13) {
            return lambda;
        }
    }
    if (comm().rank() == 0) {
        std::stringstream s;
        s << "ewald_lambda(): lambda parameter is not found, pw_cutoff might be too small";
        RTE_WARNING(s);
    }
    return 1.0;
}

void
Simulation_context::initialize()
{
    PROFILE("sirius::Simulation_context::initialize");

    /* can't initialize twice */
    if (initialized_) {
        RTE_THROW("Simulation parameters are already initialized.");
    }

    auto verb_lvl = env::get_value_ptr<int>("SIRIUS_VERBOSITY");
    if (verb_lvl) {
        this->verbosity(*verb_lvl);
    }

    /* setup the output stream */
    if (this->comm().rank() == 0 && this->verbosity() >= 1) {
        auto out_str = split(cfg().control().output(), ':');
        if (out_str.size() != 2) {
            RTE_THROW("wrong output stream parameter");
        }
        if (out_str[0] == "stdout") {
            output_stream_ = &std::cout;
        } else if (out_str[0] == "file") {
            output_file_stream_ = std::ofstream(out_str[1]);
            output_stream_      = &output_file_stream_;
        } else {
            RTE_THROW("unknown output stream type");
        }
    } else {
        output_stream_ = &null_stream_;
    }

    electronic_structure_method(cfg().parameters().electronic_structure_method());
    core_relativity(cfg().parameters().core_relativity());
    valence_relativity(cfg().parameters().valence_relativity());

    /* can't run fp-lapw with Gamma point trick */
    if (full_potential()) {
        gamma_point(false);
    }

    /* Gamma-point calculation and non-collinear magnetism are not compatible */
    if (num_mag_dims() == 3) {
        gamma_point(false);
    }

    /* set processing unit type */
    processing_unit(cfg().control().processing_unit());

    /* check if we can use a GPU device */
    if (processing_unit() == device_t::GPU) {
#if !defined(SIRIUS_GPU)
        RTE_THROW("not compiled with GPU support!");
#endif
    }

    /* initialize MPI communicators */
    init_comm();

    switch (processing_unit()) {
        case device_t::CPU: {
            host_memory_t_ = memory_t::host;
            break;
        }
        case device_t::GPU: {
            host_memory_t_ = memory_t::host_pinned;
            break;
        }
    }

    if (processing_unit() == device_t::GPU) {
        spla_ctx_.reset(new spla::Context{SPLA_PU_GPU});
        spla_ctx_->set_tile_size_gpu(1688); // limit GPU memory usage to around 500MB
    }
    /* Share context for blas operations to reduce memory consumption on GPU. Host contexts are not shared: a
       simulation can move between threads and the handle belongs to a thread. */
    if (processing_unit() == device_t::GPU || splablas::get_handle_ptr()->processing_unit() == SPLA_PU_GPU) {
        splablas::get_handle_ptr() = spla_ctx_;
    }

    /* can't use reduced G-vectors in LAPW code */
    if (full_potential()) {
        cfg().control().reduce_gvec(false);
    }

    if (!cfg().iterative_solver().type().size() || (cfg().iterative_solver().type() == "auto")) {
        if (full_potential()) {
            cfg().iterative_solver().type("exact");
        } else {
            cfg().iterative_solver().type("davidson");
        }
    }
    /* set default values for the G-vector cutoff */
    if (pw_cutoff() <= 0) {
        pw_cutoff(full_potential() ? 12 : 20);
    }

    if (cfg().control().max_atom_chunk_size() == -1) {
        if (full_potential()) {
            cfg().control().max_atom_chunk_size(64);
        } else {
            cfg().control().max_atom_chunk_size(256);
        }
    }

    print_memory_usage(this->out(), FILE_LINE);

    /* initialize variables related to the unit cell */
    unit_cell().initialize();
    /* save the volume of the initial unit cell */
    omega0_ = unit_cell().omega();
    /* save initial lattice vectors */
    lattice_vectors0_ = unit_cell().lattice_vectors();

    /* check the lattice symmetries */
    if (use_symmetry()) {
        auto lv = r3::matrix<double>(unit_cell().lattice_vectors());

        auto lat_sym = find_lat_sym(lv, cfg().control().spglib_tolerance());

        bool all_found{true};
        #pragma omp parallel for reduction(&& : all_found)
        for (int i = 0; i < unit_cell().symmetry().size(); i++) {
            auto& spgR = unit_cell().symmetry()[i].spg_op.R;
            bool found{false};
            for (size_t j = 0; j < lat_sym.size(); j++) {
                auto latR = lat_sym[j];
                found     = true;
                for (int x : {0, 1, 2}) {
                    for (int y : {0, 1, 2}) {
                        found = found && (spgR(x, y) == latR(x, y));
                    }
                }
                if (found) {
                    break;
                }
            }
            all_found = all_found && found;
        }
        /* an exception must not leave the parallel region */
        if (!all_found) {
            RTE_THROW("spglib lattice symmetry was not found in the list of SIRIUS generated symmetries");
        }
    }

    /* force global spin-orbit correction flag if one of the species has spin-orbit */
    for (int iat = 0; iat < unit_cell().num_atom_types(); iat++) {
        if (unit_cell().atom_type(iat).spin_orbit_coupling()) {
            this->so_correction(true);
        }
    }

    if (full_potential()) {
        if (so_correction() && num_mag_dims() != 3) {
            RTE_THROW("Spin-orbit correction in FP-LAPW requires num_mag_dims == 3");
        }
        if (num_mag_dims() == 3 && !cfg().control().use_second_variation()) {
            RTE_THROW("Noncollinear FP-LAPW requires second variation");
        }
        /* find the cutoff for G+k vectors (derived from rgkmax (aw_cutoff here) and minimum MT radius) */
        if (aw_cutoff() > 0) {
            gk_cutoff(aw_cutoff() / unit_cell().min_mt_radius());
        }
        if (gk_cutoff() <= 0) {
            gk_cutoff(3);
        }
    } else {
        /* in pseudopotential case */
        if (gk_cutoff() <= 0) {
            gk_cutoff(7);
        }
    }

    /* check the G+k cutoff */
    if (gk_cutoff() * 2 > pw_cutoff()) {
        std::stringstream s;
        s << "G+k cutoff is too large for a given plane-wave cutoff" << std::endl
          << "  pw cutoff : " << pw_cutoff() << std::endl
          << "  doubled G+k cutoff : " << gk_cutoff() * 2;
        RTE_THROW(s);
    }

    if (full_potential() && (this->gk_cutoff() * this->unit_cell().max_mt_radius() > this->unit_cell().lmax_apw()) &&
        this->comm().rank() == 0 && this->verbosity() >= 0) {
        std::stringstream s;
        s << "G+k cutoff (" << this->gk_cutoff() << ") is too large for a given lmax (" << this->unit_cell().lmax_apw()
          << ") and a maximum MT radius (" << this->unit_cell().max_mt_radius() << ")" << std::endl
          << "suggested minimum value for lmax : " << int(this->gk_cutoff() * this->unit_cell().max_mt_radius()) + 1;
        RTE_WARNING(s);
    }

    if (!full_potential()) {
        lmax_rho(-1);
        lmax_pot(-1);
        lmax_apw(-1);
    }

    /* initialize FFT grid dimensions */
    init_fft_grid();

    int nbnd = static_cast<int>(unit_cell().num_valence_electrons() / 2.0) +
               std::max(10, static_cast<int>(0.1 * unit_cell().num_valence_electrons()));
    if (full_potential()) {
        /* take 10% of empty non-magnetic states */
        if (num_fv_states() < 0) {
            num_fv_states(nbnd);
        }
        if (num_fv_states() < static_cast<int>(unit_cell().num_valence_electrons() / 2.0)) {
            std::stringstream s;
            s << "not enough first-variational states : " << num_fv_states();
            RTE_THROW(s);
        }
    } else {
        if (num_mag_dims() == 3) {
            nbnd *= 2;
        }
        /* if number of bands was not set by the host code, set it here */
        if (num_bands() < 0) {
            num_bands(nbnd);
        }
    }

    std::string evsn[] = {std_evp_solver_name(), gen_evp_solver_name()};
#if defined(SIRIUS_CUDA)
    bool has_gpu_solver{true};
    std::string const gpu_solver_name{"cusolver"};
#elif defined(SIRIUS_ROCM)
    bool has_gpu_solver{true};
    std::string const gpu_solver_name{"rocsolver"};
#else
    bool has_gpu_solver{false};
    std::string const gpu_solver_name;
#endif
#if defined(SIRIUS_MAGMA)
    bool is_magma{true};
#else
    bool is_magma{false};
#endif
#if defined(SIRIUS_SCALAPACK)
    bool is_scalapack{true};
#else
    bool is_scalapack{false};
#endif
#if defined(SIRIUS_ELPA)
    bool is_elpa{true};
#else
    bool is_elpa{false};
#endif
#if defined(SIRIUS_DLAF)
    bool is_dlaf{true};
#else
    bool is_dlaf{false};
#endif

    if (processing_unit() == device_t::CPU || acc::num_devices() == 0) {
        has_gpu_solver = false;
        is_magma       = false;
    }

    int const npr = mpi_grid_dims()[0];
    int const npc = mpi_grid_dims()[1];

    /* deduce the default eigen-value solver */
    for (int i : {0, 1}) {
        if (evsn[i] == "auto") {
            /* conditions for sequential diagonalization */
            if (comm_band().size() == 1 || npc == 1 || npr == 1 || !(is_scalapack || is_elpa || is_dlaf)) {
                if (full_potential()) {
                    if (is_magma) {
                        evsn[i] = "magma";
                    } else if (has_gpu_solver) {
                        evsn[i] = gpu_solver_name;
                    } else {
                        evsn[i] = "lapack";
                    }
                } else {
                    if (has_gpu_solver) {
                        evsn[i] = gpu_solver_name;
                    } else if (is_magma && num_bands() > 200) {
                        evsn[i] = "magma";
                    } else {
                        evsn[i] = "lapack";
                    }
                }
            } else {
                if (is_scalapack) {
                    evsn[i] = "scalapack";
                }
                if (is_elpa) {
                    evsn[i] = "elpa1";
                }
                if (is_dlaf) {
                    evsn[i] = "dlaf";
                }
            }
        }
    }

    /* environment variable has a highest priority */
    auto ev_str = env::get_ev_solver();
    if (ev_str.size()) {
        evsn[0] = ev_str;
        evsn[1] = ev_str;
    }

    std_evp_solver_name(evsn[0]);
    gen_evp_solver_name(evsn[1]);

    std_evp_solver_ = la::Eigensolver_factory(std_evp_solver_name());
    gen_evp_solver_ = la::Eigensolver_factory(gen_evp_solver_name());

    auto& std_solver = std_evp_solver();
    auto& gen_solver = gen_evp_solver();

    if (std_solver.is_parallel() != gen_solver.is_parallel()) {
        RTE_THROW("both solvers must be sequential or parallel");
    }

    /* setup BLACS grid */
    if (std_solver.is_parallel()) {
        blacs_grid_ = std::make_unique<la::BLACS_grid>(comm_band(), npr, npc);
    } else {
        blacs_grid_ = std::make_unique<la::BLACS_grid>(mpi::Communicator::self(), 1, 1);
    }

    blacs_grid_band_ = std::make_unique<la::BLACS_grid>(comm_band(), npr, npc);

    /* setup the cyclic block size */
    if (cyclic_block_size() < 0) {
        double a = std::min(std::log2(double(num_bands()) / blacs_grid_->num_ranks_col()),
                            std::log2(double(num_bands()) / blacs_grid_->num_ranks_row()));
        if (a < 1) {
            cfg().control().cyclic_block_size(2);
        } else {
            cfg().control().cyclic_block_size(
                    static_cast<int>(std::min(128.0, std::pow(2.0, static_cast<int>(a))) + 1e-12));
        }
    }

    /* placeholder for augmentation operator for each atom type */
    augmentation_op_.resize(unit_cell().num_atom_types());

    if (this->hubbard_correction()) {
        /* if spin orbit coupling or non collinear magnetisms are activated, then
           we consider the full spherical hubbard correction */
        if (this->so_correction() || this->num_mag_dims() == 3) {
            this->cfg().hubbard().simplified(false);
        }
    }

    if (cfg().parameters().precision_wf() == "fp32" && cfg().parameters().precision_gs() == "fp64") {
        double t = std::numeric_limits<float>::epsilon() * 10;
        auto tol = std::max(cfg().iterative_solver().min_tolerance(), t);
        cfg().iterative_solver().min_tolerance(tol);
    }

    /* set the smearing */
    smearing(cfg().parameters().smearing());

    print_memory_usage(this->out(), FILE_LINE);

    /* create G-vectors on the first call to update() */
    update();

    print_memory_usage(this->out(), FILE_LINE);

    if (verbosity() >= 1 && comm().rank() == 0) {
        print_info(this->out());
    }

    auto print_mpi_layout = env::print_mpi_layout();

    if (verbosity() >= 4 || print_mpi_layout) {
        mpi::pstdout pout(comm());
#if defined(SIRIUS_CPU_INFO)
        unsigned int cpu_id, numa_id;
        getcpu(&cpu_id, &numa_id);
#endif

        if (comm().rank() == 0) {
            pout << "MPI rank placement" << std::endl;
            pout << hbar(136, '-') << std::endl;
            pout << "             |  comm tot, band, k | comm fft, ortho | mpi_grid tot, row, col | blacs tot, row, "
                    "col |     UUID";
#if defined(SIRIUS_CPU_INFO)
            pout << "                              | " << " cpu | socket";
#endif
            pout << std::endl;
        }
        pout << std::setw(12) << hostname() << " | " << std::setw(6) << comm().rank() << std::setw(6)
             << comm_band().rank() << std::setw(6) << comm_k().rank() << " | " << std::setw(6)
             << comm_fft_coarse().rank() << std::setw(6) << comm_band_ortho_fft_coarse().rank() << "    |   "
             << std::setw(6) << mpi_grid_->communicator(3).rank() << std::setw(6)
             << mpi_grid_->communicator(1 << 0).rank() << std::setw(6) << mpi_grid_->communicator(1 << 1).rank()
             << "   | " << std::setw(6) << blacs_grid().comm().rank() << std::setw(6) << blacs_grid().comm_row().rank()
             << std::setw(6) << blacs_grid().comm_col().rank() << "  |  " << acc::get_uuid(acc::get_device_id());
#if defined(SIRIUS_CPU_INFO)
        pout << " | " << std::setw(4) << cpu_id << std::setw(4) << numa_id;
#endif
        pout << std::endl;
        rte::ostream(this->out(), "info") << pout.flush(0);
    }

    initialized_ = true;
    cfg().lock();
}

void
Simulation_context::print_info(std::ostream& out__) const
{
    std::map<la::ev_solver_t, std::string> const evsm = {
            {la::ev_solver_t::lapack, "LAPACK"},     {la::ev_solver_t::scalapack, "ScaLAPACK"},
            {la::ev_solver_t::elpa, "ELPA"},         {la::ev_solver_t::dlaf, "DLA-Future"},
            {la::ev_solver_t::magma, "MAGMA"},       {la::ev_solver_t::magma_gpu, "MAGMA with GPU pointers"},
            {la::ev_solver_t::cusolver, "cuSOLVER"}, {la::ev_solver_t::rocsolver, "rocSOLVER"}};

    if (verbosity() == 1) {
        rte::ostream os(out__, "info");
        os << "SIRIUS " << major_version() << "." << minor_version() << "." << revision()
           << "; git hash: " << git_hash() << std::endl
           << "method: " << cfg().parameters().electronic_structure_method()
           << "; processing unit: " << (processing_unit() == device_t::GPU ? "GPU" : "CPU") << std::endl
           << "MPI ranks: " << comm().size() << "; OpenMP threads: " << omp_get_max_threads() << std::endl
           << "atoms: " << unit_cell().num_atoms() << "; atom types: " << unit_cell().num_atom_types()
           << "; electrons: " << unit_cell().num_electrons() << "; bands: " << num_bands() << std::endl
           << "spins: " << num_spins() << "; magnetic dimensions: " << num_mag_dims()
           << "; spin-orbit coupling: " << boolstr(so_correction()) << std::endl
           << "lattice vectors (Bohr):" << std::endl;
        for (int i = 0; i < 3; i++) {
            auto a = unit_cell().lattice_vector(i);
            os << "  a" << i + 1 << ": " << ffmt(14, 8) << a[0] << ffmt(14, 8) << a[1] << ffmt(14, 8) << a[2]
               << std::endl;
        }
        if (mpi_grid_) {
            os << "MPI grid: " << mpi_grid_->communicator(1).size() << " " << mpi_grid_->communicator(2).size()
               << std::endl;
        }
        os << "cell volume (Bohr^3): " << unit_cell().omega() << std::endl;
        for (int i = 0; i < unit_cell().num_atom_types(); i++) {
            auto const& type = unit_cell().atom_type(i);
            os << "atom type: " << type.label() << "; atoms: " << type.num_atoms() << "; file: " << type.file_name()
               << std::endl;
        }
        os << "XC functionals:";
        if (!xc_functionals_weight().empty() && xc_functionals_weight().size() != xc_functionals().size()) {
            RTE_THROW("The table containing the weight of each functional should have the same number of elements "
                      "than the xc_functionals parameter\n");
        }
        for (size_t i = 0; i < xc_functionals().size(); i++) {
            os << " " << xc_functionals()[i];
            if (!xc_functionals_weight().empty()) {
                os << " (weight " << xc_functionals_weight().at(i) << ")";
            }
        }
        os << std::endl
           << "|G+k| cutoff: " << gk_cutoff() << "; density cutoff: " << pw_cutoff() << " (Bohr^-1)" << std::endl
           << "FFT grids (fine / coarse): " << fft_grid_[0] << " " << fft_grid_[1] << " " << fft_grid_[2] << " / "
           << fft_coarse_grid_[0] << " " << fft_coarse_grid_[1] << " " << fft_coarse_grid_[2] << std::endl
           << "G-vectors (fine / coarse): " << gvec().num_gvec() << " / " << gvec_coarse().num_gvec() << std::endl
           << "k-point grid (input): " << cfg().parameters().ngridk()[0] << " " << cfg().parameters().ngridk()[1] << " "
           << cfg().parameters().ngridk()[2] << "; shift: " << cfg().parameters().shiftk()[0] << " "
           << cfg().parameters().shiftk()[1] << " " << cfg().parameters().shiftk()[2] << std::endl
           << "symmetry: " << boolstr(use_symmetry()) << "; symmetry operations: " << unit_cell().symmetry().size()
           << std::endl
           << "diagonalization: " << cfg().iterative_solver().type()
           << "; standard/generalized eigensolvers: " << evsm.at(std_evp_solver().type()) << "/"
           << evsm.at(gen_evp_solver().type()) << std::endl
           << "smearing: " << cfg().parameters().smearing() << "; width: " << smearing_width() << " Ha" << std::endl
           << "mixer: " << cfg().mixer().type() << "; beta: " << cfg().mixer().beta()
           << "; history: " << cfg().mixer().max_history() << std::endl;
        if (!full_potential()) {
            os << "precision (wave-functions / subspace matrices): " << cfg().parameters().precision_wf() << " / "
               << cfg().parameters().precision_hs() << std::endl;
        }
        if (full_potential()) {
            os << "LAPW cutoff: " << cfg().parameters().aw_cutoff()
               << "; lmax (APW/rho/potential): " << unit_cell().lmax_apw() << "/" << lmax_rho() << "/" << lmax_pot()
               << std::endl;
        }
        return;
    }

    {
        rte::ostream os(out__, "info");
        tm tm1;
        localtime_r(&start_time_.tv_sec, &tm1);
        char buf[100];
        strftime(buf, sizeof(buf), "%a, %e %b %Y %H:%M:%S", &tm1);

        os << "SIRIUS version : " << major_version() << "." << minor_version() << "." << revision() << std::endl
           << "git hash       : " << git_hash() << std::endl
           << "git branch     : " << git_branchname() << std::endl
           << "build time     : " << build_date() << std::endl
           << "start time     : " << std::string(buf) << std::endl
           << std::endl
           << "number of MPI ranks           : " << this->comm().size() << std::endl;
        if (mpi_grid_) {
            os << "MPI grid                      :";
            for (int i : {0, 1}) {
                os << " " << mpi_grid_->communicator(1 << i).size();
            }
            os << std::endl;
        }
        os << "maximum number of OMP threads : " << omp_get_max_threads() << std::endl
           << "number of MPI ranks per node  : " << mpi::num_ranks_per_node() << std::endl
           << "page size (Kb)                : " << (get_page_size() >> 10) << std::endl
           << "number of pages               : " << get_num_pages() << std::endl
           << "total system memory (GB)      : " << (get_total_memory() >> 30) << std::endl
           << "available memory (GB)         : " << (get_available_memory() >> 30);
        os << std::endl;
    }
    {
        rte::ostream os(out__, "fft");
        std::string headers[]            = {"FFT context for density and potential", "FFT context for coarse grid"};
        double cutoffs[]                 = {pw_cutoff(), 2 * gk_cutoff()};
        mpi::Communicator const* comms[] = {&comm_fft(), &comm_fft_coarse()};
        fft::Grid fft_grids[]            = {this->fft_grid_, this->fft_coarse_grid_};
        fft::Gvec const* gvecs[]         = {&gvec(), &gvec_coarse()};

        for (int i = 0; i < 2; i++) {
            os << headers[i] << std::endl
               << hbar(37, '=') << std::endl
               << "  comm size                             : " << comms[i]->size() << std::endl
               << "  plane wave cutoff                     : " << cutoffs[i] << std::endl
               << "  grid size                             : " << fft_grids[i][0] << " " << fft_grids[i][1] << " "
               << fft_grids[i][2] << "   total : " << fft_grids[i].num_points() << std::endl
               << "  grid limits                           : " << fft_grids[i].limits(0).first << " "
               << fft_grids[i].limits(0).second << "   " << fft_grids[i].limits(1).first << " "
               << fft_grids[i].limits(1).second << "   " << fft_grids[i].limits(2).first << " "
               << fft_grids[i].limits(2).second << std::endl
               << "  number of G-vectors within the cutoff : " << gvecs[i]->num_gvec() << std::endl
               << "  local number of G-vectors             : " << gvecs[i]->count() << std::endl
               << "  number of G-shells                    : " << gvecs[i]->num_shells() << std::endl
               << std::endl;
        }
        os << std::endl;
    }
    {
        rte::ostream os(out__, "unit cell");
        unit_cell().print_info(os, verbosity());
    }
    {
        rte::ostream os(out__, "sym");
        unit_cell().symmetry().print_info(os, verbosity());
    }
    {
        rte::ostream os(out__, "atom type");
        for (int i = 0; i < unit_cell().num_atom_types(); i++) {
            unit_cell().atom_type(i).print_info(os);
        }
    }
    if (this->cfg().control().print_neighbors()) {
        rte::ostream os(out__, "nghbr");
        unit_cell().print_nearest_neighbours(os);
    }

    {
        rte::ostream os(out__, "info");
        os << "total nuclear charge               : " << unit_cell().total_nuclear_charge() << std::endl
           << "  number of core electrons         : " << unit_cell().num_core_electrons() << std::endl
           << "  number of valence electrons      : " << unit_cell().num_valence_electrons() << std::endl
           << "  total number of electrons        : " << unit_cell().num_electrons() << std::endl
           << "  extra charge                     : " << cfg().parameters().extra_charge() << std::endl
           << "number of bands                    : " << num_bands() << std::endl
           << "number of spins                    : " << num_spins() << std::endl
           << "number of magnetic dimensions      : " << num_mag_dims() << std::endl
           << "number of spinor components        : " << num_spinor_comp() << std::endl
           << "number of spinors per band index   : " << num_spinors() << std::endl;
        if (this->full_potential()) {
            os << "total number of aw basis functions : " << unit_cell().mt_aw_basis_size() << std::endl
               << "total number of lo basis functions : " << unit_cell().mt_lo_basis_size() << std::endl
               << "number of first-variational states : " << num_fv_states() << std::endl
               << "lmax_apw                           : " << unit_cell().lmax_apw() << std::endl
               << "lmax_rho                           : " << lmax_rho() << std::endl
               << "lmax_pot                           : " << lmax_pot() << std::endl;
            std::string reln[]  = {"valence relativity                 : ", "core relativity                    : "};
            relativity_t relt[] = {valence_relativity_, core_relativity_};
            for (int i = 0; i < 2; i++) {
                os << reln[i] << get_relativity(relt[i]) << std::endl;
            }
        } else {
            os << "total number of beta projectors    : " << unit_cell().mt_aw_basis_size() << std::endl
               << "precision_wf                       : " << cfg().parameters().precision_wf() << std::endl
               << "precision_hs                       : " << cfg().parameters().precision_hs() << std::endl;
        }
        os << "lmax_rf                            : " << unit_cell().lmax() << std::endl
           << "smearing type                      : " << cfg().parameters().smearing().c_str() << std::endl
           << "smearing width                     : " << smearing_width() << std::endl
           << "cyclic block size                  : " << cyclic_block_size() << std::endl
           << "|G+k| cutoff                       : " << gk_cutoff() << std::endl
           << "use_symmetry                       : " << std::boolalpha << use_symmetry() << std::endl
           << "so_correction                      : " << std::boolalpha << so_correction() << std::endl;

        std::string evsn[]     = {"standard eigen-value solver        : ", "generalized eigen-value solver     : "};
        la::ev_solver_t evst[] = {std_evp_solver().type(), gen_evp_solver().type()};

        for (int i = 0; i < 2; i++) {
            os << evsn[i] << evsm.at(evst[i]) << std::endl;
        }
        os << "diagonalization method             : " << cfg().iterative_solver().type() << std::endl;
        if (cfg().iterative_solver().type() != "exact") {
            os << "  number of steps                  : " << cfg().iterative_solver().num_steps() << std::endl
               << "  subspace size                    : " << cfg().iterative_solver().subspace_size() << std::endl
               << "  early restart ratio              : " << cfg().iterative_solver().early_restart() << std::endl;
        }
        os << "mixer                              : " << cfg().mixer().type() << std::endl
           << "  mixing beta                      : " << cfg().mixer().beta() << std::endl
           << "  max_history                      : " << cfg().mixer().max_history() << std::endl;
        if (!this->full_potential()) {
            os << "  use_hartree                      : " << std::boolalpha << cfg().mixer().use_hartree() << std::endl;
        }
        os << "processing unit                    : ";
        switch (processing_unit()) {
            case device_t::CPU: {
                os << "CPU" << std::endl;
                break;
            }
            case device_t::GPU: {
                os << "GPU" << std::endl;
                os << "number of devices                  : " << acc::num_devices() << std::endl;
                acc::print_device_info(0, os);
                break;
            }
        }
        os << std::endl
           << "spglib version: " << spg_get_major_version() << "." << spg_get_minor_version() << "."
           << spg_get_micro_version() << std::endl;
    }
    {
        rte::ostream os(out__, "info");
        unsigned int vmajor, vminor, vmicro;
        H5get_libversion(&vmajor, &vminor, &vmicro);
        os << "HDF5 version: " << vmajor << "." << vminor << "." << vmicro << std::endl;
    }
    {
        rte::ostream os(out__, "info");
        int vmajor, vminor, vmicro;
        xc_version(&vmajor, &vminor, &vmicro);
        os << "Libxc version: " << vmajor << "." << vminor << "." << vmicro << std::endl;
        os << xc_reference() << std::endl;
        os << xc_reference_doi() << std::endl;
    }
    {
        rte::ostream os(out__, "info");
        int i{1};
        os << std::endl << "XC functionals" << std::endl << hbar(14, '=') << std::endl;
        std::vector<double> weight(xc_functionals().size(), 1.0);

        /* Check if the weights are given and if the number of elements match the number of functionals. If empty, then default to 1.0
         */
        if ((xc_functionals_weight().size() != 0) && (xc_functionals_weight().size() != xc_functionals().size())) {
            RTE_THROW("The table containing the weight of each functional should have the same number of elements "
                      "than the xc_functionals parameter\n");
        }

        if (xc_functionals_weight().size() != 0) {
            weight = xc_functionals_weight();
        }

        for (auto& xc_label : xc_functionals()) {
#if defined(SIRIUS_USE_VDWXC)
            bool test = (xc_label == "XC_FUNC_VDWDF");
            test      = test || (xc_label == "XC_FUNC_VDWDF2");
            test      = test || (xc_label == "XC_FUNC_VDWDFCX");

            if (test) {
                os << i << ") " << xc_label << " : \n";
                os << "A. H. Larsen, et al, ";
                os << "Modelling Simul. Mater. Sci. Eng. 25, 065004 (2017) (10.1088/1361-651X/aa7320)\n" << std::endl;
                continue;
            }
#endif
            XC_functional xc(spfft<double>(), unit_cell().lattice_vectors(), xc_label, weight[i - 1], num_spins());
            os << i << ") " << xc_label << " : " << xc.name() << std::endl << xc.refs() << std::endl;
            i++;
        }
    }
    if (!full_potential()) {
        rte::ostream os(out__, "info");
        os << std::endl << "memory consumption" << std::endl << hbar(18, '=') << std::endl;
        /* volume of the Brillouin zone */
        double v0 = std::pow(twopi, 3) / unit_cell().omega();
        /* volume of the cutoff sphere for wave-functions */
        double v1 = fourpi * std::pow(gk_cutoff(), 3) / 3;
        /* volume of the cutoff sphere for density and potential */
        double v2 = fourpi * std::pow(pw_cutoff(), 3) / 3;
        /* volume of the cutoff sphere for coarse FFT grid */
        double v3 = fourpi * std::pow(2 * gk_cutoff(), 3) / 3;
        /* approximate number of G+k vectors */
        auto ngk = static_cast<size_t>(v1 / v0);
        if (gamma_point()) {
            ngk /= 2;
        }
        /* approximate number of G vectors */
        auto ng = static_cast<size_t>(v2 / v0);
        if (cfg().control().reduce_gvec()) {
            ng /= 2;
        }
        /* approximate number of coarse G vectors */
        auto ngc = static_cast<size_t>(v3 / v0);
        if (cfg().control().reduce_gvec()) {
            ngc /= 2;
        }
        os << "approximate number of G+k vectors        : " << ngk << std::endl
           << "approximate number of G vectors          : " << ng << std::endl
           << "approximate number of coarse G vectors   : " << ngc << std::endl;

        /* wave-functions + beta projectors */
        size_t nwf = num_bands() * num_spins() + unit_cell().mt_aw_basis_size();
        /* for Hubbard correction */
        if (this->hubbard_correction()) {
            nwf += 2 * (this->unit_cell().num_hubbard_wf().first + this->unit_cell().num_ps_atomic_wf().first);
        }

        size_t wf_size = ngk * nwf * 16;
        os << "approximate size of wave-function objects for each k-point: " << static_cast<int>(wf_size >> 20)
           << " Mb,  " << static_cast<int>((wf_size / comm_band().size()) >> 20) << " Mb/rank" << std::endl;

        /* number of simultaneously treated spin components */
        int num_sc = (num_mag_dims() == 3) ? 2 : 1;
        /* number of auxiliary basis functions */
        int num_phi = cfg().iterative_solver().subspace_size() * num_bands();
        /* memory consumption for Davidson:
           - wave-functions psi (num_bands x num_spin)
           - Hpsi and Spsi (num_bands * num_sc)
           - auxiliary basis phi (num_bands x num_sc) and also Hphi and Sphi of the same size
           - residuals (num_bands * num_sc)
           - beta-projectors (estimated as num_bands)

           Each wave-function is of size ngk

           TODO: add estimation of subspace matrix size (H_{ij} and S_{ij})
        */
        size_t tot_size = (num_bands() * num_spins() + 2 * num_bands() * num_sc + 3 * num_phi * num_sc +
                           num_bands() * num_sc + num_bands()) *
                          ngk * sizeof(std::complex<double>);
        os << "approximate memory consumption of Davidson solver: "
           << static_cast<int>((tot_size / comm_band().size()) >> 20) << " Mb/rank" << std::endl;

        if (unit_cell().augment()) {
            /* approximate size of local fraction of G vectors */
            size_t ngloc = std::max(static_cast<size_t>(1), ng / comm().size());
            /* upper limit of packed {xi,xi'} bete-projectors index */
            int nb = unit_cell().max_mt_basis_size() * (unit_cell().max_mt_basis_size() + 1) / 2;
            /* size of augmentation operator;
               factor 2 is needed for the estimation of GPU memory, as augmentation operator for two atom types
               will be stored on GPU and computation will be overlapped with transfer of the  next augmentation
               operator */
            // TODO: optimize generated_rho_aug() for less memory consumption
            size_t size_aug = nb * ngloc * sizeof(std::complex<double>);
            if (unit_cell().num_atom_types() > 1) {
                size_aug *= 2;
            }

            /* and two more arrays will be allocated in generate_rho_aug() with 1Gb maximum size each */
            size_t size1 = nb * ngloc * sizeof(std::complex<double>);
            size1        = std::min(size1, static_cast<size_t>(1 << 30));

            int max_atoms{0};
            for (int iat = 0; iat < unit_cell().num_atom_types(); iat++) {
                max_atoms = std::max(max_atoms, unit_cell().atom_type(iat).num_atoms());
            }
            size_t size2 = max_atoms * ngloc * sizeof(std::complex<double>);
            size2        = std::min(size2, static_cast<size_t>(1 << 30));

            size_aug += (size1 + size2);
            os << "approximate memory consumption of charge density augmentation: " << static_cast<int>(size_aug >> 20)
               << " Mb/rank" << std::endl;
        }
        /* FFT buffers of fine and coarse meshes */
        size_t size_fft = spfft<double>().local_slice_size() + spfft_coarse<double>().local_slice_size();
        size_fft *= sizeof(double);
        if (!gamma_point()) {
            size_fft *= 2;
        }
        os << "approximate memory consumption of FFT transforms: " << static_cast<int>(size_fft >> 20) << " Mb/rank"
           << std::endl;
    }
}

/// Check that symmetry operations map the lattice and the atoms to themselves with an error close to machine precision.
/** Sums over one G-vector of each star have an error of first order in the deviation from symmetry. */
static bool
is_symmetry_exact(Unit_cell const& uc__)
{
    double const eps{1e-11};
    auto const& a = uc__.lattice_vectors();
    for (int isym = 0; isym < uc__.symmetry().size(); isym++) {
        auto const& op = uc__.symmetry()[isym].spg_op;
        /* rotation of lattice vectors must conserve their scalar products */
        r3::matrix<double> R;
        for (int i : {0, 1, 2}) {
            for (int j : {0, 1, 2}) {
                R(i, j) = op.R(i, j);
            }
        }
        auto a1 = dot(a, R);
        auto m0 = dot(transpose(a), a);
        auto m1 = dot(transpose(a1), a1);
        for (int i : {0, 1, 2}) {
            for (int j : {0, 1, 2}) {
                if (std::abs(m1(i, j) - m0(i, j)) > eps * std::sqrt(m0(i, i) * m0(j, j))) {
                    return false;
                }
            }
        }
        for (int ia = 0; ia < uc__.num_atoms(); ia++) {
            auto v = dot(R, uc__.atom(ia).position()) + op.t - uc__.atom(op.sym_atom[ia]).position();
            for (int x : {0, 1, 2}) {
                v[x] -= std::round(v[x]);
            }
            if (dot(a, v).length() > eps) {
                return false;
            }
        }
    }
    return true;
}

/** The update of the lattice vectors or atomic positions has an impact on many quantities which have to be
    recomputed in the correct order. First, the unit cell is updated and the new reciprocal lattice vectors
    are obtained. Then the G-vectors are computed (if this is the first call to update()) or recomputed with a
    new reciprocal lattice, but without rebuilding a new list. On the first call the spfft objects are created
    after G-vectors. */
void
Simulation_context::update()
{
    PROFILE("sirius::Simulation_context::update");

    /* update unit cell (reciprocal lattice, etc.) */
    unit_cell().update();

    if (unit_cell().num_atoms()) {
        /* cache rotation symmetry matrices */
        int lmax = this->full_potential() ? std::max(this->lmax_pot(), this->lmax_rho())
                                          : std::max(2 * this->unit_cell().lmax(), 4);
        rotm_rlm_.resize(this->unit_cell().symmetry().size());
        rotm_ylm_.resize(this->unit_cell().symmetry().size());
        /* loop over crystal symmetries */
        #pragma omp parallel for
        for (int i = 0; i < this->unit_cell().symmetry().size(); i++) {
            /* compute Rlm rotation matrix */
            rotm_rlm_[i] = sht::rotation_matrix<double>(lmax, this->unit_cell().symmetry()[i].spg_op.euler_angles,
                                                        this->unit_cell().symmetry()[i].spg_op.proper);
            rotm_ylm_[i] = sht::rotation_matrix<std::complex<double>>(
                    lmax, this->unit_cell().symmetry()[i].spg_op.euler_angles,
                    this->unit_cell().symmetry()[i].spg_op.proper);
        }
    }

    /* create auxiliary mpi grid for symmetrization */
    auto make_mpi_grid_mt_sym = [](int na, int np) {
        std::vector<int> result;
        for (int ia = 1; ia <= na; ia++) {
            if (na % ia == 0 && np % ia == 0) {
                result = std::vector<int>({ia, np / ia});
            }
        }
        return result;
    };

    int max_na{0};
    for (int ic = 0; ic < unit_cell().num_atom_symmetry_classes(); ic++) {
        max_na = std::max(max_na, unit_cell().atom_symmetry_class(ic).num_atoms());
    }

    std::vector<std::shared_ptr<mpi::Grid>> mpi_grid_tmp(max_na + 1);

    mpi_grid_mt_sym_ = std::vector<std::shared_ptr<mpi::Grid>>(unit_cell().num_atom_symmetry_classes());

    for (int ic = 0; ic < unit_cell().num_atom_symmetry_classes(); ic++) {
        if (this->full_potential() || unit_cell().atom_symmetry_class(ic).atom_type().is_paw()) {
            int na = unit_cell().atom_symmetry_class(ic).num_atoms();
            if (mpi_grid_tmp[na] == nullptr) {
                auto r           = make_mpi_grid_mt_sym(na, this->comm().size());
                mpi_grid_tmp[na] = std::make_shared<mpi::Grid>(r, this->comm());
            }
            mpi_grid_mt_sym_[ic] = mpi_grid_tmp[na];
        }
    }

    /* get new reciprocal vector */
    auto rlv = unit_cell().reciprocal_lattice_vectors();

    auto spfft_pu = this->processing_unit() == device_t::CPU ? SPFFT_PU_HOST : SPFFT_PU_GPU;

    /* create a list of G-vectors for corase FFT grid; this is done only once,
       the next time only reciprocal lattice of the G-vectors is updated */
    if (!gvec_coarse_) {
        /* create list of coarse G-vectors */
        gvec_coarse_ = std::make_unique<fft::Gvec>(rlv, 2 * gk_cutoff(), comm(), cfg().control().reduce_gvec(),
                                                   cfg().control().spglib_tolerance());
        /* create FFT friendly partiton */
        gvec_coarse_fft_ = std::make_shared<fft::Gvec_fft>(*gvec_coarse_, comm_fft_coarse(), comm_ortho_fft_coarse());

        auto spl_z = fft::split_z_dimension(fft_coarse_grid_[2], comm_fft_coarse());

        /* SpFFT duplicates the communicator */
        std::lock_guard<std::recursive_mutex> lock(mpi::comm_mutex());

        /* create spfft buffer for coarse transform */
        spfft_grid_coarse_ = create_spfft_grid<spfft::Grid>(fft_coarse_grid_[0], fft_coarse_grid_[1],
                                                            fft_coarse_grid_[2], gvec_coarse_fft_->zcol_count(),
                                                            spl_z.local_size(), spfft_pu, -1, comm_fft_coarse());
#ifdef SIRIUS_USE_FP32
        spfft_grid_coarse_float_ = create_spfft_grid<spfft::GridFloat>(
                fft_coarse_grid_[0], fft_coarse_grid_[1], fft_coarse_grid_[2], gvec_coarse_fft_->zcol_count(),
                spl_z.local_size(), spfft_pu, -1, comm_fft_coarse());
#endif
        /* create spfft transformations */
        const auto fft_type_coarse = gvec_coarse().reduced() ? SPFFT_TRANS_R2C : SPFFT_TRANS_C2C;

        auto const& gv = gvec_coarse_fft_->gvec_array();

        /* create actual transform object */
        spfft_transform_coarse_.reset(new spfft::Transform(spfft_grid_coarse_->create_transform(
                spfft_pu, fft_type_coarse, fft_coarse_grid_[0], fft_coarse_grid_[1], fft_coarse_grid_[2],
                spl_z.local_size(), gvec_coarse_fft_->count(), SPFFT_INDEX_TRIPLETS, gv.at(memory_t::host))));
#ifdef SIRIUS_USE_FP32
        spfft_transform_coarse_float_.reset(new spfft::TransformFloat(spfft_grid_coarse_float_->create_transform(
                spfft_pu, fft_type_coarse, fft_coarse_grid_[0], fft_coarse_grid_[1], fft_coarse_grid_[2],
                spl_z.local_size(), gvec_coarse_fft_->count(), SPFFT_INDEX_TRIPLETS, gv.at(memory_t::host))));
#endif
    } else {
        gvec_coarse_->lattice_vectors(rlv);
    }

    /* create a list of G-vectors for dense FFT grid; G-vectors are divided between all available MPI ranks.*/
    if (!gvec_) {
        gvec_     = std::make_shared<fft::Gvec>(pw_cutoff(), *gvec_coarse_);
        gvec_fft_ = std::make_shared<fft::Gvec_fft>(*gvec_, comm_fft(), comm_ortho_fft());

        auto spl_z = fft::split_z_dimension(fft_grid_[2], comm_fft());

        /* SpFFT duplicates the communicator */
        std::lock_guard<std::recursive_mutex> lock(mpi::comm_mutex());

        /* create spfft buffer for fine-grained transform */
        spfft_grid_ = create_spfft_grid<spfft::Grid>(fft_grid_[0], fft_grid_[1], fft_grid_[2], gvec_fft_->zcol_count(),
                                                     spl_z.local_size(), spfft_pu, -1, comm_fft());
#if defined(SIRIUS_USE_FP32)
        spfft_grid_float_ =
                create_spfft_grid<spfft::GridFloat>(fft_grid_[0], fft_grid_[1], fft_grid_[2], gvec_fft_->zcol_count(),
                                                    spl_z.local_size(), spfft_pu, -1, comm_fft());
#endif
        const auto fft_type = gvec().reduced() ? SPFFT_TRANS_R2C : SPFFT_TRANS_C2C;

        auto const& gv = gvec_fft_->gvec_array();

        spfft_transform_.reset(new spfft::Transform(spfft_grid_->create_transform(
                spfft_pu, fft_type, fft_grid_[0], fft_grid_[1], fft_grid_[2], spl_z.local_size(), gvec_fft_->count(),
                SPFFT_INDEX_TRIPLETS, gv.at(memory_t::host))));
#if defined(SIRIUS_USE_FP32)
        spfft_transform_float_.reset(new spfft::TransformFloat(spfft_grid_float_->create_transform(
                spfft_pu, fft_type, fft_grid_[0], fft_grid_[1], fft_grid_[2], spl_z.local_size(), gvec_fft_->count(),
                SPFFT_INDEX_TRIPLETS, gv.at(memory_t::host))));
#endif

        /* copy G-vectors to GPU; this is done once because Miller indices of G-vectors
           do not change during the execution */
        switch (this->processing_unit()) {
            case device_t::CPU: {
                break;
            }
            case device_t::GPU: {
                gvec_coord_ = mdarray<int, 2>({gvec().count(), 3}, mdarray_label("gvec_coord_"));
                #pragma omp parallel for schedule(static)
                for (int igloc = 0; igloc < gvec().count(); igloc++) {
                    auto G = gvec().gvec(gvec_index_t::local(igloc));
                    for (int x : {0, 1, 2}) {
                        gvec_coord_(igloc, x) = G[x];
                    }
                }
                gvec_coord_.allocate(memory_t::device).copy_to(memory_t::device);
                break;
            }
        }
    } else {
        gvec_->lattice_vectors(rlv);
    }

    /* After each update of the lattice vectors we might get a different set of G-vector shells.
     * Always update the mapping between the canonical FFT distribution and "local G-shells"
     * distribution which is used in symmetriezation of lattice periodic functions. */
    gvec_sym_ = std::make_unique<fft::Gvec_sym>(gvec());

    /* check symmetry of G-vectors */
    if (unit_cell().num_atoms() != 0 && use_symmetry() && cfg().control().verification() >= 1) {
        check_gvec(gvec(), unit_cell().symmetry());
        if (!full_potential()) {
            check_gvec(gvec_coarse(), unit_cell().symmetry());
        }
        check_gvec(*gvec_sym_, unit_cell().symmetry());
    }

    /* check if FFT grid is OK; this check is especially needed if the grid is set as external parameter */
    if (cfg().control().verification() >= 0) {
        Omp_exception eptr;
        #pragma omp parallel for
        for (int igloc = 0; igloc < gvec().count(); igloc++) {
            int ig = gvec().offset() + igloc;

            eptr.run([&]() {
                auto gv = gvec().gvec(gvec_index_t::local(igloc));
                /* check limits */
                for (int x : {0, 1, 2}) {
                    auto limits = fft_grid().limits(x);
                    /* check boundaries */
                    if (gv[x] < limits.first || gv[x] > limits.second) {
                        std::stringstream s;
                        s << "G-vector is outside of grid limits\n"
                          << "  G: " << gv << ", length: " << gvec().gvec_cart(gvec_index_t::global(ig)).length()
                          << "\n"
                          << "  FFT grid limits: " << fft_grid().limits(0).first << " " << fft_grid().limits(0).second
                          << " " << fft_grid().limits(1).first << " " << fft_grid().limits(1).second << " "
                          << fft_grid().limits(2).first << " " << fft_grid().limits(2).second << "\n"
                          << "  FFT grid is not compatible with G-vector cutoff (" << this->pw_cutoff() << ")";
                        RTE_THROW(s);
                    }
                }
            });
        }
        eptr.rethrow();
    }

    if (unit_cell().num_atoms() && this->num_mag_dims()) {
        init_atoms_to_grid_idx(cfg().control().rmt_max());
    }

    std::pair<int, int> limits(0, 0);
    for (int x : {0, 1, 2}) {
        limits.first  = std::min(limits.first, fft_grid().limits(x).first);
        limits.second = std::max(limits.second, fft_grid().limits(x).second);
    }

    /* recompute phase factors for atoms */
    phase_factors_ =
            mdarray<std::complex<double>, 3>({3, index_range(limits.first, limits.second + 1), unit_cell().num_atoms()},
                                             mdarray_label("phase_factors_"));
    #pragma omp parallel for
    for (int i = limits.first; i <= limits.second; i++) {
        for (int ia = 0; ia < unit_cell().num_atoms(); ia++) {
            auto pos = unit_cell().atom(ia).position();
            for (int x : {0, 1, 2}) {
                phase_factors_(x, i, ia) = std::exp(std::complex<double>(0.0, twopi * (i * pos[x])));
            }
        }
    }

    /* recompute phase factors for atom types */
    phase_factors_t_ = mdarray<std::complex<double>, 2>({gvec().count(), unit_cell().num_atom_types()});
    #pragma omp parallel for schedule(static)
    for (int igloc = 0; igloc < gvec().count(); igloc++) {
        /* global index of G-vector */
        int ig = gvec().offset() + igloc;
        for (int iat = 0; iat < unit_cell().num_atom_types(); iat++) {
            std::complex<double> z(0, 0);
            for (int ia = 0; ia < unit_cell().atom_type(iat).num_atoms(); ia++) {
                z += gvec_phase_factor(ig, unit_cell().atom_type(iat).atom_id(ia));
            }
            phase_factors_t_(igloc, iat) = z;
        }
    }

    if (use_symmetry()) {
        sym_phase_factors_ = mdarray<std::complex<double>, 3>(
                {3, index_range(limits.first, limits.second + 1), unit_cell().symmetry().size()});

        #pragma omp parallel for
        for (int i = limits.first; i <= limits.second; i++) {
            for (int isym = 0; isym < unit_cell().symmetry().size(); isym++) {
                auto t = unit_cell().symmetry()[isym].spg_op.t;
                for (int x : {0, 1, 2}) {
                    sym_phase_factors_(x, i, isym) = std::exp(std::complex<double>(0.0, twopi * (i * t[x])));
                }
            }
        }
        symmetry_pw_table_.reset();
        symmetry_rg_table_.reset();
        exact_symmetry_ = is_symmetry_exact(unit_cell());
        if (this->comm().size() == 1 && this->num_mag_dims() != 3 && unit_cell().symmetry().size() > 1) {
            symmetry_pw_table_ = std::make_unique<Symmetry_pw_table>(unit_cell().symmetry(), gvec_sym(),
                                                                     sym_phase_factors_, this->num_mag_dims());
            if (!full_potential()) {
                symmetry_rg_table_ = std::make_unique<Symmetry_rg_table>(
                        unit_cell().symmetry(), std::array<int, 3>{fft_grid()[0], fft_grid()[1], fft_grid()[2]});
                /* one operation of order 2 leaves a little more than half of the points */
                if (3 * static_cast<size_t>(symmetry_rg_table_->num_groups()) >
                            2 * static_cast<size_t>(fft_grid().num_points()) ||
                    symmetry_rg_table_->num_groups() == 0) {
                    symmetry_rg_table_.reset();
                }
            }
        }
    }

    switch (this->processing_unit()) {
        case device_t::CPU: {
            break;
        }
        case device_t::GPU: {
            gvec_->gvec_tp().allocate(memory_t::device).copy_to(memory_t::device);
            break;
        }
    }

    /* create or update radial integrals */
    if (!full_potential()) {
        /* find the new maximum length of G-vectors */
        double new_pw_cutoff{this->pw_cutoff()};
        for (int igloc = 0; igloc < gvec().count(); igloc++) {
            new_pw_cutoff = std::max(new_pw_cutoff, gvec().gvec_len(gvec_index_t::local(igloc)));
        }
        gvec().comm().allreduce<double, mpi::op_t::max>(&new_pw_cutoff, 1);
        /* estimate new G+k-vectors cutoff */
        double new_gk_cutoff = this->gk_cutoff();
        if (new_pw_cutoff > this->pw_cutoff()) {
            new_gk_cutoff += (new_pw_cutoff - this->pw_cutoff());
        }

        /* radial integrals with pw_cutoff */
        if (!ri_.aug_ || ri_.aug_->qmax() < new_pw_cutoff) {
            ri_.aug_ = std::make_unique<Radial_integrals_aug<false>>(unit_cell(), new_pw_cutoff,
                                                                     cfg().settings().nprii_aug(), cb_.aug_ri_);
        }

        if (!ri_.aug_djl_ || ri_.aug_djl_->qmax() < new_pw_cutoff) {
            ri_.aug_djl_ = std::make_unique<Radial_integrals_aug<true>>(unit_cell(), new_pw_cutoff,
                                                                        cfg().settings().nprii_aug(), cb_.aug_ri_djl_);
        }

        if (!ri_.ps_core_ || ri_.ps_core_->qmax() < new_pw_cutoff) {
            ri_.ps_core_ = std::make_unique<Radial_integrals_rho_core_pseudo<false>>(
                    unit_cell(), new_pw_cutoff, cfg().settings().nprii_rho_core(), cb_.rhoc_ri_);
        }

        if (!ri_.ps_core_djl_ || ri_.ps_core_djl_->qmax() < new_pw_cutoff) {
            ri_.ps_core_djl_ = std::make_unique<Radial_integrals_rho_core_pseudo<true>>(
                    unit_cell(), new_pw_cutoff, cfg().settings().nprii_rho_core(), cb_.rhoc_ri_djl_);
        }

        if (!ri_.ps_rho_ || ri_.ps_rho_->qmax() < new_pw_cutoff) {
            ri_.ps_rho_ = std::make_unique<Radial_integrals_rho_pseudo>(unit_cell(), new_pw_cutoff, 20, cb_.ps_rho_ri_);
        }

        if (!ri_.vloc_ || ri_.vloc_->qmax() < new_pw_cutoff) {
            ri_.vloc_ = std::make_unique<Radial_integrals_vloc<false>>(unit_cell(), new_pw_cutoff,
                                                                       cfg().settings().nprii_vloc(), cb_.vloc_ri_);
        }

        if (!ri_.vloc_djl_ || ri_.vloc_djl_->qmax() < new_pw_cutoff) {
            ri_.vloc_djl_ = std::make_unique<Radial_integrals_vloc<true>>(
                    unit_cell(), new_pw_cutoff, cfg().settings().nprii_vloc(), cb_.vloc_ri_djl_);
        }

        /* radial integrals with pw_cutoff */
        if (!ri_.beta_ || ri_.beta_->qmax() < new_gk_cutoff) {
            ri_.beta_ = std::make_unique<Radial_integrals_beta<false>>(unit_cell(), new_gk_cutoff,
                                                                       cfg().settings().nprii_beta(), cb_.beta_ri_);
            if (env::print_checksum()) {
                print_checksum("beta_ri", ri_.beta_->checksum(), RTE_OUT(this->out()));
            }
        }

        if (!ri_.beta_djl_ || ri_.beta_djl_->qmax() < new_gk_cutoff) {
            ri_.beta_djl_ = std::make_unique<Radial_integrals_beta<true>>(
                    unit_cell(), new_gk_cutoff, cfg().settings().nprii_beta(), cb_.beta_ri_djl_);
        }

        auto idxr_wf = [&](int iat) -> radial_functions_index const& {
            return unit_cell().atom_type(iat).indexr_wfs();
        };

        auto ps_wf = [&](int iat, int i) -> Spline<double> const& {
            return unit_cell().atom_type(iat).ps_atomic_wf(i).f;
        };

        if (!ri_.ps_atomic_wf_ || ri_.ps_atomic_wf_->qmax() < new_gk_cutoff) {
            ri_.ps_atomic_wf_ = std::make_unique<Radial_integrals_atomic_wf<false>>(
                    unit_cell(), new_gk_cutoff, 20, idxr_wf, ps_wf, cb_.ps_atomic_wf_ri_);
        }

        if (!ri_.ps_atomic_wf_djl_ || ri_.ps_atomic_wf_djl_->qmax() < new_gk_cutoff) {
            ri_.ps_atomic_wf_djl_ = std::make_unique<Radial_integrals_atomic_wf<true>>(
                    unit_cell(), new_gk_cutoff, 20, idxr_wf, ps_wf, cb_.ps_atomic_wf_ri_djl_);
        }

        for (int iat = 0; iat < unit_cell().num_atom_types(); iat++) {
            if (unit_cell().atom_type(iat).augment() && unit_cell().atom_type(iat).num_atoms() > 0) {
                augmentation_op_[iat] = std::make_unique<Augmentation_operator>(unit_cell().atom_type(iat), gvec(),
                                                                                *ri_.aug_, *ri_.aug_djl_);
                augmentation_op_[iat]->generate_pw_coeffs();
                if (symmetry_stars() && this->processing_unit() == device_t::CPU) {
                    augmentation_op_[iat]->sum().set_stars(*symmetry_stars(), unit_cell().symmetry(), rotm_rlm());
                }
            } else {
                augmentation_op_[iat] = nullptr;
            }
        }
    }

    if (full_potential()) {
        theta_ = init_step_function(this->unit_cell(), this->gvec(), this->gvec_fft(), this->phase_factors_t(),
                                    *this->spfft_transform_);
    }

    auto save_config = env::save_config();
    if (save_config.size() && this->comm().rank() == 0) {
        std::string name;
        if (save_config == "all") {
            static std::atomic<int> count{0};
            std::stringstream s;
            s << "sirius" << std::setfill('0') << std::setw(6) << count++ << ".json";
            name = s.str();
        } else {
            name = save_config;
        }
        std::ofstream fi(name, std::ofstream::out | std::ofstream::trunc);
        auto conf_dict = this->serialize();
        fi << conf_dict.dump(4);
    }
}

void
Simulation_context::create_storage_file(std::string name__) const
{
    if (!initialized_) {
        RTE_THROW("Simulation_context must be initialized first");
    }
    if (comm_.rank() == 0) {
        /* create new hdf5 file */
        HDF5_tree fout(name__, hdf5_access_t::truncate);
        fout.create_node("parameters");
        fout.create_node("density");
        fout.create_node("magnetization");

        for (int j = 0; j < num_mag_dims(); j++) {
            fout["magnetization"].create_node(j);
        }

        fout["parameters"].write("num_spins", num_spins());
        fout["parameters"].write("num_mag_dims", num_mag_dims());
        fout["parameters"].write("num_bands", num_bands());

        mdarray<int, 2> gv({3, gvec().num_gvec()});
        for (int ig = 0; ig < gvec().num_gvec(); ig++) {
            auto G = gvec().gvec(gvec_index_t::global(ig));
            for (int x : {0, 1, 2}) {
                gv(x, ig) = G[x];
            }
        }
        fout["parameters"].write("num_gvec", gvec().num_gvec());
        fout["parameters"].write("gvec", gv);

        fout.create_node("unit_cell");
        fout["unit_cell"].create_node("atoms");
        fout["unit_cell"].create_node("atom_types");
        for (int ia = 0; ia < unit_cell().num_atoms(); ia++) {
            fout["unit_cell"]["atoms"].create_node(ia);
            fout["unit_cell"]["atoms"][ia].write("mt_basis_size", unit_cell().atom(ia).mt_basis_size());
        }
        for (int iat = 0; iat < unit_cell().num_atom_types(); iat++) {
            fout["unit_cell"]["atom_types"].create_node(iat);
            fout["unit_cell"]["atom_types"][iat].write("config", unit_cell().atom_type(iat).serialize().dump());
        }
        auto config = this->serialize()["config"];
        config.erase("locked");
        config["control"].erase("mpi_grid_dims");
        config["control"].erase("fft_mode");
        config["control"].erase("gen_evp_solver_name");
        config["control"].erase("std_evp_solver_name");
        config["settings"].erase("fft_grid_size");
        fout.write("config", config.dump());
    }
    comm_.barrier();
}

void
Simulation_context::generate_phase_factors(int iat__, mdarray<std::complex<double>, 2>& phase_factors__) const
{
    PROFILE("sirius::Simulation_context::generate_phase_factors");
    int na = unit_cell().atom_type(iat__).num_atoms();
    switch (processing_unit_) {
        case device_t::CPU: {
            #pragma omp parallel for
            for (int igloc = 0; igloc < gvec().count(); igloc++) {
                const int ig = gvec().offset() + igloc;
                for (int i = 0; i < na; i++) {
                    int ia                    = unit_cell().atom_type(iat__).atom_id(i);
                    phase_factors__(igloc, i) = gvec_phase_factor(ig, ia);
                }
            }
            break;
        }
        case device_t::GPU: {
#if defined(SIRIUS_GPU)
            generate_phase_factors_gpu(gvec().count(), na, gvec_coord().at(memory_t::device),
                                       unit_cell().atom_coord(iat__).at(memory_t::device),
                                       phase_factors__.at(memory_t::device));
#endif
            break;
        }
    }
}

void
Simulation_context::init_atoms_to_grid_idx(double R__)
{
    PROFILE("sirius::Simulation_context::init_atoms_to_grid_idx");

    auto Rmt = unit_cell().find_mt_radii(1, true);

    double R{0};
    for (auto e : Rmt) {
        R = std::max(e, R);
    }

    // double R = R__;

    atoms_to_grid_idx_.resize(unit_cell().num_atoms());

    r3::vector<double> delta(1.0 / spfft<double>().dim_x(), 1.0 / spfft<double>().dim_y(),
                             1.0 / spfft<double>().dim_z());

    const int z_off = spfft<double>().local_z_offset();
    r3::vector<int> grid_beg(0, 0, z_off);
    r3::vector<int> grid_end(spfft<double>().dim_x(), spfft<double>().dim_y(),
                             z_off + spfft<double>().local_z_length());
    std::vector<r3::vector<double>> verts_cart{{-R, -R, -R}, {R, -R, -R}, {-R, R, -R}, {R, R, -R},
                                               {-R, -R, R},  {R, -R, R},  {-R, R, R},  {R, R, R}};

    auto bounds_box = [&](r3::vector<double> pos) {
        std::vector<r3::vector<double>> verts;

        /* pos is a position of atom */
        for (auto v : verts_cart) {
            verts.push_back(pos + unit_cell().get_fractional_coordinates(v));
        }

        std::pair<r3::vector<int>, r3::vector<int>> bounds_ind;

        for (int x : {0, 1, 2}) {
            std::sort(verts.begin(), verts.end(),
                      [x](r3::vector<double>& a, r3::vector<double>& b) { return a[x] < b[x]; });
            bounds_ind.first[x]  = std::max(static_cast<int>(verts[0][x] / delta[x]) - 1, grid_beg[x]);
            bounds_ind.second[x] = std::min(static_cast<int>(verts[5][x] / delta[x]) + 1, grid_end[x]);
        }

        return bounds_ind;
    };

    #pragma omp parallel for
    for (int ia = 0; ia < unit_cell().num_atoms(); ia++) {

        std::vector<std::pair<int, double>> atom_to_ind_map;

        for (int t0 = -1; t0 <= 1; t0++) {
            for (int t1 = -1; t1 <= 1; t1++) {
                for (int t2 = -1; t2 <= 1; t2++) {
                    auto pos = unit_cell().atom(ia).position() + r3::vector<double>(t0, t1, t2);

                    /* find the small box around this atom */
                    auto box = bounds_box(pos);

                    for (int j0 = box.first[0]; j0 < box.second[0]; j0++) {
                        for (int j1 = box.first[1]; j1 < box.second[1]; j1++) {
                            for (int j2 = box.first[2]; j2 < box.second[2]; j2++) {
                                auto v = pos - r3::vector<double>(delta[0] * j0, delta[1] * j1, delta[2] * j2);
                                auto r = unit_cell().get_cartesian_coordinates(v).length();
                                if (r < Rmt[unit_cell().atom(ia).type_id()]) {
                                    auto ir = fft_grid_.index_by_coord(j0, j1, j2 - z_off);
                                    atom_to_ind_map.push_back({ir, r});
                                }
                            }
                        }
                    }
                }
            }
        }

        atoms_to_grid_idx_[ia] = std::move(atom_to_ind_map);
    }
}

void
Simulation_context::init_comm()
{
    PROFILE("sirius::Simulation_context::init_comm");

    /* check MPI grid dimensions and set a default grid if needed */
    if (!mpi_grid_dims().size()) {
        mpi_grid_dims({1, 1});
    }
    if (mpi_grid_dims().size() != 2) {
        std::stringstream s;
        auto g = mpi_grid_dims();
        s << "MPI grid for band parallelization " << g << " is not 2D";
        RTE_THROW(s);
    }

    const int npr = mpi_grid_dims()[0];
    const int npc = mpi_grid_dims()[1];
    const int npb = npr * npc;
    if (npb <= 0) {
        std::stringstream s;
        s << "wrong mpi grid dimensions : " << npr << " " << npc;
        RTE_THROW(s);
    }
    const int npk = comm_.size() / npb;
    if (npk * npb != comm_.size()) {
        std::stringstream s;
        s << "Can't divide " << comm_.size() << " ranks into groups of size " << npb;
        RTE_THROW(s);
    }

    /* create k- and band- communicators */
    if (comm_k_.is_null() && comm_band_.is_null()) {
        comm_band_ = comm_.split(comm_.rank() / npb);
        comm_k_    = comm_.split(comm_.rank() % npb);
    }

    /* setup MPI grid */
    mpi_grid_ = std::make_unique<mpi::Grid>(std::vector<int>({npr, npc}), comm_band_);

    /* here we know the number of ranks for band parallelization */

    /* if we have multiple ranks per node and band parallelization, switch to parallel FFT for coarse mesh */
    if ((npr == npb) || (mpi::num_ranks_per_node() > acc::num_devices() && comm_band().size() > 1)) {
        cfg().control().fft_mode("parallel");
    }

    /* create communicator, orthogonal to comm_fft_coarse */
    comm_ortho_fft_coarse_ = comm().split(comm_fft_coarse().rank());
}

Simulation_context::Simulation_context(std::string const& str__, mpi::Communicator const& comm__)
    : comm_(comm__)
{
    init_common();
    if (!is_json_string(str__) && isHDF5(str__)) {
        HDF5_tree fin(str__, hdf5_access_t::read_only);
        std::string json_string;
        fin.read("config", json_string);
        auto dict = read_json_from_file_or_string(json_string);
        for (auto& e : dict["unit_cell"]["atom_types"]) {
            auto label                             = e.get<std::string>();
            dict["unit_cell"]["atom_files"][label] = "";
        }
        import(dict);
        unit_cell_->import(cfg().unit_cell());

        /* need to set type of calculation before parsing species */
        this->electronic_structure_method(cfg().parameters().electronic_structure_method());
        for (int iat = 0; iat < unit_cell_->num_atom_types(); iat++) {
            fin["unit_cell"]["atom_types"][iat].read("config", json_string);
            unit_cell_->atom_type(iat).read_input(json_string);
        }
    } else {
        import(str__);
        unit_cell_->import(cfg().unit_cell());
    }
}

nlohmann::json
Simulation_context::serialize() const
{
    nlohmann::json dict;
    dict["config"] = cfg().dict();
    bool const cart_pos{false};
    dict["config"]["unit_cell"] = unit_cell().serialize(cart_pos);
    auto fftgrid                = {spfft_transform_coarse_->dim_x(), spfft_transform_coarse_->dim_y(),
                                   spfft_transform_coarse_->dim_z()};
    dict["fft_coarse_grid"]     = fftgrid;
    dict["mpi_grid"]            = mpi_grid_dims();
    dict["omega"]               = unit_cell().omega();
    dict["chemical_formula"]    = unit_cell().chemical_formula();
    dict["num_atoms"]           = unit_cell().num_atoms();
    return dict;
}

} // namespace sirius
