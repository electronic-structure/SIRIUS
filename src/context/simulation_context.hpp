/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file simulation_context.hpp
 *
 *  \brief Contains definition and implementation of Simulation_context class.
 */

#ifndef __SIMULATION_CONTEXT_HPP__
#define __SIMULATION_CONTEXT_HPP__

#include <memory>
#include <spla/context.hpp>
#include <spla/spla.hpp>

#include "simulation_parameters.hpp"
#include "xc_callback.hpp"
#include "core/hdf5_tree.hpp"
#include "core/fft/fft.hpp"
#include "core/mpi/mpi_grid.hpp"
#include "core/acc/acc.hpp"
#include "core/la/blacs_grid.hpp"
#include "core/la/eigensolver.hpp"
#include "core/env/env.hpp"
#include "core/time_tools.hpp"
#include "core/system_tools.hpp"
#include "radial/radial_integrals.hpp"
#include "density/augmentation_operator.hpp"
#include "lapw/step_function.hpp"
#include "symmetry/symmetry_pw_table.hpp"
#include "symmetry/symmetry_rg_table.hpp"

#ifdef SIRIUS_GPU
extern "C" void
generate_phase_factors_gpu(int num_gvec_loc__, int num_atoms__, int const* gvec__, double const* atom_pos__,
                           std::complex<double>* phase_factors__);
#endif

namespace sirius {

/// Print memory consumption.
/** Report virtual memory high-water mark (VmHWM), virtual memory resident set size (VmRSS), and (if present)
 *  free GPU memory. */
template <typename OUT>
void
print_memory_usage(OUT&& out__, std::string file_and_line__ = "")
{
    if (!env::print_memory_usage()) {
        return;
    }

    auto res = get_proc_status();

    std::stringstream s;
    s << "rank" << std::setfill('0') << std::setw(4) << mpi::Communicator::world().rank();
    out__ << "[" << s.str() << " at " << file_and_line__ << "] "
          << "VmHWM: " << (res.VmHWM >> 20) << " Mb, "
          << "VmRSS: " << (res.VmRSS >> 20) << " Mb";

    if (acc::num_devices() > 0) {
        size_t gpu_mem = acc::get_free_mem();
        out__ << ", free GPU memory: " << (gpu_mem >> 20) << " Mb";
    }
    out__ << std::endl;
}

/// Store all callback functions in one place.
struct callback_functions_t
{
    /// External XC evaluator and optional fixed point quadrature.
    xc_callback_t external_xc_{nullptr};
    bool external_xc_spinor_{false};
    std::shared_ptr<xc_point_set_t const> external_xc_points_;
    xc_callback_t external_xc_geometry_{nullptr};
    xc_quadrature_pullback_t external_xc_pullback_{nullptr};

    /// Callback function provided by the host code to compute radial integrals of beta projectors.
    std::function<void(int, double, double*, int)> beta_ri_{nullptr};

    /// Callback function provided by the host code to compute radial integrals of beta projectors with
    /// derivatives of spherical Bessel functions.
    std::function<void(int, double, double*, int)> beta_ri_djl_{nullptr};

    /// Callback function provided by the host code to compute radial integrals of augmentation operator.
    std::function<void(int, double, double*, int, int)> aug_ri_{nullptr};

    /// Callback function provided by the host code to compute radial integrals of augmentation operator with
    /// derivatives of spherical Bessel functions.
    std::function<void(int, double, double*, int, int)> aug_ri_djl_{nullptr};

    /// Callback function provided by the host code to compute radial integrals of pseudo core charge density.
    std::function<void(int, int, double*, double*)> rhoc_ri_{nullptr};

    /// Callback function provided by the host code to compute radial integrals of pseudo core charge density with
    /// derivatives of spherical Bessel functions.
    std::function<void(int, int, double*, double*)> rhoc_ri_djl_{nullptr};

    /// Callback function provided by the host code to compute radial integrals of pseudo charge density.
    std::function<void(int, int, double*, double*)> ps_rho_ri_{nullptr};

    /// Callback function provided by the host code to compute radial integrals of pseudo atomic wave-functions.
    std::function<void(int, double, double*, int)> ps_atomic_wf_ri_{nullptr};

    /// Callback function provided by the host code to compute radial integrals of pseudo atomic wave-functions with
    /// derivatives of spherical Bessel functions.
    std::function<void(int, double, double*, int)> ps_atomic_wf_ri_djl_{nullptr};

    /// Callback function to compute radial integrals of local potential.
    std::function<void(int, int, double*, double*)> vloc_ri_{nullptr};

    /// Callback function to compute radial integrals of local potential with derivatives of spherical Bessel functions.
    std::function<void(int, int, double*, double*)> vloc_ri_djl_{nullptr};

    /// Callback function to compute band occupancies.
    std::function<void(void)> band_occ_{nullptr};

    /// Callback function to compute effective potential.
    std::function<void(void)> veff_{nullptr};
};

/// Store all radial integrals in one place.
struct radial_integrals_t
{
    /// Radial integrals of beta-projectors.
    std::unique_ptr<Radial_integrals_beta<false>> beta_;

    /// Radial integrals of beta-projectors with derivatives of spherical Bessel functions.
    std::unique_ptr<Radial_integrals_beta<true>> beta_djl_;

    /// Radial integrals of augmentation operator.
    std::unique_ptr<Radial_integrals_aug<false>> aug_;

    /// Radial integrals of augmentation operator with derivatives of spherical Bessel functions.
    std::unique_ptr<Radial_integrals_aug<true>> aug_djl_;

    /// Radial integrals of atomic wave-functions.
    std::unique_ptr<Radial_integrals_atomic_wf<false>> ps_atomic_wf_;

    /// Radial integrals of atomic wave-functions with derivatives of spherical Bessel functions.
    std::unique_ptr<Radial_integrals_atomic_wf<true>> ps_atomic_wf_djl_;

    /// Radial integrals of pseudo-core charge density.
    std::unique_ptr<Radial_integrals_rho_core_pseudo<false>> ps_core_;

    /// Radial integrals of pseudo-core charge density with derivatives of spherical Bessel functions.
    std::unique_ptr<Radial_integrals_rho_core_pseudo<true>> ps_core_djl_;

    /// Radial integrals of total pseudo-charge density.
    std::unique_ptr<Radial_integrals_rho_pseudo> ps_rho_;

    /// Radial integrals of the local part of pseudopotential.
    std::unique_ptr<Radial_integrals_vloc<false>> vloc_;

    /// Radial integrals of the local part of pseudopotential with derivatives of spherical Bessel functions.
    std::unique_ptr<Radial_integrals_vloc<true>> vloc_djl_;
};

/// Simulation context is a set of parameters and objects describing a single simulation.
/** The order of initialization of the simulation context is the following: first, the default parameter
    values are set in the constructor, then (optionally) import() method is called and the parameters are
    overwritten with the those from the input file, and finally, the user sets the values with setter metods.
    Then the unit cell can be populated and the context can be initialized. */
class Simulation_context : public Simulation_parameters
{
  private:
    /// Communicator for this simulation.
    mpi::Communicator const& comm_;

    /// Communicator that is used to split k-points.
    mpi::Communicator comm_k_;

    /// Communicator that is used for parallelisation of wave-functions and diagonalsiation.
    mpi::Communicator comm_band_;

    /// Auxiliary communicator for the coarse-grid FFT transformation.
    mpi::Communicator comm_ortho_fft_coarse_;

    /// Unit cell of the simulation.
    std::unique_ptr<Unit_cell> unit_cell_;

    /// MPI grid for this simulation.
    std::unique_ptr<mpi::Grid> mpi_grid_;

    /// 2D BLACS grid for distributed eigen-solver and related linear algebra operations.
    /** In case of a sequential eigen-solver this BLACS grid is trivial 1x1 with the self-communicator */
    std::unique_ptr<la::BLACS_grid> blacs_grid_;

    /// 2D BLACS grid for the entire MPI grid of the band parallelisation.
    /** This grid is used by COSTA data reshuffling in the construction of the LAPW wave functions and
     *  application of the LAPW Hamiltonian and overlap matrices. */
    std::unique_ptr<la::BLACS_grid> blacs_grid_band_;

    /// Grid descriptor for the fine-grained FFT transform.
    fft::Grid fft_grid_;

    /// Fine-grained FFT for density and potential.
    /** This is the FFT driver to transform periodic functions such as density and potential on the fine-grained
     *  FFT grid. The transformation is parallel. */
    std::unique_ptr<spfft::Transform> spfft_transform_;
    /// SpFFT grid object.
    std::unique_ptr<spfft::Grid> spfft_grid_;
#if defined(SIRIUS_USE_FP32)
    std::unique_ptr<spfft::TransformFloat> spfft_transform_float_;
    std::unique_ptr<spfft::GridFloat> spfft_grid_float_;
#endif

    /// Grid descriptor for the coarse-grained FFT transform.
    fft::Grid fft_coarse_grid_;

    /// Coarse-grained FFT for application of local potential and density summation.
    std::unique_ptr<spfft::Transform> spfft_transform_coarse_;
    std::unique_ptr<spfft::Grid> spfft_grid_coarse_;
#if defined(SIRIUS_USE_FP32)
    std::unique_ptr<spfft::TransformFloat> spfft_transform_coarse_float_;
    std::unique_ptr<spfft::GridFloat> spfft_grid_coarse_float_;
#endif

    /// G-vectors within the Gmax cutoff.
    std::shared_ptr<fft::Gvec> gvec_;

    std::shared_ptr<fft::Gvec_fft> gvec_fft_;

    /// G-vectors within the 2 * |Gmax^{WF}| cutoff.
    std::shared_ptr<fft::Gvec> gvec_coarse_;

    std::shared_ptr<fft::Gvec_fft> gvec_coarse_fft_;

    std::shared_ptr<fft::Gvec_sym> gvec_sym_;

    /// Creation time of the parameters.
    timeval start_time_;

    /// A tag string based on the the starting time.
    std::string start_time_tag_;

    /// 1D phase factors for each atom coordinate and G-vector index.
    mdarray<std::complex<double>, 3> phase_factors_;

    /// 1D phase factors of the symmetry operations.
    mdarray<std::complex<double>, 3> sym_phase_factors_;

    /// Table for the symmetrization of plane-wave coefficients; empty if it is not applicable.
    std::unique_ptr<Symmetry_pw_table> symmetry_pw_table_;

    /// Atoms and lattice are symmetric to nearly machine precision, not only within the tolerance of spglib.
    bool exact_symmetry_{false};

    /// Equivalent points of the regular grid; empty if they are not used.
    std::unique_ptr<Symmetry_rg_table> symmetry_rg_table_;

    /// Phase factors for atom types.
    mdarray<std::complex<double>, 2> phase_factors_t_;

    /// Keep beta-projectors of all atoms in memory.
    bool store_beta_projectors_{true};

    /// Lattice coordinats of G-vectors in a GPU-friendly ordering.
    mdarray<int, 2> gvec_coord_;

    /// Volume of the initial unit cell.
    /** This is needed to estimate the new cutoff for radial integrals. */
    double omega0_;

    /// Initial lattice vectors.
    r3::matrix<double> lattice_vectors0_;

    /// List of real-space point indices for each of the atoms.
    std::vector<std::vector<std::pair<int, double>>> atoms_to_grid_idx_;

    /// Step function in real-space and reciprocal domains.
    step_function_t theta_;

    /// Augmentation operator for each atom type.
    /** The augmentation operator is used by Density, Potential, Q_operator, and Non_local_functor classes. */
    std::vector<std::unique_ptr<Augmentation_operator>> augmentation_op_;

    /// Standard eigen-value problem solver.
    std::unique_ptr<la::Eigensolver> std_evp_solver_;

    /// Generalized eigen-value problem solver.
    std::unique_ptr<la::Eigensolver> gen_evp_solver_;

    /// Type of host memory (pagable or page-locked) for the arrays that participate in host-to-device memory copy.
    memory_t host_memory_t_{memory_t::none};

    /// SPLA library context.
    /** Context is mutable to allow SPLA library to change it. */
    mutable std::shared_ptr<::spla::Context> spla_ctx_{new ::spla::Context{SPLA_PU_HOST}};

    std::ostream* output_stream_{nullptr};
    /// Stream for the suppressed output; each simulation has its own, because a stream is not thread-safe.
    mutable null_stream_t null_stream_;
    std::ofstream output_file_stream_;

    /// External pointers to periodic functions.
    std::map<std::string, periodic_function_ptr_t<double>> pf_ext_ptr;

    /// Stores all callback functions.
    callback_functions_t cb_;

    /// Stores all radial integrals.
    radial_integrals_t ri_;

    /// MPI grid for muffin-tin symmetrization.
    /** MPI grid is defined for each atom symmetry class. MT symmetrization function is checking
     *  this value, and if grid is not null, symmetrization for the given atom symmetry class is
     *  performed. */
    std::vector<std::shared_ptr<mpi::Grid>> mpi_grid_mt_sym_;

    /// Rotation matrices for real spherical harmonics.
    std::vector<std::vector<mdarray<double, 2>>> rotm_rlm_;

    /// Rotation matrices for complex spherical harmonics.
    std::vector<std::vector<mdarray<std::complex<double>, 2>>> rotm_ylm_;

    mutable double evp_work_count_{0};
    mutable int num_loc_op_applied_{0};
    /// Total number of iterative solver steps.
    mutable int num_itsol_steps_{0};
    /// Number of times Hubbard constraints were applied.
    mutable int num_constraints_applied_{0};

    /// True if the context is already initialized.
    bool initialized_{false};

    /// Initialize FFT coarse and fine grids.
    void
    init_fft_grid();

    /// Initialize communicators.
    void
    init_comm();

    /// Find a list of real-space grid points around each atom.
    void
    init_atoms_to_grid_idx(double R__);

    /// Common init function called by all constructors.
    void
    init_common();

    /* copy constructor is forbidden */
    Simulation_context(Simulation_context const&) = delete;

  public:
    /// Create an empty simulation context with an explicit communicator.
    Simulation_context(mpi::Communicator const& comm__ = mpi::Communicator::world())
        : comm_(comm__)
    {
        init_common();
    }

    /// Create an empty simulation context with an explicit communicators for k-point and
    /// band parallelisation.
    Simulation_context(mpi::Communicator const& comm__, mpi::Communicator const& comm_k__,
                       mpi::Communicator const& comm_band__)
        : comm_(comm__)
        , comm_k_(comm_k__)
        , comm_band_(comm_band__)
    {
        init_common();
    }

    /// Create a simulation context with world communicator and load parameters from JSON string or a file.
    explicit Simulation_context(std::string const& str__, mpi::Communicator const& comm__ = mpi::Communicator::world());

    explicit Simulation_context(nlohmann::json const& dict__,
                                mpi::Communicator const& comm__ = mpi::Communicator::world());

    /// Destructor.
    ~Simulation_context();

    /// Initialize the similation (can only be called once).
    void
    initialize();

    void
    print_info(std::ostream& out__) const;

    /// Update context after setting new lattice vectors or atomic coordinates.
    void
    update();

    auto const&
    atoms_to_grid_idx_map(int ia__) const
    {
        return atoms_to_grid_idx_[ia__];
    };

    auto&
    unit_cell()
    {
        return *unit_cell_;
    }

    /// Return const reference to unit cell object.
    auto const&
    unit_cell() const
    {
        return *unit_cell_;
    }

    /// Return const reference to Gvec object.
    auto const&
    gvec() const
    {
        return *gvec_;
    }

    /// Return shared pointer to Gvec object.
    auto
    gvec_sptr() const
    {
        return gvec_;
    }

    /// Return const reference to Gvec_fft object.
    auto const&
    gvec_fft() const
    {
        return *gvec_fft_;
    }

    /// Return shared pointer to Gvec_fft object.
    auto
    gvec_fft_sptr() const
    {
        return gvec_fft_;
    }

    auto const&
    gvec_coarse() const
    {
        return *gvec_coarse_;
    }

    auto const&
    gvec_coarse_sptr() const
    {
        return gvec_coarse_;
    }

    auto const&
    gvec_coarse_fft_sptr() const
    {
        return gvec_coarse_fft_;
    }

    auto const&
    gvec_sym() const
    {
        return *gvec_sym_;
    }

    auto const&
    blacs_grid() const
    {
        return *blacs_grid_;
    }

    auto const&
    blacs_grid_band() const
    {
        return *blacs_grid_band_;
    }

    /// Total communicator of the simulation.
    mpi::Communicator const&
    comm() const
    {
        return comm_;
    }

    /// Communicator between k-points.
    /** This communicator is used to split k-points */
    auto const&
    comm_k() const
    {
        return comm_k_;
    }

    /// Band parallelization communicator.
    /** This communicator is used to parallelize the band problem. However it is not necessarily used
        to create the BLACS grid. Diagonalization might be sequential. */
    auto const&
    comm_band() const
    {
        return comm_band_;
    }

    /// Communicator of the dense FFT grid.
    /** This communicator is passed to the spfft::Transform constructor. */
    auto const&
    comm_fft() const
    {
        /* use entire communicator of the simulation */
        return comm();
    }

    auto const&
    comm_ortho_fft() const
    {
        return mpi::Communicator::self();
    }

    /// Communicator of the coarse FFT grid.
    /** This communicator is passed to the spfft::Transform constructor. */
    auto const&
    comm_fft_coarse() const
    {
        if (cfg().control().fft_mode() == "serial") {
            return mpi::Communicator::self();
        } else {
            return mpi_grid_->communicator(1 << 0);
        }
    }

    /// Communicator, which is orthogonal to comm_fft_coarse within a band communicator.
    /** This communicator is used in reshuffling the wave-functions for the FFT-friendly distribution. It will be
        used to parallelize application of local Hamiltonian over bands. */
    auto const&
    comm_band_ortho_fft_coarse() const
    {
        if (cfg().control().fft_mode() == "serial") {
            return comm_band();
        } else {
            return mpi_grid_->communicator(1 << 1);
        }
    }

    auto const&
    comm_ortho_fft_coarse() const
    {
        return comm_ortho_fft_coarse_;
    }

    void
    create_storage_file(std::string name__) const;

    inline std::string const&
    start_time_tag() const
    {
        return start_time_tag_;
    }

    inline auto&
    std_evp_solver()
    {
        return *std_evp_solver_;
    }

    inline auto const&
    std_evp_solver() const
    {
        return *std_evp_solver_;
    }

    inline auto&
    gen_evp_solver()
    {
        return *gen_evp_solver_;
    }

    inline auto const&
    gen_evp_solver() const
    {
        return *gen_evp_solver_;
    }

    inline auto
    phase_factors_t(int igloc__, int iat__) const
    {
        return phase_factors_t_(igloc__, iat__);
    }

    inline auto const&
    phase_factors_t() const
    {
        return phase_factors_t_;
    }

    /// Phase factors \f$ e^{i {\bf G} {\bf r}_{\alpha}} \f$
    inline auto
    gvec_phase_factor(r3::vector<int> G__, int ia__) const
    {
        return phase_factors_(0, G__[0], ia__) * phase_factors_(1, G__[1], ia__) * phase_factors_(2, G__[2], ia__);
    }

    /// Phase factors \f$ e^{i {\bf G} {\bf r}_{\alpha}} \f$
    inline auto
    gvec_phase_factor(int ig__, int ia__) const
    {
        return gvec_phase_factor(gvec().gvec(gvec_index_t::global(ig__)), ia__);
    }

    /// Phase factors \f$ e^{i {\bf G} {\bf r}_{\alpha}} \f$ of one atom for a list of local G-vectors.
    inline void
    gvec_phase_factors(int ia__, int n__, int const* igloc__, double* re__, double* im__) const
    {
        /* raw pointers and real numbers: the compiler can use gather instructions */
        int const* G     = &gvec().gvec_array()(0, 0);
        double const* px = reinterpret_cast<double const*>(&phase_factors_(0, 0, ia__));
        double const* py = reinterpret_cast<double const*>(&phase_factors_(1, 0, ia__));
        double const* pz = reinterpret_cast<double const*>(&phase_factors_(2, 0, ia__));
        #pragma omp simd
        for (int i = 0; i < n__; i++) {
            int x      = 6 * G[3 * igloc__[i]];
            int y      = 6 * G[3 * igloc__[i] + 1];
            int z      = 6 * G[3 * igloc__[i] + 2];
            double are = px[x] * py[y] - px[x + 1] * py[y + 1];
            double aim = px[x] * py[y + 1] + px[x + 1] * py[y];
            re__[i]    = are * pz[z] - aim * pz[z + 1];
            im__[i]    = are * pz[z + 1] + aim * pz[z];
        }
    }

    /// False if beta-projectors of all atoms are not kept by k-points, but generated when they are needed.
    bool
    store_beta_projectors() const
    {
        return store_beta_projectors_;
    }

    void
    store_beta_projectors(bool store__)
    {
        store_beta_projectors_ = store__;
    }

    inline auto const&
    gvec_coord() const
    {
        return gvec_coord_;
    }

    /// Generate phase factors \f$ e^{i {\bf G} {\bf r}_{\alpha}} \f$ for all atoms of a given type.
    void
    generate_phase_factors(int iat__, mdarray<std::complex<double>, 2>& phase_factors__) const;

    /// Find the lambda parameter used in the Ewald summation.
    /** Lambda parameter scales the erfc function argument:
     *  \f[
     *    {\rm erf}(\sqrt{\lambda}x)
     *  \f]
     */
    double
    ewald_lambda() const;

    auto const&
    sym_phase_factors() const
    {
        return sym_phase_factors_;
    }

    /// Return nullptr if the general implementation has to be used.
    inline auto const*
    symmetry_pw_table() const
    {
        return symmetry_pw_table_.get();
    }

    /// Stars of G-vectors for symmetric functions that depend on positions of atoms; nullptr if they can't be used.
    inline auto const*
    symmetry_stars() const
    {
        return exact_symmetry_ ? symmetry_pw_table_.get() : nullptr;
    }

    /// Return nullptr if there are no equivalent points or if they are not known.
    inline auto const*
    symmetry_rg_table() const
    {
        return symmetry_rg_table_.get();
    }

    inline bool
    initialized() const
    {
        return initialized_;
    }

    /// Return plane-wave coefficient of the step function.
    inline auto const&
    theta_pw(int ig__) const
    {
        return theta_.pw[ig__];
    }

    /// Return the value of the step function for the grid point ir.
    inline double
    theta(int ir__) const
    {
        return theta_.rg[ir__];
    }

    /// Returns a constant pointer to the augmentation operator of a given atom type.
    inline auto const&
    augmentation_op(int iat__) const
    {
        RTE_ASSERT(augmentation_op_[iat__] != nullptr);
        return *augmentation_op_[iat__];
    }

    inline auto&
    augmentation_op(int iat__);

    /// Type of the host memory for arrays used in linear algebra operations.
    /** For CPU execution this is normal host memory, for GPU execution this is pinned memory. */
    inline auto
    host_memory_t() const
    {
        return host_memory_t_;
    }

    /// Return the memory type for processing unit.
    inline auto
    processing_unit_memory_t() const
    {
        return (this->processing_unit() == device_t::CPU) ? memory_t::host : memory_t::device;
    }

    /// Set the size of the fine-grained FFT grid.
    void
    fft_grid_size(std::array<int, 3> fft_grid_size__)
    {
        cfg().settings().fft_grid_size(fft_grid_size__);
    }

    template <typename T>
    fft::spfft_grid_type<T>&
    spfft_grid_coarse();

    template <typename T>
    fft::spfft_transform_type<T>&
    spfft();

    template <typename T>
    fft::spfft_transform_type<T> const&
    spfft() const;

    template <typename T>
    fft::spfft_transform_type<T>&
    spfft_coarse();

    template <typename T>
    fft::spfft_transform_type<T> const&
    spfft_coarse() const;

    auto const&
    fft_grid() const
    {
        return fft_grid_;
    }

    auto const&
    fft_coarse_grid() const
    {
        return fft_coarse_grid_;
    }

    auto&
    spla_context() const
    {
        return *spla_ctx_;
    }

    auto
    spla_context_ptr() -> std::shared_ptr<spla::Context>
    {
        return spla_ctx_;
    }

    inline double
    evp_work_count(double w__ = 0) const;

    /// Keep track of the total number of wave-functions to which the local operator was applied.
    inline int
    num_loc_op_applied(int n = 0) const;

    inline int
    num_itsol_steps(int n = 0) const;

    inline int
    num_constraints_applied(int n = 0) const;

    inline auto&
    cb()
    {
        return cb_;
    }

    inline auto const&
    cb() const
    {
        return cb_;
    }

    inline auto&
    ri()
    {
        return ri_;
    }

    inline auto const&
    ri() const
    {
        return ri_;
    }

    inline std::function<void(void)>
    band_occ_callback() const
    {
        return cb_.band_occ_;
    }

    inline std::function<void(void)>
    veff_callback() const
    {
        return cb_.veff_;
    }

    /// Export parameters of simulation context as a JSON dictionary.
    nlohmann::json
    serialize() const;

    /// Return output stream.
    inline std::ostream&
    out() const;

    /// Return output stream based on the verbosity level.
    inline std::ostream&
    out(int level__) const;

    /// Wrap output stream of context into rte::ostream.
    inline auto
    out(int level__, const char* label__) const
    {
        return rte::ostream(this->out(level__), label__);
    }

    /// Copy pointer to external periodic function into internal storage.
    inline void
    periodic_function_ptr(std::string label__, periodic_function_ptr_t<double> ptr__)
    {
        pf_ext_ptr[label__] = ptr__;
    }

    /// Get pointer to external periodic function.
    inline auto
    periodic_function_ptr(std::string label__) const
    {
        periodic_function_ptr_t<double> const* ptr{nullptr};
        if (pf_ext_ptr.count(label__)) {
            ptr = &pf_ext_ptr.at(label__);
        }
        return ptr;
    }

    inline auto const&
    mpi_grid_mt_sym() const
    {
        return mpi_grid_mt_sym_;
    }

    inline auto const&
    rotm_rlm() const
    {
        return rotm_rlm_;
    }

    inline auto const&
    rotm_ylm() const
    {
        return rotm_ylm_;
    }
};

inline void
Simulation_context::init_common()
{
    gettimeofday(&start_time_, NULL);
    start_time_tag_ = timestamp("%Y%m%d_%H%M%S");

    unit_cell_ = std::make_unique<Unit_cell>(*this, comm_);

    /* read from external config file provided by SIRIUS_CONFIG environment variable */
    this->import(env::config_file());
}

inline Simulation_context::Simulation_context(nlohmann::json const& dict__, mpi::Communicator const& comm__)
    : comm_(comm__)
{
    init_common();
    import(dict__);
    unit_cell_->import(cfg().unit_cell());
}

inline Simulation_context::~Simulation_context()
{
    if (!comm().is_finalized() && initialized_) {
        print_memory_usage(this->out(), FILE_LINE);
    }
}

inline auto&
Simulation_context::augmentation_op(int iat__)
{
    RTE_ASSERT(augmentation_op_[iat__] != nullptr);
    return *augmentation_op_[iat__];
}

inline double
Simulation_context::evp_work_count(double w__) const
{
    evp_work_count_ += w__;
    return evp_work_count_;
}

inline int
Simulation_context::num_loc_op_applied(int n) const
{
    num_loc_op_applied_ += n;
    return num_loc_op_applied_;
}

inline int
Simulation_context::num_itsol_steps(int n) const
{
    num_itsol_steps_ += n;
    return num_itsol_steps_;
}

inline int
Simulation_context::num_constraints_applied(int n) const
{
    num_constraints_applied_ += n;
    return num_constraints_applied_;
}

inline std::ostream&
Simulation_context::out() const
{
    RTE_ASSERT(output_stream_ != nullptr);
    return *output_stream_;
}

inline std::ostream&
Simulation_context::out(int level__) const
{
    if (this->verbosity() >= level__) {
        return this->out();
    } else {
        return null_stream_;
    }
}

} // namespace sirius

#endif
