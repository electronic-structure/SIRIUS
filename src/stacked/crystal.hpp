/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file crystal.hpp
 *
 *  \brief Ground state or relaxation of one crystal, cut into host and device stages.
 */

#ifndef __STACKED_CRYSTAL_HPP__
#define __STACKED_CRYSTAL_HPP__

#include <array>
#include <chrono>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "core/json.hpp"
#include "dft/dft_ground_state.hpp"
#include "stacked/crystal_bands.hpp"
#include "stacked/geometry_optimizer.hpp"

namespace sirius::stacked {

enum class job_task_t
{
    energy,
    relax_atoms,
    relax_cell
};

job_task_t
get_job_task(std::string name__);

/// One entry of the input list.
struct Job
{
    std::string id;
    job_task_t task{job_task_t::energy};
    /// Normal input dictionary (same as sirius.json); names of species files are absolute.
    nlohmann::json input;
    /// Not empty if the entry could not be read; the job then only produces a failed result.
    std::string error;
};

/// What a crystal needs next.
enum class stage_t
{
    /// work of the host for this crystal only: Crystal::run_host()
    host,
    /// stages of the device: Crystal::run_device() for a list of crystals
    open,
    bands,
    density,
    fetch,
    move,
    close,
    /// result is ready
    done
};

std::string
to_string(stage_t stage__);

/// Estimate of the host memory of a crystal in bytes.
struct Host_memory
{
    /* all the time */
    size_t stored{0};
    /* only at the start, for forces, stress and a new basis: with many k-points this is more than everything else */
    size_t wave_functions{0};
};

/// Host memory of a simulation context; single__: for a crystal which the stacked engine does not support.
Host_memory
estimate_host_memory(Simulation_context const& ctx__, K_point_set const& kset__, bool single__);

/// Physics and tolerances of the SCF loop are those of DFT_ground_state::find().
/** The object is a state machine. It never blocks and never calls the device from run_host(). All errors are caught:
 *  they end up in the result of this crystal. */
class Crystal
{
  private:
    using clock_t = std::chrono::steady_clock;

    enum class phase_t
    {
        setup,
        occupancies,
        potential,
        fetch,
        end_of_scf,
        rebuild,
        finish
    };

    /// Everything that is taken over to a new simulation context for the same crystal.
    struct Saved_state;

    /// Geometry and density without the part which moves with the atoms.
    struct Past_point;

    Job job_;
    nlohmann::json result_;
    stage_t stage_{stage_t::host};
    phase_t phase_{phase_t::setup};
    bool failed_{false};
    /* true if the crystal is computed by the present code in one host stage */
    bool single_{false};

    /* the order is important for destructors */
    std::unique_ptr<mpi::Communicator> comm_;
    std::unique_ptr<Simulation_context> ctx_;
    std::unique_ptr<K_point_set> kset_;
    std::unique_ptr<DFT_ground_state> dft_;
    std::unique_ptr<Density> rho1_;
    /// True if the output density of an SCF step is not generated on the real-space grid.
    bool pw_only_{false};
    std::unique_ptr<Crystal_bands> bands_;
    std::unique_ptr<Saved_state> saved_;
    /// Changes of the SCF loops in a relaxation: entry "relax_start" of the input.
    /** All are off by default: then tolerances and start of each loop are those of Lattice_relaxation::find(). */
    struct
    {
        /* tolerances of SCF and of the band solver follow the forces at intermediate points */
        bool loose_scf{false};
        /* the density of atoms moves with the atoms, otherwise the next loop starts from the last potential */
        bool move_density{false};
        /* keep the history of the mixer from one geometry to the next */
        bool mixer_history{false};
        /* continue the changes of the density in the last steps; contains move_density */
        bool extrapolate_density{false};
        /* methods computed by the present code: start the last SCF loop from the relaxed density, not from atoms */
        bool saved_density{false};
    } relax_start_;
    /// Densities of the last points of the relaxation.
    std::deque<Past_point> past_;

    /* current state of the SCF loop */
    int iter_{0};
    int max_iter_{0};
    double solver_tol_{0};
    double eold_{0};
    double e1_{0};
    double rms_{0};
    double rms_min_{0};
    double density_tol_{0};
    double energy_tol_{0};
    double ne_diff_{0};
    /* tolerances of the SCF loop in work; for a loose one they are larger than those of the input */
    double scf_density_tol_{0};
    double scf_energy_tol_{0};
    bool loose_{false};
    bool scf_converged_{false};
    bool wf_from_saved_{false};
    /* for the open stack: the request in work and if it is for the starting functions */
    Band_request request_;
    bool request_init_{false};
    /* the next stage must be computed without the open stack */
    bool apart_{false};
    int num_scf_steps_{0};

    /* relaxation */
    std::unique_ptr<Geometry_optimizer> optimizer_;
    /// Hessian of a model (entry "relax_hint" of the input) for the relaxation.
    /** It is not used for a metal with a larger distance between k-points (1/bohr), and it is dropped if the first step
     *  shows that it is wrong. The entry "always" = true switches both checks off. */
    static constexpr double max_hint_k_spacing{0.2};
    nlohmann::json relax_hint_;
    int num_relax_steps_{0};
    int num_moves_{0};
    int num_rebuilds_{0};
    /* number of symmetry operations in the present simulation context and in the first one */
    int num_sym_start_{0};
    int num_sym_first_{0};
    /* true if the simulation context was created for the current geometry */
    bool fresh_{true};
    /* true if the optimizer has to be told that energies are not comparable */
    bool new_basis_{false};
    /* the crystal was relaxed in some basis, since then each new cell gets its own basis */
    bool relaxed_once_{false};
    /* gradients before and after the last change of the basis have the same meaning */
    bool same_gradient_{false};
    r3::matrix<double> basis_lattice_;
    /* the largest of forces and stress in units of their targets */
    double relax_residual_{0};
    bool last_point_{false};
    nlohmann::json history_;
    /// Geometry, energy and forces of the last point with a converged SCF loop.
    nlohmann::json last_good_point_;

    Device_memory device_memory_;
    Host_memory host_memory_;
    /* points of the fine real-space grid, estimated from the input */
    double num_grid_points_{0};
    /* seconds of host work, and the same multiplied with the number of threads */
    double host_seconds_{0};
    double host_thread_seconds_{0};

    std::map<std::string, double> timers_;
    std::map<std::string, int> counters_;
    clock_t::time_point start_;
    clock_t::time_point ready_since_;

    class Timer;

    void
    create_context();
    void
    setup();
    void
    initial_density();
    double
    restart_tolerance() const;
    /// With mixer__ the SCF loop continues with the history of this mixer.
    void
    begin_scf(double solver_tol__, std::unique_ptr<Compact_mixer> mixer__ = nullptr,
              std::vector<int> const& gvec_map__ = {});
    /// Remember the converged density of the present geometry for extrapolate_density().
    void
    save_past_point();
    /// Add to the density what is expected from its changes in the previous steps of the relaxation.
    void
    extrapolate_density();

    void
    prepare_hamiltonian();
    void
    occupancies();
    void
    potential();
    void
    end_of_scf();
    void
    move(Geometry const& g__);
    void
    rebuild();
    void
    finish();
    void
    single_scf();
    void
    save_state();
    void
    restore_density();
    void
    restore_wave_functions();
    void
    make_result();
    void
    destroy_context();
    Geometry
    geometry() const;
    bool
    same_basis() const;

    /// Isotropic strains of the present cell to the next change of the basis.
    /** Expansion which brings the next shell of G+k vectors into the sphere, and compression which moves the last one out
     *  of it; both are positive. */
    std::array<double, 2>
    next_shells() const;
    /// Largest distance between neighbouring k-points along the reciprocal vectors, 1/bohr.
    double
    k_spacing() const;
    /// Write a geometry into the input dictionary.
    void
    set_geometry(Geometry const& g__);
    void
    fail(std::string const& reason__);
    /// Count work of the device which was repeated after an error; the first error is written into the result.
    void
    count_repeat(std::string const& name__, std::string const& reason__);
    /// Count matrices which the eigen-solver of the device has refused.
    void
    count_eig(Band_request const& request__);
    Band_request
    band_request() const;
    void
    next(stage_t stage__, phase_t phase__);

  public:
    explicit Crystal(Job job__);
    ~Crystal();
    Crystal(Crystal const&) = delete;
    Crystal&
    operator=(Crystal const&) = delete;

    stage_t
    stage() const
    {
        return stage_;
    }

    /// Device stage which follows the next piece of host work, stage_t::done if this work is long or the last one.
    stage_t
    coming_stage() const;

    /// Number of eigenvalue problems in one band stage: k-points times spins.
    int
    num_band_problems() const;

    std::string const&
    id() const
    {
        return job_.id;
    }

    /// Number of threads up to which the host work of this crystal gets faster; known from the start.
    int
    useful_host_threads() const;

    /// Count the time of host work and the number of threads which did it.
    void
    count_host_threads(int num_threads__, double seconds__);

    /// Next piece of host work.
    void
    run_host();

    /// Do one device stage for all crystals of the list; all of them must be waiting for this stage.
    static void
    run_device(Backend& backend__, stage_t stage__, std::vector<Crystal*> const& crystals__, size_t max_work__ = 0);

    /// The next stage needs run_device() while there is no crystal in the open stack: after an error or without memory.
    bool
    apart() const
    {
        return apart_;
    }

    /// Put crystals which wait for one of the stages open, move or bands into a stack which is in work.
    /** Returns those which did not enter; they have failed or are apart now. */
    static std::vector<Crystal*>
    join_bands(Backend& backend__, Open_band_solver& solver__, std::vector<Crystal*> const& crystals__);

    /// One step of this stack; in_work__ are all crystals in it. Returns those which have left it.
    /** Crystals with new starting functions stay and continue with their bands. */
    static std::vector<Crystal*>
    step_bands(Backend& backend__, Open_band_solver& solver__, std::vector<Crystal*> const& in_work__,
               size_t max_work__);

    /// Give up (the reason goes to the result); the caller must continue until the stage is done.
    void
    cancel(std::string const& reason__)
    {
        if (phase_ != phase_t::finish) {
            fail(reason__);
        }
    }

    /// True if the crystal occupies the device.
    bool
    has_bands() const
    {
        return bands_ && bands_->on_device();
    }

    /// Memory on the device, known when the crystal waits for stage_t::open.
    Device_memory const&
    device_memory() const
    {
        return device_memory_;
    }

    /// Estimate of the host memory, zero before the setup.
    Host_memory const&
    host_memory() const
    {
        return host_memory_;
    }

    /// Host memory which is needed for wave-functions now or in the next stage, zero in the SCF iterations.
    size_t
    host_wave_functions() const;

    /// The last geometry of a relaxation, can be used to continue later. Null for other tasks.
    nlohmann::json
    checkpoint() const;

    nlohmann::json const&
    result() const
    {
        return result_;
    }
};

/// Check everything that can be checked before the calculation; returns an empty string or a readable reason.
std::string
check_input(nlohmann::json const& input__);

} // namespace sirius::stacked

#endif
