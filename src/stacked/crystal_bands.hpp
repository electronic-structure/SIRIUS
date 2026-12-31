/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file crystal_bands.hpp
 *
 *  \brief Band problem of one crystal on the device and the solvers that advance many crystals together.
 */

#ifndef __STACKED_CRYSTAL_BANDS_HPP__
#define __STACKED_CRYSTAL_BANDS_HPP__

#include <memory>
#include <string>
#include <vector>
#include "stacked/backend.hpp"

namespace sirius {
class Simulation_context;
class K_point_set;
class Density;
class Potential;
template <typename T>
class Hamiltonian0;
} // namespace sirius

namespace sirius::stacked {

/// Bytes on the device for one crystal.
struct Device_memory
{
    /* wave-functions and their projections */
    size_t wave_functions{0};
    /* functions of atom types, phase factors and Hubbard orbitals from which projectors are made */
    size_t projectors{0};
    /* potential, density, D, Q, G+k vectors, preconditioner */
    size_t other{0};
    /* work space of the solver if all k-points are treated at the same time, and for the largest k-point */
    size_t work{0};
    size_t largest_work{0};

    /// What stays on the device from one call to the next.
    size_t
    stored() const
    {
        return wave_functions + projectors + other;
    }
};

/// Memory which has to be free for the solver.
/** Arrays of the solver live only during one call and problems can wait for them, so crystals share this space. A quarter
 *  of the device holds hundreds of problems at the same time, which is enough for full stacks.
 *  \param [in] limit    Memory of the device.
 *  \param [in] work     Sum of Device_memory::work of all crystals.
 *  \param [in] largest  Maximum of Device_memory::largest_work. */
inline size_t
shared_work_bytes(size_t limit__, size_t work__, size_t largest__)
{
    /* the solver leaves 15% of it to other buffers */
    return std::min(work__ + work__ / 5, std::max(limit__ / 4, largest__ + largest__ / 4 + (size_t(4) << 20)));
}

/// All k-points of one crystal: wave-functions, projectors, potential. Wave-functions stay on the device.
/** The simulation context is a plain serial CPU context; the device is only touched through the backend.
 *
 *  Work of the host and transfers are separated: functions prepare_...(), unpack_...() and finish_...() use only the
 *  host and can run in any thread; the short functions to_device(), upload(), fetch_wave_functions() belong to the thread
 *  of the device. set_potential(), update_geometry() and wave_functions_to_...() do both parts one after another. */
class Crystal_bands
{
  public:
    struct Impl;

  private:
    std::unique_ptr<Impl> impl_;

  public:
    /// Only the host part; to_device() must follow.
    Crystal_bands(Simulation_context& ctx__, K_point_set& kset__);
    Crystal_bands(Backend& backend__, Simulation_context& ctx__, K_point_set& kset__);
    ~Crystal_bands();
    Crystal_bands(Crystal_bands&&) noexcept;

    /// Empty string if the engine can treat this crystal, otherwise a readable reason why it can not.
    static std::string
    unsupported(Simulation_context const& ctx__);

    static Device_memory
    device_memory(Simulation_context const& ctx__, K_point_set const& kset__);

    /// Bytes of device memory which a crystal will need, including the work space of the solver.
    static size_t
    device_bytes(Simulation_context const& ctx__, K_point_set const& kset__);

    /// Allocate arrays on the device and upload what is prepared.
    void
    to_device(Backend& backend__);
    /// Release all memory of the device; the rest is destroyed by the destructor.
    void
    release_device();
    bool
    on_device() const;
    /// Upload what was prepared since the last call.
    void
    upload();

    void
    prepare_geometry();
    void
    prepare_potential(Hamiltonian0<double> const& H0__);
    /// Compute the functions for initialize_subspace(), otherwise it is done there.
    void
    prepare_starting_functions();
    /// Take wave-functions from the k-point set.
    void
    prepare_wave_functions();
    /// Get host memory for fetch_wave_functions().
    void
    prepare_fetch();
    void
    fetch_wave_functions();
    /// Second part of fetch_wave_functions(), write them into the k-point set if they are not there yet.
    void
    unpack_wave_functions();
    /// The wave-functions of the k-point set are not needed any more: give their memory back.
    /** They are written again by fetch_wave_functions(). Without this they would double the host memory of a crystal with
     *  many k-points. */
    void
    release_host_wave_functions();
    /// Host part of generate_valence() for requests with split = true.
    void
    finish_valence(Density& density__);

    /// Nonlocal part of forces (3, atom) and stress (9, atom) on the host, not symmetrized.
    /** Uses the wave-functions in the k-point set and the projections which generate_valence() has brought to the host.
     *  Returns false if this case is left to the normal code. */
    bool
    nonlocal_forces_stress(Potential const& potential__, mdarray<double, 2>& forces__,
                           mdarray<double, 2>& stress__) const;

    /// The atoms or the lattice have changed: refresh G+k vectors and projectors, keep the wave-functions.
    void
    update_geometry();

    /// Upload the local potential, D- and Q-operators.
    void
    set_potential(Hamiltonian0<double> const& H0__);

    /// Copy wave-functions to and from the k-point set (needed for forces, stress, Hubbard and restarts).
    void
    wave_functions_to_host();
    void
    wave_functions_to_device();

    Impl&
    impl()
    {
        return *impl_;
    }
};

/// A request to solve the band problem of one crystal and the answer.
struct Band_request
{
    Crystal_bands* crystal{nullptr};
    /* tolerance of the band energies: occupied bands and what is added for the empty ones */
    double tolerance{0};
    double empty_tolerance{0};
    /* residuals with a smaller norm are ignored; 0: take iterative_solver.residual_tolerance of the input */
    double residual_tolerance{0};
    int num_steps{0};
    /* out; band energies are written into the k-point set of the crystal */
    bool converged{false};
    int num_unconverged{0};
    double avg_num_iter{0};
    int64_t num_h_applied{0};
    /* out: number of matrices which the eigen-solver of the device has refused, and of those solved on the host */
    int num_eig_repeated{0};
    int num_eig_host{0};
    /* out: empty if there was no error */
    std::string error;
};

/// Start the wave-functions from atomic orbitals.
/** The work space of all crystals together is limited by the free memory of the device and by max_work bytes, if this is
 *  not zero. Problems which do not fit wait until others are finished; the results do not depend on it. */
void
initialize_subspace(Backend& backend__, std::vector<Band_request>& requests__, size_t max_work__ = 0);

/// Find the lowest bands of all k-points of all crystals together.
void
diagonalize(Backend& backend__, std::vector<Band_request>& requests__, size_t max_work__ = 0);

/// The same method for a stack which never ends: crystals enter before any step and leave as soon as they are finished.
/** Most problems need 1 to 3 steps and a few up to 20. A closed stack goes through its last steps with a few problems,
 *  which do not fill the device, while the finished ones wait. Each problem makes the same steps as in a closed stack,
 *  the results are the same. */
class Open_band_solver
{
  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    explicit Open_band_solver(Backend& backend__);
    ~Open_band_solver();

    /// Take one more request, for starting functions (init) or for bands.
    /** The request must not move until it is returned. */
    void
    add(Band_request& request__, bool init__);

    /// Make one step for all problems which have memory; returns the requests which are finished.
    /** \param [in] max_work  Limit of the work space; it is allocated when problems come into an empty solver, and
     *                        returned when the last one has left. */
    std::vector<Band_request*>
    step(size_t max_work__);

    /// Number of band problems in work.
    int
    num_problems() const;

    bool
    empty() const;

    /// Forget all requests; this is also possible after an error.
    void
    clear();
};

/// A request to add up the valence density of one crystal from its wave-functions and occupancies.
struct Density_request
{
    Crystal_bands* crystal{nullptr};
    /* the smooth density on the coarse grid and the density matrix are written here (not symmetrized) */
    Density* density{nullptr};
    /* true: only bring the data to the host, Crystal_bands::finish_valence() does the rest later */
    bool split{false};
    std::string error;
};

void
generate_valence(Backend& backend__, std::vector<Density_request>& requests__);

} // namespace sirius::stacked

#endif
