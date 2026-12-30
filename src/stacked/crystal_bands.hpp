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
template <typename T>
class Hamiltonian0;
} // namespace sirius

namespace sirius::stacked {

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
    /// Allocate host memory for fetch_wave_functions().
    void
    prepare_fetch();
    void
    fetch_wave_functions();
    /// Write fetched wave-functions into the k-point set; does nothing if they were not fetched.
    void
    unpack_wave_functions();
    /// Host part of generate_valence() for requests with split = true.
    void
    finish_valence(Density& density__);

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
    /* out: empty if there was no error */
    std::string error;
};

/// Start the wave-functions from atomic orbitals.
void
initialize_subspace(Backend& backend__, std::vector<Band_request>& requests__);

/// Find the lowest bands of all k-points of all crystals together.
void
diagonalize(Backend& backend__, std::vector<Band_request>& requests__);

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
