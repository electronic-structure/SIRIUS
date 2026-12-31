/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file crystal_bands_impl.hpp
 *
 *  \brief Data of one crystal which is shared by the band solver and the density; not for users of the engine.
 */

#ifndef __STACKED_CRYSTAL_BANDS_IMPL_HPP__
#define __STACKED_CRYSTAL_BANDS_IMPL_HPP__

#include "context/simulation_context.hpp"
#include "k_point/k_point_set.hpp"
#include "stacked/crystal_bands.hpp"

namespace sirius::stacked {

/// Dimensions of one band problem (k-point and spin of a collinear crystal, or k-point of all others).
struct Problem_size
{
    /* length of a wave-function: number of G+k vectors times number of spinor components */
    int m{0};
    /* number of projectors times number of spinor components */
    int np{0};
    /* number of bands */
    int nb{0};
};

/// The device part of a crystal.
/** The non-local operators are written with one set of projectors |p_i> which holds beta-projectors of all atoms
 *  followed by S|phi> of the Hubbard orbitals:
 *    H = T + V(r) + sum_ij |p_i> D_ij <p_j|      S = 1 + sum_ij |p_i> Q_ij <p_j|
 *  where D contains D-operator of atoms and U-operator, and Q is zero for the Hubbard part. Projections <p|phi> of
 *  spinors are stored as all up- components followed by all dn- components. */
struct Crystal_bands::Impl
{
    /* null if there is nothing on the device */
    Backend* backend{nullptr};
    Simulation_context& ctx;
    K_point_set& kset;

    int num_bands{0};
    /* number of spinor components (2 for the non-collinear case) */
    int num_sc{1};
    /* number of independent band problems at each k-point (2 for the collinear case) */
    int num_spin_steps{1};
    int num_beta{0};
    int num_hub{0};
    /* number of beta-projectors of all atom types */
    int num_beta_type{0};
    /* true if S is not the unit operator */
    bool has_q{false};

    /// Coupling between projectors [row, row + n) and [col, col + n).
    struct Block
    {
        int row;
        int col;
        int n;
        /* position in the array of coupling matrices or -1 if the matrix is zero */
        long d_offset;
        long q_offset;
    };

    struct K_data
    {
        K_point<double>* kp{nullptr};
        int ngk{0};
        /* offsets in arrays of the device */
        size_t gk_offset{0};
        size_t psi_offset{0};
        size_t becp_offset{0};
        /* host: starting functions of the band solver or empty */
        std::vector<complex_t> start;
        /* <p|psi> of the present wave-functions is known for each spin step */
        std::array<bool, 2> becp_valid{{false, false}};
        /* wave-functions were computed by the solver for the present geometry, therefore they are S-orthonormal */
        std::array<bool, 2> orthonormal{{false, false}};
        /* how many times orthogonalization of these wave-functions was skipped */
        std::array<int, 2> num_reused{{0, 0}};
        /* coupling matrices for each spin step; the first pass writes to all rows, the second one adds */
        std::array<std::vector<Block>, 2> pass1;
        std::array<std::vector<Block>, 2> pass2;

        /// Array of the k-point set for one spin, only for wave-functions with one component: ngk times number of bands.
        complex_t*
        host_wave_functions(int ispn__) const
        {
            return kp->spinor_wave_functions().at(memory_t::host, 0, wf::spin_index(ispn__), wf::band_index(0));
        }
    };
    std::vector<K_data> k;

    /* atom, offset of the first projector, number of projectors */
    std::vector<std::array<int, 3>> atom_beta;
    /* for each beta-projector: function of the atom type and phase factor */
    std::vector<int> beta_col;
    std::vector<int> phase_col;
    /* atoms are combined into blocks of coupling matrix: first projector and number of projectors */
    std::vector<std::pair<int, int>> beta_block;

    std::array<int, 3> box{{0, 0, 0}};

    /* Settings which the band solver needs for each problem in each step. They are read once: a look into the
     * configuration of the context parses the name of the entry and was half of the work of the device thread. */
    struct Settings
    {
        int num_starting_orbitals;
        int num_spins;
        int min_num_res;
        double early_restart;
        double residual_tolerance;
        /* bands with a smaller occupancy are empty */
        double min_occupancy;
        double max_occupancy;
        bool converge_by_energy;
        bool extra_ortho;
        bool locking;
    } settings;

    /* device arrays; all k-points one after another */
    /* Projectors are made on the device when they are needed. This is what they are made from: beta-projectors of atom
     * types [ngk, num_beta_type], phase factors of atoms [ngk, atom_beta.size()], Hubbard projectors [ngk, num_hub]. */
    Device_array<complex_t> beta_type;
    Device_array<complex_t> phase;
    Device_array<complex_t> hubbard;
    Device_array<int> box_index;
    Device_array<double> ekin;
    /* preconditioner, the number of components is num_spins */
    Device_array<double> h_diag;
    Device_array<double> o_diag;
    Device_array<double> potential;
    Device_array<complex_t> coupling;
    std::vector<complex_t> coupling_host;
    Device_array<complex_t> psi;
    Device_array<complex_t> becp;

    bool has_potential{false};
    bool has_wave_functions{false};

    /* host copies of device arrays on their way in one of the directions */
    std::vector<complex_t> phase_host;
    std::vector<complex_t> hubbard_host;
    std::vector<int> box_index_host;
    std::vector<double> ekin_host;
    std::vector<double> potential_host;
    std::vector<double> h_diag_host;
    std::vector<double> o_diag_host;
    std::vector<complex_t> psi_host;
    std::vector<complex_t> becp_host;
    std::vector<double> rho_host;
    /* the data are new; the memory is kept and not filled with zeros again */
    bool has_rho{false};
    /* what upload() has to do */
    bool new_geometry{false};
    bool new_potential{false};
    bool new_wave_functions{false};
    /* wave-functions are in psi_host */
    bool fetched{false};

    /// The same as K_point::num_occupied_bands().
    int
    num_occupied_bands(int ik__, int ispn__) const
    {
        int n = num_bands;
        while (n > 0 &&
               !(std::abs(k[ik__].kp->band_occupancy(n - 1, num_sc == 2 ? 0 : ispn__)) > settings.min_occupancy)) {
            n--;
        }
        return n;
    }

    /// Must be called when wave-functions, atoms or lattice have changed.
    void
    invalidate_projections()
    {
        for (auto& e : k) {
            e.becp_valid  = {{false, false}};
            e.orthonormal = {{false, false}};
            e.num_reused  = {{0, 0}};
        }
    }

    Impl(Simulation_context& ctx__, K_point_set& kset__);

    int
    num_projectors() const
    {
        return num_beta + num_hub;
    }

    /// Number of atomic orbitals in the starting subspace (without spin).
    int
    num_starting_orbitals() const
    {
        return settings.num_starting_orbitals;
    }

    /// Size of the starting subspace.
    int
    num_starting_functions() const
    {
        return std::max(num_starting_orbitals(), num_bands / num_sc) * num_sc;
    }

    size_t
    num_coarse_points() const
    {
        return static_cast<size_t>(box[0]) * box[1] * box[2];
    }

    Problem_size
    problem_size(int ik__) const
    {
        return {k[ik__].ngk * num_sc, num_projectors() * num_sc, num_bands};
    }

    complex_t*
    psi_ptr(int ik__, int ispn__) const
    {
        return psi.data() + psi_offset(ik__, ispn__);
    }

    complex_t*
    becp_ptr(int ik__, int ispn__) const
    {
        return becp.data() + becp_offset(ik__, ispn__);
    }

    double const*
    diag_ptr(Device_array<double> const& a__, int ik__, int ispn__) const
    {
        return a__.data() + k[ik__].gk_offset * settings.num_spins + static_cast<size_t>(k[ik__].ngk) * ispn__;
    }

    size_t
    projectors_size(int ik__) const
    {
        return static_cast<size_t>(k[ik__].ngk) * num_projectors();
    }

    /// Append jobs which write the projectors of one k-point.
    void
    projector_jobs(int ik__, complex_t* dst__, std::vector<Projector_job>& beta__,
                   std::vector<Copy_job>& hubbard__) const;

    /// Fill everything of the job except for the wave-functions.
    Local_job
    local_job(int ik__, int ispn__) const;

    void
    allocate(Backend& backend__);

    void
    release_device();

    void
    upload();

    void
    prepare_geometry();

    void
    prepare_potential(Hamiltonian0<double> const& H0__);

    /// Position of wave-functions of one band problem in the common array.
    size_t
    psi_offset(int ik__, int ispn__) const
    {
        auto s = problem_size(ik__);
        return k[ik__].psi_offset + static_cast<size_t>(s.m) * s.nb * ispn__;
    }

    size_t
    becp_offset(int ik__, int ispn__) const
    {
        auto s = problem_size(ik__);
        return k[ik__].becp_offset + static_cast<size_t>(s.np) * s.nb * ispn__;
    }

    /// Size of the common array of projections.
    size_t
    becp_size() const
    {
        return becp_offset(static_cast<int>(k.size()) - 1, num_spin_steps);
    }
};

/// Make the projectors of one k-point on the device.
Device_array<complex_t>
make_projectors(Crystal_bands::Impl const& crystal__, int ik__);

/// Prepare atomic orbitals and random functions; the result is the same as in the normal code.
std::vector<complex_t>
starting_functions(Crystal_bands::Impl const& crystal__, int ik__);

/// Compute the density and the density matrix from the data in rho_host and becp_host.
void
finish_valence(Crystal_bands& crystal__, Density& density__);

/// Append jobs which compute C = D B or C = Q B, where B [np, n] are projections; for a zero matrix C is set to zero.
/** Jobs of the second list must be executed after the first one. */
void
coupling_jobs(Crystal_bands::Impl const& crystal__, int ik__, int ispn__, bool overlap__, int n__, complex_t const* b__,
              int ldb__, complex_t* c__, int ldc__, std::vector<Gemm_job>& pass1__, std::vector<Gemm_job>& pass2__);

/// Append jobs which compute B = <p|phi>; p is the device copy of projectors.
void
projection_jobs(Crystal_bands::Impl const& crystal__, int ik__, complex_t const* p__, int n__, complex_t const* phi__,
                complex_t* b__, int ldb__, std::vector<Gemm_job>& jobs__);

/// Append jobs which add |p> C to phi.
void
expansion_jobs(Crystal_bands::Impl const& crystal__, int ik__, complex_t const* p__, int n__, complex_t const* c__,
               int ldc__, complex_t* phi__, std::vector<Gemm_job>& jobs__);

/// Apply H and S to wave-functions stored on the host; for tests.
/** phi has [ngk * num_sc, n] elements. */
void
apply_h_s(Crystal_bands& crystal__, int ik__, int ispn__, int n__, complex_t const* phi__, complex_t* hphi__,
          complex_t* sphi__);

/// Bytes of the work space of the solver for one k-point: projectors and basis functions of all its band problems.
size_t
solver_work_bytes(Simulation_context const& ctx__, Problem_size size__);

} // namespace sirius::stacked

#endif
