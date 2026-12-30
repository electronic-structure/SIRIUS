/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file md_extrapolation.hpp
 *
 *  \brief Extrapolation of the electronic state between the steps of a molecular dynamics run.
 */

#ifndef __MD_EXTRAPOLATION_HPP__
#define __MD_EXTRAPOLATION_HPP__

#include <complex>
#include <deque>
#include <map>
#include <memory>
#include <vector>

#include "core/wf/wave_functions.hpp"
#include "density/density.hpp"
#include "k_point/k_point_set.hpp"
#include "potential/potential.hpp"

namespace sirius {

namespace md {

/// Interface of the extrapolation schemes.
class MDExtrapolation
{
  public:
    virtual ~MDExtrapolation() = default;

    /// Store the converged ground state of the current time step.
    /** Must be called before the atoms are moved: the overlap operator depends on the atomic positions. */
    virtual void
    push_back_history(K_point_set& kset__, Density const& density__, Potential& potential__) = 0;

    /// Generate the initial guess for the new atomic positions from the stored time steps.
    /** Must be called after the ground state was updated with the new atomic positions. Wave-functions, band energies,
     *  occupancies, density and potential are replaced.
     *
     *  \return False if the wave-functions were not extrapolated and have to be initialized by the caller. */
    virtual bool
    extrapolate(K_point_set& kset__, Density& density__, Potential& potential__) const = 0;
};

/// Linear extrapolation of the density (pseudopotential case).
/** The largest part of the change of the density in a time step is the charge moving together with the atoms. It is
 *  described by the superposition of atomic densities \f$ \rho^{at}_{n} \f$, which is known at the new positions. Only
 *  the remaining deformation density is extrapolated:
 *  \f[
 *    \tilde \rho = \rho^{at}_{n+1} + 2 \delta_{n} - \delta_{n-1}, \quad \delta_{n} = \rho_{n} - \rho^{at}_{n}
 *  \f]
 *  The plane-wave coefficients are multiplied by the unit cell volume before the extrapolation, such that the charge is
 *  also conserved if the cell changes. Magnetization and the density matrices of the ultrasoft and PAW atoms, which are
 *  defined in the frame of the atom, are extrapolated linearly, unless the magnetization is already known from
 *  extrapolated wave-functions. If only one time step is known, \f$ \delta_{n} \f$ is used.
 */
class LinearDensityExtrapolation
{
  public:
    void
    push_back_history(Density const& density__);

    /// Replace the density; return false if there is no history.
    /** \param [in] keep_magnetization__ Replace only the charge density. The magnetization does not follow the atoms by
     *  itself, it has no counterpart in the superposition of atomic densities. If extrapolated wave-functions are
     *  available, the magnetization computed from them is more accurate. */
    bool
    extrapolate(Density& density__, bool keep_magnetization__) const;

  private:
    struct state_t
    {
        /// Local plane-wave coefficients of the deformation density and magnetization times the unit cell volume.
        std::vector<std::vector<std::complex<double>>> f_pw;
        /// Density matrices of all atoms.
        std::vector<std::vector<std::complex<double>>> dm;
    };
    /// Last two time steps, the most recent is the first.
    std::deque<state_t> history_;
};

/// Linear extrapolation of the wave-functions and of the subspace Hamiltonian.
/** Let \f$ \Psi_{n} \f$ be the wave-functions of all computed bands at step n, \f$ E_{n} \f$ the diagonal matrix of
 *  band energies and \f$ S_{n} \f$ the overlap operator. The wave-functions are extrapolated using the projector on the
 *  previous subspace, which removes the arbitrary phases and rotations between two time steps:
 *  \f[
 *    \tilde \Psi = 2 \Psi_{n} - \Psi_{n-1} O, \quad O = \langle \Psi_{n-1} | S_{n-1} | \Psi_{n} \rangle
 *  \f]
 *  and are then Löwdin-orthonormalized with \f$ S_{n+1} \f$.
 *
 *  This defines only the space spanned by the bands. It is sufficient if all bands are fully occupied. If the
 *  subspace also contains (partially) empty bands, as in metals, the density depends on the rotation between the states
 *  _inside_ of the subspace, to which the projector is blind. The density matrix is
 *  \f$ \Psi f(H) \Psi^{\dagger} \f$ and what has to be extrapolated in addition is the matrix H of the Hamiltonian
 *  in the subspace. At step n it is \f$ E_{n} \f$, and at step n-1, in the same gauge, \f$ O^{\dagger} E_{n-1} O \f$:
 *  \f[
 *    \tilde H = 2 E_{n} - \Big( O^{\dagger} E_{n-1} O + \frac{1}{2} \{ E_{n}, 1 - O^{\dagger} O \} \Big)
 *  \f]
 *  The last term is for the bands at the upper end of the subspace. They are not separated from the higher bands by a
 *  gap and can leave the subspace, so that O is not unitary. The part of a state which was not in the previous
 *  subspace is kept at its current energy. This makes the result independent of the zero of energy.
 *
 *  Eigen-vectors of \f$ \tilde H \f$ rotate the wave-functions, and its eigen-values determine the Fermi level and the
 *  occupancies. H is a smooth function of time also when bands cross and at degeneracies, in contrast to the sorted
 *  band energies. With a finite smearing width the same is true for f(H).
 *
 *  Optionally, the density computed from the extrapolated wave-functions is replaced by the extrapolated density, see
 *  LinearDensityExtrapolation. Both can be used independently. If only the density is extrapolated, the last
 *  wave-functions are kept and re-orthonormalized: together with an accurate density they are a much better guess than
 *  atomic orbitals.
 */
class LinearWfcExtrapolation : public MDExtrapolation
{
  public:
    explicit LinearWfcExtrapolation(bool wave_functions__ = true, bool density__ = false)
        : extrapolate_wf_(wave_functions__)
        , extrapolate_rho_(density__)
    {
    }

    void
    push_back_history(K_point_set& kset__, Density const& density__, Potential& potential__) override;

    bool
    extrapolate(K_point_set& kset__, Density& density__, Potential& potential__) const override;

    /// State of a single k-point at a given time step.
    struct kp_state_t
    {
        /// Wave-functions.
        std::shared_ptr<wf::Wave_functions<double>> psi;
        /// S|psi>; points to psi if the overlap operator is the identity.
        std::shared_ptr<wf::Wave_functions<double>> spsi;
        /// Band energies for each spin channel.
        std::vector<std::vector<double>> energy;
    };

  private:
    bool extrapolate_wf_;
    bool extrapolate_rho_;
    LinearDensityExtrapolation rho_;
    /// Last two time steps, the most recent is the first. States of the local k-points are stored in the host memory.
    std::deque<std::map<int, kp_state_t>> history_;
};

} // namespace md

} // namespace sirius

#endif
