/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file density.hpp
 *
 *  \brief Contains definition and partial implementation of sirius::Density class.
 */

#ifndef __DENSITY_HPP__
#define __DENSITY_HPP__

#include <iomanip>
#include "function3d/field4d.hpp"
#include "function3d/paw_field4d.hpp"
#include "function3d/periodic_function.hpp"
#include "function3d/spheric_function_set.hpp"
#include "function3d/make_periodic_function.hpp"
#include "k_point/k_point_set.hpp"
#include "mixer/mixer.hpp"
#include "compact_mixer.hpp"
#include "occupation_matrix.hpp"
#include "density_matrix.hpp"
#include "core/math_tools.hpp"

#if defined(SIRIUS_GPU)
extern "C" {

void
update_density_rg_1_real_gpu_float(int size__, float const* psi_rg__, float wt__, float* density_rg__);

void
update_density_rg_1_real_gpu_double(int size__, double const* psi_rg__, double wt__, double* density_rg__);

void
update_density_rg_1_complex_gpu_float(int size__, std::complex<float> const* psi_rg__, float wt__, float* density_rg__);

void
update_density_rg_1_complex_gpu_double(int size__, std::complex<double> const* psi_rg__, double wt__,
                                       double* density_rg__);

void
update_density_rg_2_gpu_float(int size__, std::complex<float> const* psi_rg_up__,
                              std::complex<float> const* psi_rg_dn__, float wt__, float* density_x_rg__,
                              float* density_y_rg__);

void
update_density_rg_2_gpu_double(int size__, std::complex<double> const* psi_rg_up__,
                               std::complex<double> const* psi_rg_dn__, double wt__, double* density_x_rg__,
                               double* density_y_rg__);

void
generate_dm_pw_gpu(int num_atoms__, int num_gvec_loc__, int num_beta__, double const* atom_pos__, int const* gvx__,
                   int const* gvy__, int const* gvz__, double* phase_factors__, double const* dm__, double* dm_pw__,
                   int stream_id__);

void
sum_q_pw_dm_pw_gpu(int num_gvec_loc__, int nbf__, double const* q_pw__, int ldq__, double const* dm_pw__, int ldd__,
                   double const* sym_weight__, std::complex<double>* rho_pw__, int stream_id__);
}
#endif

namespace sirius {

class LAPW_radial_basis;

/// Use Kuebler's trick to get rho_up and rho_dn from density and magnetisation.
inline auto
get_rho_up_dn(int num_mag_dims__, double rho__, r3::vector<double> mag__)
{
    if (rho__ < 0.0) {
        return std::array<double, 2>({0, 0});
    }

    double mag{0};
    if (num_mag_dims__ == 1) { /* collinear case */
        mag = mag__[0];
        /* fix numerical noise at high values of magnetization */
        if (std::abs(mag) > rho__) {
            mag = sign(mag) * rho__;
        }
    } else { /* non-collinear case */
        /* fix numerical noise at high values of magnetization */
        mag = std::min(mag__.length(), rho__);
    }

    return std::array<double, 2>({0.5 * (rho__ + mag), 0.5 * (rho__ - mag)});
}

/// PAW density storage.
template <typename T>
class PAW_density : public PAW_field4D<T>
{
  public:
    PAW_density(Unit_cell const& uc__)
        : PAW_field4D<T>("PAW density", uc__, false)
    {
    }

    auto&
    ae_density(int i__, int ja__)
    {
        return this->ae_component(i__)[ja__];
    }

    auto const&
    ae_density(int i__, int ja__) const
    {
        return this->ae_component(i__)[ja__];
    }

    auto&
    ps_density(int i__, int ja__)
    {
        return this->ps_component(i__)[ja__];
    }

    auto const&
    ps_density(int i__, int ja__) const
    {
        return this->ps_component(i__)[ja__];
    }
};

/// Generate charge density and magnetization from occupied spinor wave-functions.
/** Let's start from the definition of the complex density matrix:
    \f[
    \rho_{\sigma' \sigma}({\bf r}) =
     \sum_{j{\bf k}} n_{j{\bf k}} \Psi_{j{\bf k}}^{\sigma*}({\bf r}) \Psi_{j{\bf k}}^{\sigma'}({\bf r}) =
     \frac{1}{2} \left( \begin{array}{cc} \rho({\bf r})+m_z({\bf r}) &
            m_x({\bf r})-im_y({\bf r}) \\ m_x({\bf r})+im_y({\bf r}) & \rho({\bf r})-m_z({\bf r}) \end{array} \right)
    \f]
    We notice that the diagonal components of the density matrix are actually real and the off-diagonal components are
    expressed trough two independent functions \f$ m_x({\bf r}) \f$ and \f$ m_y({\bf r}) \f$. Having this in mind we
    will work with a slightly different object, namely a real density matrix, defined as a 1-, 2- or 4-dimensional
    (depending on the number of magnetic components) vector with the following elements:
        - \f$ [ \rho({\bf r}) ] \f$ in case of non-magnetic configuration
        - \f$ [ \rho_{\uparrow \uparrow}({\bf r}), \rho_{\downarrow \downarrow}({\bf r}) ]  =
              [ \frac{\rho({\bf r})+m_z({\bf r})}{2}, \frac{\rho({\bf r})-m_z({\bf r})}{2} ] \f$ in case of collinear
           magnetic configuration
        - \f$ [ \rho_{\uparrow \uparrow}({\bf r}), \rho_{\downarrow \downarrow}({\bf r}),
                2 \Re \rho_{\uparrow \downarrow}({\bf r}), -2 \Im \rho_{\uparrow \downarrow}({\bf r}) ] =
              [ \frac{\rho({\bf r})+m_z({\bf r})}{2}, \frac{\rho({\bf r})-m_z({\bf r})}{2},
                m_x({\bf r}),  m_y({\bf r}) ] \f$ in the general case of non-collinear magnetic configuration

    At this point it is straightforward to compute the density and magnetization in the interstitial
    (see Density::add_k_point_contribution_rg()). The muffin-tin part of the density and magnetization is obtained
    in a slighlty more complicated way. Recall the expansion of spinor wave-functions inside the muffin-tin
    \f$ \alpha \f$:
    \f[
    \Psi_{j{\bf k}}^{\sigma}({\bf r}) = \sum_{\xi}^{N_{\xi}^{\alpha}} {S_{\xi}^{\sigma j {\bf k},\alpha}}
    f_{\ell_{\xi} \lambda_{\xi}}^{\alpha}(r)Y_{\ell_{\xi}m_{\xi}}(\hat {\bf r})
    \f]
    which we insert into expression for the complex density matrix:
    \f[
    \rho_{\sigma' \sigma}({\bf r}) = \sum_{j{\bf k}} n_{j{\bf k}} \sum_{\xi}^{N_{\xi}^{\alpha}}
        S_{\xi}^{\sigma j {\bf k},\alpha*} f_{\ell_{\xi} \lambda_{\xi}}^{\alpha}(r)
        Y_{\ell_{\xi}m_{\xi}}^{*}(\hat {\bf r}) \sum_{\xi'}^{N_{\xi'}^{\alpha}} S_{\xi'}^{\sigma' j{\bf k},\alpha}
        f_{\ell_{\xi'} \lambda_{\xi'}}^{\alpha}(r)Y_{\ell_{\xi'}m_{\xi'}}(\hat {\bf r})
    \f]
    First, we eliminate a sum over bands and k-points by forming an auxiliary density tensor:
    \f[
    D_{\xi \sigma, \xi' \sigma'}^{\alpha} = \sum_{j{\bf k}} n_{j{\bf k}} S_{\xi}^{\sigma j {\bf k},\alpha*}
      S_{\xi'}^{\sigma' j {\bf k},\alpha}
    \f]
    The expression for complex density matrix simplifies to:
    \f[
    \rho_{\sigma' \sigma}({\bf r}) =  \sum_{\xi \xi'} D_{\xi \sigma, \xi' \sigma'}^{\alpha}
        f_{\ell_{\xi} \lambda_{\xi}}^{\alpha}(r)Y_{\ell_{\xi}m_{\xi}}^{*}(\hat {\bf r})
        f_{\ell_{\xi'} \lambda_{\xi'}}^{\alpha}(r)Y_{\ell_{\xi'}m_{\xi'}}(\hat {\bf r})
    \f]
    Now we can switch to the real density matrix and write its' expansion in real spherical harmonics. Let's take
    non-magnetic case as an example:
    \f[
    \rho({\bf r}) = \sum_{\xi \xi'} D_{\xi \xi'}^{\alpha}
        f_{\ell_{\xi} \lambda_{\xi}}^{\alpha}(r)Y_{\ell_{\xi}m_{\xi}}^{*}(\hat {\bf r})
        f_{\ell_{\xi'} \lambda_{\xi'}}^{\alpha}(r)Y_{\ell_{\xi'}m_{\xi'}}(\hat {\bf r}) =
        \sum_{\ell_3 m_3} \rho_{\ell_3 m_3}^{\alpha}(r) R_{\ell_3 m_3}(\hat {\bf r})
    \f]
    where
    \f[
    \rho_{\ell_3 m_3}^{\alpha}(r) = \sum_{\xi \xi'} D_{\xi \xi'}^{\alpha} f_{\ell_{\xi} \lambda_{\xi}}^{\alpha}(r)
        f_{\ell_{\xi'} \lambda_{\xi'}}^{\alpha}(r) \langle Y_{\ell_{\xi}m_{\xi}} | R_{\ell_3 m_3} |
          Y_{\ell_{\xi'}m_{\xi'}} \rangle
    \f]
    We are almost done. Now it is time to switch to the full index notation
    \f$ \xi \rightarrow \{ \ell \lambda m \} \f$ and sum over \a m and \a m' indices:
    \f[
    \rho_{\ell_3 m_3}^{\alpha}(r) = \sum_{\ell \lambda, \ell' \lambda'} f_{\ell \lambda}^{\alpha}(r)
       f_{\ell' \lambda'}^{\alpha}(r) d_{\ell \lambda, \ell' \lambda', \ell_3 m_3}^{\alpha}
    \f]
    where
    \f[
    d_{\ell \lambda, \ell' \lambda', \ell_3 m_3}^{\alpha} =
        \sum_{mm'} D_{\ell \lambda m, \ell' \lambda' m'}^{\alpha}
        \langle Y_{\ell m} | R_{\ell_3 m_3} | Y_{\ell' m'} \rangle
    \f]
    This is our final answer: radial components of density and magnetization are expressed as a linear combination of
    quadratic forms in radial functions.

    \note density and potential are allocated as global function because it's easier to load and save them.
    \note In case of full-potential calculation valence + core electron charge density is computed.
    \note In tcase of pseudopotential valence charge density is computed.
 */
class Density : public Field4D
{
  private:
    /// Alias to ctx_.unit_cell()
    Unit_cell& unit_cell_;

    /// Density matrix for all atoms.
    /** This is a global matrix, meaning that each MPI rank holds the full copy. This simplifies the symmetrization. */
    std::unique_ptr<density_matrix_t> density_matrix_;

    /// Local fraction of atoms with PAW correction.
    std::unique_ptr<PAW_density<double>> paw_density_;

    /// Occupation matrix of the LDA+U method.
    std::unique_ptr<Occupation_matrix> occupation_matrix_;

    /// Density and magnetization on the coarse FFT mesh.
    /** Coarse FFT grid is enough to generate density and magnetization from the wave-functions. The components
        of the <tt>rho_mag_coarse</tt> vector have the following order:
        \f$ \{\rho({\bf r}), m_z({\bf r}), m_x({\bf r}), m_y({\bf r}) \} \f$.
     */
    std::array<std::unique_ptr<Smooth_periodic_function<double>>, 4> rho_mag_coarse_;

    /// Pointer to pseudo core charge density
    /** In the case of pseudopotential we need to know the non-linear core correction to the
        exchange-correlation energy which is introduced trough the pseudo core density:
        \f$ E_{xc}[\rho_{val} + \rho_{core}] \f$. The 'pseudo' reflects the fact that
        this density integrated does not reproduce the total number of core elctrons.
     */
    std::unique_ptr<Smooth_periodic_function<double>> rho_pseudo_core_{nullptr};

    /// Valence tau and its collinear spin difference, mixed with rho/magnetization.
    std::unique_ptr<Field4D> kinetic_density_;
    bool external_xc_registered_{false};

    /// Fast mapping between composite lm index and corresponding orbital quantum number.
    std::vector<int> l_by_lm_;

    /// Density mixer.
    /** Mix the following objects: density, x-,y-,z-components of magnetisation, density matrix and
        PAW density of atoms. */
    std::unique_ptr<mixer::Mixer<Periodic_function<double>, Periodic_function<double>, Periodic_function<double>,
                                 Periodic_function<double>, density_matrix_t, PAW_density<double>, Hubbard_matrix,
                                 Periodic_function<double>, Periodic_function<double>, Periodic_function<double>,
                                 Periodic_function<double>>>
            mixer_;

    /// Mixer which replaces the one above, see mixer_init().
    std::unique_ptr<Compact_mixer> compact_mixer_;

    /// Metric of PAW densities for each atom type, computed on demand.
    std::map<int, std::vector<double>> paw_metric_;

    /// Core charge density.
    /** All-electron core charge density of the LAPW method. It is recomputed on every SCF iteration due to
        the change of effective potential. */
    std::vector<std::vector<double>> ae_core_charge_density_;
    std::vector<std::vector<double>> ae_core_tau_;

    /// Last converged core energies, indexed by local atom symmetry class and atomic level.
    std::vector<std::vector<double>> core_level_energies_;

    /// Core eigen-value sum.
    std::vector<double> core_eval_sum_;

    /// Core leakage.
    std::vector<double> core_leakage_;

    /// Generate atomic densities in the case of PAW.
    void
    generate_paw_density(paw_atom_index_t::local iapaw__);

    /// Reduce complex density matrix over magnetic quantum numbers
    /** The following operation is performed:
        \f[
            n_{\ell \lambda, \ell' \lambda', \ell_3 m_3}^{\alpha} =
                \sum_{mm'} D_{\ell \lambda m, \ell' \lambda' m'}^{\alpha}
                \langle Y_{\ell m} | R_{\ell_3 m_3} | Y_{\ell' m'} \rangle
        \f]
     */
    template <int num_mag_dims>
    void
    reduce_density_matrix(Atom_type const& atom_type__, mdarray<std::complex<double>, 3> const& zdens__,
                          mdarray<double, 3>& mt_density_matrix__);

    /// Add k-point contribution to the density matrix in the canonical form.
    /** In case of full-potential LAPW complex density matrix has the following expression:
        \f[
            d_{\xi \sigma, \xi' \sigma'}^{\alpha} = \sum_{j{\bf k}} n_{j{\bf k}}
                S_{\xi}^{\sigma j {\bf k},\alpha*} S_{\xi'}^{\sigma' j {\bf k},\alpha}
        \f]

        where \f$ S_{\xi}^{\sigma j {\bf k},\alpha} \f$ are the expansion coefficients of
        spinor wave functions inside muffin-tin spheres.

        In case of LDA+U the occupation matrix is also computed. It has the following expression:
        \f[
            n_{\ell,mm'}^{\sigma \sigma'} = \sum_{i {\bf k}}^{occ} \int_{0}^{R_{MT}} r^2 dr
                      \Psi_{\ell m}^{i{\bf k}\sigma *}({\bf r}) \Psi_{\ell m'}^{i{\bf k}\sigma'}({\bf r})
        \f]

        In case of ultrasoft pseudopotential the following density matrix has to be computed for each atom:
        \f[
             d_{\xi \xi'}^{\alpha} = \langle \beta_{\xi}^{\alpha} | \hat N | \beta_{\xi'}^{\alpha} \rangle =
               \sum_{j {\bf k}} \langle \beta_{\xi}^{\alpha} | \Psi_{j{\bf k}} \rangle n_{j{\bf k}}
               \langle \Psi_{j{\bf k}} | \beta_{\xi'}^{\alpha} \rangle
        \f]
        Here \f$ \hat N = \sum_{j{\bf k}} | \Psi_{j{\bf k}} \rangle n_{j{\bf k}} \langle \Psi_{j{\bf k}} | \f$ is
        the occupancy operator written in spectral representation.

        \tparam T  Precision type of wave-functions.
        \tparam F  Type of the wave-functions inner product (used in pp-pw).
     */
    template <typename T, typename F>
    void
    add_k_point_contribution_dm(K_point<T>& kp__, mdarray<std::complex<double>, 4>& density_matrix__);

    /// Add k-point contribution to the density and magnetization defined on the regular FFT grid.
    template <typename T>
    void
    add_k_point_contribution_rg(K_point<T>* kp__, std::array<wf::Wave_functions_fft<T>, 2> const& wf_fft__);

    /// Generate valence density in the muffin-tins
    void
    generate_valence_mt(LAPW_radial_basis const& basis__);

    /// Generate pseudo core charge density needed for non-linear core correction.
    void
    generate_pseudo_core_charge_density();

    /// Second half of generate_valence(): from the contributions of all k-points to the density on the fine grid.
    /** Without augment__ the augmentation charge is left out. */
    void
    complete_valence(bool augment__ = true);

    /// Add extra charge to the average density and compare it with the number of electrons.
    void
    finish_average_density();

    /// Second half of generate(): kinetic density, core contribution, symmetrization and PAW density.
    /** With augment__ the augmentation charge is added here, from the symmetrized density matrix. */
    template <typename T>
    void
    complete(K_point_set const& ks__, LAPW_radial_basis const* lapw_basis__, bool symmetrize__, bool add_core__,
             bool transform_to_rg__, bool paw__, bool augment__ = false);

  public:
    /// Meta-GGA enables tau automatically. Other callers can request its storage explicitly.
    Density(Simulation_context& ctx__, bool kinetic_density__ = false);

    /// Update internal parameters after a change of lattice vectors or atomic coordinates.
    void
    update();

    /// Find the total leakage of the core states out of the muffin-tins
    double
    core_leakage() const;

    /// Find total sum of core eigen-values.
    double
    core_eval_sum() const;

    /// Generate initial charge density and magnetization
    void
    initial_density();

    void
    initial_density_pseudo();

    void
    initial_density_full_pot();

    void
    normalize();

    /// Check total density for the correct number of electrons.
    bool
    check_num_electrons() const;

    /// Generate charge density of core states
    void
    generate_core_charge_density(std::vector<std::vector<double>> const& vs__,
                                 LAPW_radial_basis const* point_basis__ = nullptr);

    /// Generate full charge density (valence + core) and magnetization from the wave functions.
    /** This function calls generate_valence() and then in case of full-potential LAPW method adds a core density
        to get the full charge density of the system. Density is generated in spectral representation, i.e.
        plane-wave coefficients in the interstitial and spherical harmonic components in the muffin-tins.
     */
    template <typename T>
    void
    generate(K_point_set const& ks__, LAPW_radial_basis const* lapw_basis__, bool symmetrize__, bool add_core__,
             bool transform_to_rg__);

    template <typename T>
    void
    generate(K_point_set const& ks__, LAPW_radial_basis const& lapw_basis__, bool symmetrize__, bool add_core__,
             bool transform_to_rg__)
    {
        generate<T>(ks__, &lapw_basis__, symmetrize__, add_core__, transform_to_rg__);
    }

    /// PW density generation does not require a LAPW radial basis.
    template <typename T>
    void
    generate(K_point_set const& ks__, bool symmetrize__, bool add_core__, bool transform_to_rg__)
    {
        generate<T>(ks__, nullptr, symmetrize__, add_core__, transform_to_rg__);
    }

    /// Generate valence charge density and magnetization from the wave functions.
    /** The interstitial density is generated on the coarse FFT grid and then transformed to the PW domain.
        After symmetrization and mixing and before the generation of the XC potential density is transformted to the
        real-space domain and checked for the number of electrons.
     */
    template <typename T>
    void
    generate_valence(K_point_set const& ks__, LAPW_radial_basis const* basis__);

    template <typename T>
    void
    generate_valence(K_point_set const& ks__, LAPW_radial_basis const& basis__)
    {
        generate_valence<T>(ks__, &basis__);
    }

    /// Set to zero everything that generate_valence() accumulates over k-points.
    /** With only_pw__ the old values on the real-space grid are kept, for generate_from_smooth_valence(). */
    void
    zero_valence(bool only_pw__ = false);

    /// Smooth valence density (j = 0) and magnetization (j = 1,2,3 for z,x,y) on the coarse FFT grid.
    auto&
    rho_mag_coarse(int j__)
    {
        return *rho_mag_coarse_[j__];
    }

    /// Same as generate(), but the k-point sums were done by somebody else.
    /** The sums over k-points of the smooth density on the coarse grid, of the density matrix and of the occupation
     *  matrix must be stored in rho_mag_coarse(), density_matrix() and occupation_matrix(). With only_pw__ the density on
     *  the real-space grid and the PAW density are not generated, see mixer_init(). */
    void
    generate_from_smooth_valence(K_point_set const& ks__, bool symmetrize__, bool only_pw__ = false);

    /// Generate unsymmetrized smooth valence kinetic-energy densities from occupied orbitals.
    /** Returns one total component for a nonmagnetic calculation, or separate
     *  up/down components for a collinear calculation, or total/z/x/y for spinors, on the fine density grid
     *  in both real and reciprocal space. PAW augmentation, muffin-tin terms,
     *  and core contributions are not included. Currently requires CPU orbitals
     *  and FFTs. This does not enable a tau-dependent functional in the SCF loop.
     */
    template <typename T>
    std::vector<Smooth_periodic_function<double>>
    generate_smooth_kinetic_density(K_point_set const& ks__) const;

    /// Thomas-Fermi plus von Weizsaecker starting guess from the current density.
    void
    initial_kinetic_density();

    bool
    has_kinetic_density() const
    {
        return bool(kinetic_density_);
    }

    auto&
    kinetic_density();

    auto const&
    kinetic_density() const;

    /// Add augmentation charge Q(r).
    /** Restore valence density by adding the Q-operator constribution.
        The following term is added to the valence density, generated by the pseudo wave-functions:
        \f[
            \tilde \rho({\bf G}) = \sum_{\alpha} \sum_{\xi \xi'} d_{\xi \xi'}^{\alpha} Q_{\xi' \xi}^{\alpha}({\bf G})
        \f]
        Plane-wave coefficients of the Q-operator for a given atom \f$ \alpha \f$ can be obtained from the
        corresponding coefficients of the Q-operator for a given atom \a type A:
        \f[
             Q_{\xi' \xi}^{\alpha(A)}({\bf G}) = e^{-i{\bf G}\tau_{\alpha(A)}} Q_{\xi' \xi}^{A}({\bf G})
        \f]
        We use this property to split the sum over atoms into sum over atom types and inner sum over atoms of the
        same type:
        \f[
             \tilde \rho({\bf G}) = \sum_{A} \sum_{\xi \xi'} Q_{\xi' \xi}^{A}({\bf G}) \sum_{\alpha(A)}
                d_{\xi \xi'}^{\alpha(A)} e^{-i{\bf G}\tau_{\alpha(A)}} =
                \sum_{A} \sum_{\xi \xi'} Q_{\xi' \xi}^{A}({\bf G}) d_{\xi \xi'}^{A}({\bf G})
        \f]
        where
        \f[
            d_{\xi \xi'}^{A}({\bf G}) = \sum_{\alpha(A)} d_{\xi \xi'}^{\alpha(A)} e^{-i{\bf G}\tau_{\alpha(A)}}
        \f]
     */
    void
    augment();

    /// Generate augmentation charge density.
    mdarray<std::complex<double>, 2>
    generate_rho_aug(bool stars__ = false) const;

    /// Return core leakage for a specific atom symmetry class
    inline auto
    core_leakage(int ic) const
    {
        return core_leakage_[ic];
    }

    inline auto
    core_eval_sum(int ic) const
    {
        return core_eval_sum_[ic];
    }

    /// Return const reference to charge density (scalar functions).
    inline auto const&
    rho() const
    {
        return this->scalar();
    }

    /// Return charge density (scalar functions).
    inline auto&
    rho()
    {
        return const_cast<Periodic_function<double>&>(static_cast<Density const&>(*this).rho());
    }

    inline auto&
    mag(int i)
    {
        return this->vector(i);
    }

    inline auto const&
    mag(int i) const
    {
        return this->vector(i);
    }

    inline auto&
    rho_pseudo_core()
    {
        return *rho_pseudo_core_;
    }

    inline auto const&
    rho_pseudo_core() const
    {
        return *rho_pseudo_core_;
    }

    inline auto const&
    density_mt(atom_index_t::local ialoc__) const;

    /// Generate \f$ n_1 \f$  and \f$ \tilde{n}_1 \f$ in lm components.
    void
    generate_paw_density();

    /// Return list of pointers to all-electron PAW density function for a given local index of atom with PAW potential.
    inline auto
    paw_ae_density(int ia__) const;

    /// Return list of pointers to pseudo PAW density function for a given local index of atom with PAW potential.
    inline auto
    paw_ps_density(int ia__) const;

    void
    mixer_input();

    void
    mixer_output();

    /// Initialize density mixer.
    /** With compact__ the mixer with a small history is used if it is possible. It gives the same density, but it takes
     *  only plane-wave coefficients and matrices as input: the density on the real-space grid and PAW densities need not
     *  be generated before mix(). Returns true if this mixer is used. */
    bool
    mixer_init(config_t::mixer_t const& mixer_cfg__, bool compact__ = false);

    /// Use the mixer of a previous SCF loop, see Compact_mixer::restart(). Returns false if it does not fit.
    bool
    mixer_restart(std::unique_ptr<Compact_mixer> mixer__, std::vector<int> const& gvec_map__ = {})
    {
        mixer_.reset();
        compact_mixer_.reset();
        if (mixer__ && mixer__->restart(*this, gvec_map__)) {
            compact_mixer_ = std::move(mixer__);
        }
        return compact_mixer_ != nullptr;
    }

    /// Take the compact mixer away, null if it is not used.
    std::unique_ptr<Compact_mixer>
    release_mixer()
    {
        return std::move(compact_mixer_);
    }

    /// Coefficients of PAW densities of an atom in products of its radial functions.
    /** The density (or a component of magnetization) is
     *  \f$ \sum_{p} c_{p,\ell m} f_{p\ell}(r) R_{\ell m}(\hat r) \f$, where p is a pair of radial functions. The all-electron and
     *  the pseudo density have the same coefficients. The order of indices is (p, lm, component). */
    void
    paw_coefficients(int ia__, double* c__) const;

    /// Matrices to compute the inner product of two PAW densities from their coefficients, one for each l.
    std::vector<double> const&
    paw_metric(Atom_type const& type__);

    /// Mix new density.
    double
    mix();

    inline auto const&
    density_matrix(int ia__) const
    {
        return (*density_matrix_)[ia__];
    }

    inline auto&
    density_matrix(int ia__)
    {
        return (*density_matrix_)[ia__];
    }

    /// Return density matrix for all atoms of a given type in auxiliary form.
    mdarray<double, 3>
    density_matrix_aux(Atom_type const& atom_type__) const;

    mdarray<double, 2>
    density_matrix_aux(typename atom_index_t::global ia__) const;

    /// Calculate approximate atomic magnetic moments in case of PP-PW.
    std::vector<double>
    compute_atomic_mag_mom(int j__) const;

    /// Get total magnetization and also contributions from interstitial and muffin-tin parts.
    /** In case of PP-PW there are no real muffin-tins. Instead, a value of magnetization inside atomic
     *  sphere with some chosen radius is returned.
     */
    std::array<periodic_function_integrate_t<double>, 3>
    get_magnetisation() const;

    void
    print_info(std::ostream& out__) const;

    inline auto const&
    occupation_matrix() const
    {
        return *occupation_matrix_;
    }

    inline auto&
    occupation_matrix()
    {
        return *occupation_matrix_;
    }

    inline auto const&
    paw_density() const
    {
        return *paw_density_;
    }

    /// Check density at MT boundary
    void
    check_density_continuity_at_mt();

    void
    save(std::string name__) const;

    void
    load(std::string name__);

    void
    save_to_xsf();

    void
    save_to_ted();

    void
    save_to_xdmf();
};

inline auto&
Density::kinetic_density()
{
    if (!kinetic_density_) {
        RTE_THROW("kinetic density was not enabled before constructing Density");
    }
    return *kinetic_density_;
}

inline auto const&
Density::kinetic_density() const
{
    if (!kinetic_density_) {
        RTE_THROW("kinetic density was not enabled before constructing Density");
    }
    return *kinetic_density_;
}

inline auto const&
Density::density_mt(atom_index_t::local ialoc__) const
{
    auto ia = ctx_.unit_cell().spl_num_atoms().global_index(ialoc__);
    return rho().mt()[ia];
}

inline auto
Density::paw_ae_density(int ia__) const
{
    std::vector<Flm const*> result(ctx_.num_mag_dims() + 1);
    for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
        result[j] = &paw_density_->ae_density(j, ia__);
    }
    return result;
}

inline auto
Density::paw_ps_density(int ia__) const
{
    std::vector<Flm const*> result(ctx_.num_mag_dims() + 1);
    for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
        result[j] = &paw_density_->ps_density(j, ia__);
    }
    return result;
}

inline void
copy(Density const& src__, Density& dest__, bool only_pw__ = false)
{
    if (src__.has_kinetic_density() != dest__.has_kinetic_density() ||
        (src__.has_kinetic_density() && &src__.ctx() != &dest__.ctx())) {
        RTE_THROW("kinetic-density copy requires matching storage in the same context");
    }
    for (int j = 0; j < src__.ctx().num_mag_dims() + 1; j++) {
        if (only_pw__) {
            /* real-space values of the source are not up to date */
            copy(src__.component(j).rg().f_pw_local(), dest__.component(j).rg().f_pw_local());
        } else {
            copy(src__.component(j).rg(), dest__.component(j).rg());
        }
        if (src__.has_kinetic_density()) {
            copy(src__.kinetic_density().component(j).rg(), dest__.kinetic_density().component(j).rg());
        }
        if (src__.ctx().full_potential()) {
            copy(src__.component(j).mt(), dest__.component(j).mt());
            if (src__.has_kinetic_density()) {
                copy(src__.kinetic_density().component(j).mt(), dest__.kinetic_density().component(j).mt());
            }
        }
    }
    for (int ia = 0; ia < src__.ctx().unit_cell().num_atoms(); ia++) {
        copy(src__.density_matrix(ia), dest__.density_matrix(ia));
    }
    if (src__.ctx().hubbard_correction()) {
        copy(src__.occupation_matrix(), dest__.occupation_matrix());
    }
}

template <bool add_pseudo_core__>
inline auto
get_rho_up_dn(Density const& density__, double add_delta_rho_xc__ = 0.0, double add_delta_mag_xc__ = 0.0)
{
    PROFILE("sirius::get_rho_up_dn");

    auto& ctx      = const_cast<Simulation_context&>(density__.ctx());
    int num_points = ctx.spfft<double>().local_slice_size();
    /* a look-up in the input is too slow for the loop over points */
    int const num_mag_dims = ctx.num_mag_dims();

    auto rho_up = std::make_unique<Smooth_periodic_function<double>>(ctx.spfft<double>(), ctx.gvec_fft_sptr());
    auto rho_dn = std::make_unique<Smooth_periodic_function<double>>(ctx.spfft<double>(), ctx.gvec_fft_sptr());

    /* compute "up" and "dn" components and also check for negative values of density */
    double rhomin{0};
    #pragma omp parallel for reduction(min : rhomin)
    for (int ir = 0; ir < num_points; ir++) {
        r3::vector<double> m;
        for (int j = 0; j < num_mag_dims; j++) {
            m[j] = density__.mag(j).rg().value(ir) * (1 + add_delta_mag_xc__);
        }

        double rho = density__.rho().rg().value(ir);
        if (add_pseudo_core__) {
            rho += density__.rho_pseudo_core().value(ir);
        }
        rho *= (1 + add_delta_rho_xc__);
        rhomin   = std::min(rhomin, rho);
        auto rud = get_rho_up_dn(num_mag_dims, rho, m);

        rho_up->value(ir) = rud[0];
        rho_dn->value(ir) = rud[1];
    }

    mpi::Communicator(ctx.spfft<double>().communicator()).allreduce<double, mpi::op_t::min>(&rhomin, 1);
    if (rhomin < 0.0 && ctx.comm().rank() == 0) {
        std::stringstream s;
        s << "Interstitial charge density has negative values" << std::endl << "most negatve value : " << rhomin;
        RTE_WARNING(s);
    }
    std::array<std::unique_ptr<Smooth_periodic_function<double>>, 2> result;
    result[0] = std::move(rho_up);
    result[1] = std::move(rho_dn);
    return result;
}

} // namespace sirius

#endif // __DENSITY_HPP__
