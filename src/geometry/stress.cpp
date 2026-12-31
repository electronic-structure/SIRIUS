/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file stress.cpp
 *
 *  \brief Contains implementation of sirius::Stress class.
 */

#include "core/r3/r3.hpp"
#include "core/profiler.hpp"
#include "k_point/k_point.hpp"
#include "non_local_functor.hpp"
#include "dft/energy.hpp"
#include "symmetry/symmetrize_stress_tensor.hpp"
#include "stress.hpp"

namespace sirius {

namespace {

/// External-XC stress for normalized PW orbitals, with sigma_mu,nu=(dE/d epsilon_mu,nu)/Omega.
/** The host gives partial cell derivatives at fixed Cartesian atoms. Affine
 *  strain adds sum_a (dE/dR_a,mu) R_a,nu. Normalization gives
 *  -delta_mu,nu integral(v_rho rho+v_tau tau)/Omega, and the tau metric gives
 *  -sum_nk f_nk w_k integral[v_tau Re((D_mu psi)* D_nu psi)]/Omega.
 *  These terms are additional to the ordinary kinetic, Hartree and ionic stress.
 */
r3::matrix<double>
external_xc_stress(Simulation_context& ctx, Density const& density, Potential& potential, K_point_set const& ks)
{
    auto geometry    = potential.external_xc_geometry(density);
    auto const& cell = ctx.unit_cell();
    r3::matrix<double> result;
    for (int mu = 0; mu < 3; mu++) {
        for (int nu = 0; nu < 3; nu++) {
            for (int j = 0; j < 3; j++) {
                result(mu, nu) += geometry.lattice[mu + 3 * j] * cell.lattice_vectors()(nu, j);
            }
            for (int ia = 0; ia < cell.num_atoms(); ia++) {
                auto r = dot(cell.lattice_vectors(), cell.atom(ia).position());
                result(mu, nu) += geometry.atoms[ia][mu] * r[nu];
            }
        }
    }
    result *= 1.0 / cell.omega();
    double normalization = sirius::inner(density.rho(), potential.xc_potential()) -
                           potential.external_xc_background_contraction() + potential.energy_vtau(density);
    for (int j = 0; j < ctx.num_mag_dims(); j++) {
        normalization += sirius::inner(density.mag(j), potential.effective_magnetic_field(j));
    }
    if (cell.augment()) {
        auto augmentation = density.generate_rho_aug();
        Smooth_periodic_function<double> q(ctx.spfft<double>(), ctx.gvec_fft_sptr());
        for (int j = 0; j < ctx.num_mag_dims() + 1; j++) {
            for (int ig = 0; ig < ctx.gvec().count(); ig++) {
                q.f_pw_local(ig) = augmentation(ig, j);
            }
            q.fft_transform(1);
            auto const& v = j == 0 ? potential.xc_potential() : potential.effective_magnetic_field(j - 1);
            normalization -= sirius::inner(q, v.rg());
        }
    }
    for (int mu = 0; mu < 3; mu++) {
        result(mu, mu) -= normalization / cell.omega();
    }

    // Use the same coarse FFT representation as the kinetic-density operator.
    int ns = ctx.num_spins();
    std::vector<Smooth_periodic_function<double>> vtau;
    for (int s = 0; s < ns; s++) {
        vtau.emplace_back(ctx.spfft_coarse<double>(), ctx.gvec_coarse_fft_sptr());
    }
    for (int ig = 0; ig < ctx.gvec_coarse().count(); ig++) {
        int fine = ctx.gvec().gvec_base_mapping(ig);
        auto v   = potential.kinetic_potential().scalar().rg().f_pw_local(fine);
        if (ns == 1) {
            vtau[0].f_pw_local(ig) = v;
        } else { // ns == 2: spin-up and spin-down channels
            auto bz                = potential.kinetic_potential().vector(0).rg().f_pw_local(fine);
            vtau[0].f_pw_local(ig) = v + bz;
            vtau[1].f_pw_local(ig) = v - bz;
        }
    }
    for (auto& v : vtau) {
        v.fft_transform(1);
    }
    r3::matrix<double> metric;
    for (auto it : ks.spl_num_kpoints()) {
        auto kp        = ks.get<double>(it.i);
        auto& fft      = kp->spfft_transform();
        auto const& gk = *kp->gkvec_fft_sptr();
        int nr         = fft.local_slice_size();
        std::vector<std::complex<double>> work(gk.count());
        mdarray<std::complex<double>, 2> gradient({nr, 3});
        for (int s = 0; s < ns; s++) {
            int nb = kp->num_occupied_bands(s);
            if (!nb) {
                continue;
            }
            wf::Wave_functions_fft<double> psi(kp->gkvec_fft_sptr(), kp->spinor_wave_functions(), wf::spin_index(s),
                                               wf::band_range(0, nb), wf::shuffle_to::fft_layout);
            for (int ib = 0; ib < psi.num_wf_local(); ib++) {
                auto band = psi.spl_num_wf().global_index(ib);
                auto phi  = psi.at(memory_t::host, 0, wf::band_index(ib));
                for (int x = 0; x < 3; x++) {
                    for (int ig = 0; ig < gk.count(); ig++) {
                        work[ig] = std::complex<double>(0, gk.gkvec_cart(ig)[x]) * phi[ig];
                    }
                    fft.backward(reinterpret_cast<double const*>(work.data()), SPFFT_PU_HOST);
                    auto ptr = fft.space_domain_data(SPFFT_PU_HOST);
                    for (int ir = 0; ir < nr; ir++) {
                        gradient(ir, x) = fft.type() == SPFFT_TRANS_R2C
                                                  ? std::complex<double>(ptr[ir], 0)
                                                  : reinterpret_cast<std::complex<double> const*>(ptr)[ir];
                    }
                }
                double weight = kp->weight() * kp->band_occupancy(band, s) /
                                (cell.omega() * fft.dim_x() * fft.dim_y() * fft.dim_z());
                for (int mu = 0; mu < 3; mu++) {
                    for (int nu = 0; nu < 3; nu++) {
                        for (int ir = 0; ir < nr; ir++) {
                            metric(mu, nu) -= weight * vtau[s].value(ir) *
                                              std::real(std::conj(gradient(ir, mu)) * gradient(ir, nu));
                        }
                    }
                }
            }
        }
    }
    ctx.comm().allreduce(&metric(0, 0), 9);
    if (cell.augment() && ctx.use_symmetry()) {
        // The orbital gradient dyad was accumulated on representatives of the k-point stars.
        symmetrize_stress_tensor(cell.symmetry(), metric);
    }
    result += metric;
    return result;
}

} // namespace

template <typename T, typename F>
void
Stress::calc_stress_nonloc_aux()
{
    PROFILE("sirius::Stress|nonloc");

    mdarray<real_type<F>, 2> collect_result({9, ctx_.unit_cell().num_atoms()});
    collect_result.zero();

    stress_nonloc_.zero();

    /* if there are no beta projectors then get out there */
    if (ctx_.unit_cell().max_mt_basis_size() == 0) {
        return;
    }

    print_memory_usage(ctx_.out(), FILE_LINE);

    for (auto it : kset_.spl_num_kpoints()) {
        auto kp  = kset_.get<T>(it.i);
        auto mem = ctx_.processing_unit_memory_t();
        auto mg  = kp->spinor_wave_functions().memory_guard(mem, wf::copy_to::device);
        Beta_projectors_strain_deriv<T> bp_strain_deriv(ctx_, kp->gkvec());

        add_k_point_contribution_nonlocal<T, F>(potential_, bp_strain_deriv, *kp, collect_result);
    }

    #pragma omp parallel
    {
        r3::matrix<double> tmp_stress; // TODO: test pragma omp parallel for reduction(+:stress)

        #pragma omp for
        for (int ia = 0; ia < ctx_.unit_cell().num_atoms(); ia++) {
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    tmp_stress(i, j) -= collect_result(j * 3 + i, ia);
                }
            }
        }

        #pragma omp critical
        stress_nonloc_ += tmp_stress;
    }

    ctx_.comm().allreduce(&stress_nonloc_(0, 0), 9);

    stress_nonloc_ *= (1.0 / ctx_.unit_cell().omega());

    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_nonloc_);
}

r3::matrix<double>
Stress::calc_stress_total()
{
    if (ctx_.full_potential() && ctx_.cb().external_xc_) {
        RTE_THROW("stress is not implemented for FP-LAPW point XC");
    }
    if (ctx_.meta_gga() && !ctx_.cb().external_xc_) {
        RTE_THROW("meta-GGA cell derivatives are not connected to stress yet");
    }
    calc_stress_kin();
    calc_stress_har();
    calc_stress_ewald();
    calc_stress_vloc();
    calc_stress_core();
    calc_stress_xc();
    calc_stress_us();
    calc_stress_nonloc();

    stress_hubbard_.zero();
    if (ctx_.hubbard_correction()) {
        calc_stress_hubbard();
    }

    stress_dftd3_.zero();
    if (ctx_.cfg().parameters().dftd3_correction()) {
        stress_dftd3_ = potential_.dftd3_ctx().stress();
    }

    stress_dftd4_.zero();
    if (ctx_.cfg().parameters().dftd4_correction()) {
        stress_dftd4_ = potential_.dftd4_ctx().stress();
    }

    stress_total_.zero();

    for (int mu = 0; mu < 3; mu++) {
        for (int nu = 0; nu < 3; nu++) {
            stress_total_(mu, nu) = stress_kin_(mu, nu) + stress_har_(mu, nu) + stress_ewald_(mu, nu) +
                                    stress_vloc_(mu, nu) + stress_core_(mu, nu) + stress_xc_(mu, nu) +
                                    stress_us_(mu, nu) + stress_nonloc_(mu, nu) + stress_hubbard_(mu, nu) +
                                    stress_dftd3_(mu, nu) + stress_dftd4_(mu, nu);
        }
    }
    return stress_total_;
}

r3::matrix<double>
Stress::calc_stress_hubbard()
{
    stress_hubbard_.zero();
    auto r = ctx_.unit_cell().num_hubbard_wf();
    /* if there are no beta projectors then get out there */
    /* TODO : Need to fix the case where pp have no beta projectors */
    if (ctx_.unit_cell().max_mt_basis_size() == 0) {
        RTE_THROW("Hubbard forces : Your pseudo potentials do not have beta projectors. This need a proper fix");
        return stress_hubbard_;
    }

    Q_operator<double> q_op(ctx_);

    auto nhwf = ctx_.unit_cell().num_hubbard_wf().first;

    mdarray<std::complex<double>, 4> dn({nhwf, nhwf, 2, 9});
    if (is_device_memory(ctx_.processing_unit_memory_t())) {
        dn.allocate(ctx_.processing_unit_memory_t());
    }
    for (auto it : kset_.spl_num_kpoints()) {
        auto kp = kset_.get<double>(it.i);
        dn.zero();
        if (is_device_memory(ctx_.processing_unit_memory_t())) {
            dn.zero(ctx_.processing_unit_memory_t());
        }
        auto mg1 = kp->spinor_wave_functions().memory_guard(ctx_.processing_unit_memory_t(), wf::copy_to::device);
        auto mg2 = kp->hubbard_wave_functions_S().memory_guard(ctx_.processing_unit_memory_t(), wf::copy_to::device);
        auto mg3 = kp->atomic_wave_functions().memory_guard(ctx_.processing_unit_memory_t(), wf::copy_to::device);
        auto mg4 = kp->atomic_wave_functions_S().memory_guard(ctx_.processing_unit_memory_t(), wf::copy_to::device);

        if (ctx_.num_mag_dims() == 3) {
            RTE_THROW("Hubbard stress correction is only implemented for the simple hubbard correction.");
        }

        /* compute the derivative of the occupancies numbers */
        potential_.U().compute_occupancies_stress_derivatives(*kp, q_op, dn);
        for (int dir1 = 0; dir1 < 3; dir1++) {
            for (int dir2 = 0; dir2 < 3; dir2++) {
                for (int at_lvl = 0; at_lvl < potential_.hubbard_potential().num_atomic_levels(); at_lvl++) {
                    const int ia1    = potential_.hubbard_potential().atomic_orbital(at_lvl).first;
                    const auto& atom = ctx_.unit_cell().atom(ia1);
                    const int lo     = potential_.hubbard_potential().atomic_orbital(at_lvl).second;
                    if (atom.type().lo_descriptor_hub(lo).use_for_calculation()) {
                        const int lmax_at = 2 * atom.type().lo_descriptor_hub(lo).l() + 1;
                        const int offset  = potential_.hubbard_potential().offset(at_lvl);
                        for (int ispn = 0; ispn < ctx_.num_spins(); ispn++) {
                            for (int m1 = 0; m1 < lmax_at; m1++) {
                                for (int m2 = 0; m2 < lmax_at; m2++) {
                                    stress_hubbard_(dir1, dir2) -=
                                            (potential_.hubbard_potential().local(at_lvl)(m2, m1, ispn) *
                                             dn(offset + m1, offset + m2, ispn, dir1 + 3 * dir2))
                                                    .real() /
                                            ctx_.unit_cell().omega();
                                }
                            }
                        }
                    }
                }

                double d = 0;
                for (int i = 0; i < ctx_.cfg().hubbard().nonlocal().size(); i++) {
                    auto nl = ctx_.cfg().hubbard().nonlocal(i);
                    int ia  = nl.atom_pair()[0];
                    int ja  = nl.atom_pair()[1];
                    int il  = nl.l()[0];
                    int jl  = nl.l()[1];
                    int in  = nl.n()[0];
                    int jn  = nl.n()[1];
                    auto Tr = nl.T();

                    auto z1           = std::exp(std::complex<double>(0, -twopi * dot(r3::vector<int>(Tr), kp->vk())));
                    const int at_lvl1 = potential_.hubbard_potential().find_orbital_index(ia, in, il);
                    const int at_lvl2 = potential_.hubbard_potential().find_orbital_index(ja, jn, jl);
                    const int offset1 = potential_.hubbard_potential().offset(at_lvl1);
                    const int offset2 = potential_.hubbard_potential().offset(at_lvl2);

                    for (int is = 0; is < ctx_.num_spins(); is++) {
                        for (int m2 = 0; m2 < 2 * jl + 1; m2++) {
                            for (int m1 = 0; m1 < 2 * il + 1; m1++) {
                                auto result1_ = z1 * std::conj(dn(offset2 + m2, offset1 + m1, is, dir1 + 3 * dir2)) *
                                                potential_.hubbard_potential().nonlocal(i)(m1, m2, is);
                                d += std::real(result1_);
                            }
                        }
                    }
                }
                stress_hubbard_(dir1, dir2) -= d / ctx_.unit_cell().omega();
            }
        }
    }

    /* global reduction */
    kset_.comm().allreduce(&stress_hubbard_(0, 0), 9);
    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_hubbard_);

    stress_hubbard_ = -1.0 * stress_hubbard_;

    return stress_hubbard_;
}

r3::matrix<double>
Stress::calc_stress_core()
{
    stress_core_.zero();
    if (ctx_.cb().external_xc_) {
        // Frozen core motion is included in the external XC geometry adjoint.
        return stress_core_;
    }

    bool empty = true;

    /* check if the core atomic wave functions are set up or not */
    /* if not then the core correction is simply ignored */

    for (int ia = 0; (ia < ctx_.unit_cell().num_atoms()) && empty; ia++) {
        Atom& atom = ctx_.unit_cell().atom(ia);
        if (!atom.type().ps_core_charge_density().empty()) {
            empty = false;
        }
    }

    if (empty) {
        return stress_core_;
    }

    potential_.xc_potential().rg().fft_transform(-1);

    auto q        = ctx_.gvec().shells_len();
    auto const ff = ctx_.ri().ps_core_djl_->values(q, ctx_.comm());
    auto drhoc    = make_periodic_function<true>(ctx_.unit_cell(), ctx_.gvec(), ctx_.phase_factors_t(), ff);

    double sdiag{0};
    int ig0 = ctx_.gvec().skip_g0();

    for (int igloc = ig0; igloc < ctx_.gvec().count(); igloc++) {
        auto G = ctx_.gvec().gvec_cart(gvec_index_t::local(igloc));
        auto g = G.length();

        for (int mu : {0, 1, 2}) {
            for (int nu : {0, 1, 2}) {
                stress_core_(mu, nu) -=
                        std::real(std::conj(potential_.xc_potential().rg().f_pw_local(igloc)) * drhoc[igloc]) * G[mu] *
                        G[nu] / g;
            }
        }

        sdiag += std::real(std::conj(potential_.xc_potential().rg().f_pw_local(igloc)) *
                           density_.rho_pseudo_core().f_pw_local(igloc));
    }

    if (ctx_.gvec().reduced()) {
        stress_core_ *= 2;
        sdiag *= 2;
    }
    if (ctx_.comm().rank() == 0) {
        sdiag += std::real(std::conj(potential_.xc_potential().rg().f_pw_local(0)) *
                           density_.rho_pseudo_core().f_pw_local(0));
    }

    for (int mu : {0, 1, 2}) {
        stress_core_(mu, mu) -= sdiag;
    }

    ctx_.comm().allreduce(&stress_core_(0, 0), 9);

    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_core_);

    return stress_core_;
}

r3::matrix<double>
Stress::calc_stress_xc()
{
    stress_xc_.zero();
    if (ctx_.cb().external_xc_) {
        stress_xc_ = external_xc_stress(ctx_, density_, potential_, kset_);
        return stress_xc_;
    }

    /* Calculating the exchange functional contribution can be tricky when vdw functional is present.
     * The contribution to the stress tensor coming from vdw has three terms. The first term is common
     * to all functionals E_xc - E_vxc, the second term is coming from the gradient correction and one
     * last term appears due to the non-local nature of the exchange functional (see Eq.4 of ref.
     * J. Phys.: Condens. Matter 24 (2012) 424209).
     *
     * The gradient correction should be split in two different contributions, one coming from the libxc
     * functional and one coming from libvdwxc. The PR in libvdwxc states explicitly than the last two
     * terms of Eq.4 are implemented. It means that we only need to compute the gradient corrections for
     * the libxc functionals and compute the remaining term of the stress tensor contribution of vdw with
     * libvdwxc.
     *
     * The first term of Eq.4 is common to all functionals so no special treatment is required in that
     * case. What does this imply, we need to calculate the sigma of all libxc contributions only.for
     * the gradient corrections.
     *
     */

    double e = sirius::energy_exc(density_, potential_) - sirius::energy_vxc(density_, potential_) -
               sirius::energy_bxc(density_, potential_);

    for (int l = 0; l < 3; l++) {
        stress_xc_(l, l) = e / ctx_.unit_cell().omega();
    }

    if (potential_.is_gradient_correction()) {

        r3::matrix<double> t;

        /* factor 2 in the expression for gradient correction comes from the
           derivative of sigm (which is grad(rho) * grad(rho)) */

        if (ctx_.num_spins() == 1) {
            Smooth_periodic_function<double> rhovc(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
            rhovc.zero();
            rhovc += density_.rho().rg();
            rhovc += density_.rho_pseudo_core();

            /* transform to PW domain */
            rhovc.fft_transform(-1);

            /* generate pw coeffs of the gradient */
            auto grad_rho = gradient(rhovc);

            /* gradient in real space */
            for (int x : {0, 1, 2}) {
                grad_rho[x].fft_transform(1);
            }

            for (int irloc = 0; irloc < ctx_.spfft<double>().local_slice_size(); irloc++) {
                for (int mu = 0; mu < 3; mu++) {
                    for (int nu = 0; nu < 3; nu++) {
                        t(mu, nu) += 2 * grad_rho[mu].value(irloc) * grad_rho[nu].value(irloc) *
                                     potential_.vsigma(0).value(irloc);
                    }
                }
            }
        } else {
            auto result  = get_rho_up_dn<true>(density_);
            auto& rho_up = *result[0];
            auto& rho_dn = *result[1];

            /* transform to PW domain */
            rho_up.fft_transform(-1);
            rho_dn.fft_transform(-1);

            /* generate pw coeffs of the gradient */
            auto grad_rho_up = gradient(rho_up);
            auto grad_rho_dn = gradient(rho_dn);

            /* gradient in real space */
            for (int x : {0, 1, 2}) {
                grad_rho_up[x].fft_transform(1);
                grad_rho_dn[x].fft_transform(1);
            }

            for (int irloc = 0; irloc < ctx_.spfft<double>().local_slice_size(); irloc++) {
                for (int mu = 0; mu < 3; mu++) {
                    for (int nu = 0; nu < 3; nu++) {
                        t(mu, nu) += grad_rho_up[mu].value(irloc) * grad_rho_up[nu].value(irloc) * 2 *
                                             potential_.vsigma(0).value(irloc) +
                                     (grad_rho_up[mu].value(irloc) * grad_rho_dn[nu].value(irloc) +
                                      grad_rho_dn[mu].value(irloc) * grad_rho_up[nu].value(irloc)) *
                                             potential_.vsigma(1).value(irloc) +
                                     grad_rho_dn[mu].value(irloc) * grad_rho_dn[nu].value(irloc) * 2 *
                                             potential_.vsigma(2).value(irloc);
                    }
                }
            }
        }
        mpi::Communicator(ctx_.spfft<double>().communicator()).allreduce(&t(0, 0), 9);
        t *= (-1.0 / ctx_.fft_grid().num_points());
        stress_xc_ += t;
    }

    // compute the contributions of the stress tensor originating from non-local corrections. Only valid when pseudo-potential are used
    potential_.xc_vdw_stress<true>(density_);

    // compute the contribution of the stress originating from VDW (it contains all terms)
    stress_vdw_total_ =
            potential_.vdw_stress_kernel() + potential_.vdw_stress_potential() + potential_.vdw_stress_gradient();

    /*
     * purely non local contribution See Eq.4 Sabatini {\it et al}, Journal of
     * Physics: Condensed Matter, {\bf 24}, 424209 (2012)
     * (10.1088/0953-8984/24/42/424209)
     */

    stress_vdw_kernel_ = potential_.vdw_stress_kernel();

    // the last two terms are already included in the xc contribution. We only
    // compute them to print their value

    // GGA type contribution coming from the gradient.
    stress_vdw_gradient_ = potential_.vdw_stress_gradient();
    // common to all functionals
    stress_vdw_potential_ = potential_.vdw_stress_potential();

    // Only add the kernel contribution, as the potential and gradient parts are
    // already calculated. Sign convention difference between QE and SIRIUS.

    stress_xc_ += (-1.0) * potential_.vdw_stress_kernel();

    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_xc_);
    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_vdw_total_);
    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_vdw_potential_);
    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_vdw_kernel_);
    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_vdw_gradient_);
    return stress_xc_;
}

r3::matrix<double>
Stress::calc_stress_us()
{
    PROFILE("sirius::Stress|us");

    stress_us_.zero();

    /* check if we have beta projectors. Only for pseudo potentials */
    if (ctx_.unit_cell().max_mt_basis_size() == 0) {
        return stress_us_;
    }

    if (!potential_.pw_only()) {
        potential_.fft_transform(-1);
    }
    if (ctx_.cb().external_xc_) {
        potential_.xc_potential().rg().fft_transform(-1);
    }

    la::lib_t la{la::lib_t::none};
    memory_t qmem{memory_t::none};

    memory_pool* mp{nullptr};
    switch (ctx_.processing_unit()) {
        case device_t::CPU: {
            mp   = &get_memory_pool(memory_t::host);
            la   = la::lib_t::blas;
            qmem = memory_t::host;
            break;
        }
        case device_t::GPU: {
            mp   = &get_memory_pool(memory_t::host_pinned);
            la   = la::lib_t::spla;
            qmem = memory_t::host;
            break;
        }
    }

    for (int iat = 0; iat < ctx_.unit_cell().num_atom_types(); iat++) {
        auto& atom_type = ctx_.unit_cell().atom_type(iat);
        if (!atom_type.augment() || atom_type.num_atoms() == 0) {
            continue;
        }

        if (ctx_.processing_unit() == device_t::CPU) {
            auto dm = density_.density_matrix_aux(atom_type);
            int na  = atom_type.num_atoms();
            int nv  = ctx_.num_mag_dims() + 1;
            /* contributions of all G-vectors; kept for each thread and added in a fixed order */
            std::vector<r3::matrix<double>> st(omp_get_max_threads());
            ctx_.augmentation_op(iat).sum().sum_projectors_deriv(
                    *ctx_.ri().aug_djl_, dm, [&](int n, int const* igloc, std::complex<double> const* s) {
                        std::vector<double> phase(2 * n);
                        std::vector<double> x(3 * n, 0);
                        double* re = phase.data();
                        double* im = phase.data() + n;
                        for (int i = 0; i < na; i++) {
                            ctx_.gvec_phase_factors(atom_type.atom_id(i), n, igloc, re, im);
                            for (int j = 0; j < n; j++) {
                                for (int iv = 0; iv < nv; iv++) {
                                    auto v = potential_.component(iv).rg().f_pw_local(igloc[j]);
                                    if (ctx_.cb().external_xc_) {
                                        v -= iv == 0 ? potential_.xc_potential().rg().f_pw_local(igloc[j])
                                                     : potential_.effective_magnetic_field(iv - 1).rg().f_pw_local(
                                                               igloc[j]);
                                    }
                                    auto z = std::complex<double>(re[j], im[j]) * v;
                                    for (int nu : {0, 1, 2}) {
                                        x[3 * j + nu] += std::real(std::conj(s[i + na * (iv + nv * (nu + 3 * j))]) * z);
                                    }
                                }
                            }
                        }
                        auto& sth = st[omp_get_thread_num()];
                        for (int j = 0; j < n; j++) {
                            if (ctx_.gvec().offset() + igloc[j] == 0) {
                                continue;
                            }
                            auto gvc = ctx_.gvec().gvec_cart(gvec_index_t::local(igloc[j]));
                            double g = gvc.length();
                            for (int nu : {0, 1, 2}) {
                                for (int mu : {0, 1, 2}) {
                                    sth(mu, nu) -= x[3 * j + nu] * gvc[mu] / g;
                                }
                            }
                        }
                    });
            for (auto& e : st) {
                stress_us_ += e;
            }
            continue;
        }

        Augmentation_operator q_deriv(ctx_.unit_cell().atom_type(iat), ctx_.gvec(), *ctx_.ri().aug_,
                                      *ctx_.ri().aug_djl_);

        auto nbf = atom_type.mt_basis_size();

        /* get auxiliary density matrix */
        auto dm = density_.density_matrix_aux(atom_type);

        mdarray<std::complex<double>, 2> phase_factors({atom_type.num_atoms(), ctx_.gvec().count()},
                                                       get_memory_pool(memory_t::host));

        PROFILE_START("sirius::Stress|us|phase_fac");
        #pragma omp parallel for
        for (int igloc = 0; igloc < ctx_.gvec().count(); igloc++) {
            int ig = ctx_.gvec().offset() + igloc;
            for (int i = 0; i < atom_type.num_atoms(); i++) {
                phase_factors(i, igloc) = ctx_.gvec_phase_factor(ig, atom_type.atom_id(i));
            }
        }
        PROFILE_STOP("sirius::Stress|us|phase_fac");

        mdarray<double, 2> v_tmp({atom_type.num_atoms(), ctx_.gvec().count() * 2}, *mp);
        mdarray<double, 2> tmp({nbf * (nbf + 1) / 2, atom_type.num_atoms()}, *mp);
        /* over spin components, can be from 1 to 4 */
        for (int nu = 0; nu < 3; nu++) {
            /* generate dQ(G)/dG */
            q_deriv.generate_pw_coeffs_gvec_deriv(nu);
            for (int ispin = 0; ispin < ctx_.num_mag_dims() + 1; ispin++) {
                for (int mu = 0; mu < 3; mu++) {
                    PROFILE_START("sirius::Stress|us|prepare");
                    int igloc0{0};
                    if (ctx_.comm().rank() == 0) {
                        for (int ia = 0; ia < atom_type.num_atoms(); ia++) {
                            v_tmp(ia, 0) = v_tmp(ia, 1) = 0;
                        }
                        igloc0 = 1;
                    }
                    #pragma omp parallel for
                    for (int igloc = igloc0; igloc < ctx_.gvec().count(); igloc++) {
                        auto gvc = ctx_.gvec().gvec_cart(gvec_index_t::local(igloc));
                        double g = gvc.length();

                        for (int ia = 0; ia < atom_type.num_atoms(); ia++) {
                            auto v = potential_.component(ispin).rg().f_pw_local(igloc);
                            if (ctx_.cb().external_xc_) {
                                v -= ispin == 0 ? potential_.xc_potential().rg().f_pw_local(igloc)
                                                : potential_.effective_magnetic_field(ispin - 1).rg().f_pw_local(igloc);
                            }
                            auto z                   = phase_factors(ia, igloc) * v * (-gvc[mu] / g);
                            v_tmp(ia, 2 * igloc)     = z.real();
                            v_tmp(ia, 2 * igloc + 1) = z.imag();
                        }
                    }
                    PROFILE_STOP("sirius::Stress|us|prepare");

                    PROFILE_START("sirius::Stress|us|gemm");
                    la::wrap(la).gemm('N', 'T', nbf * (nbf + 1) / 2, atom_type.num_atoms(), 2 * ctx_.gvec().count(),
                                      &la::constant<double>::one(), q_deriv.q_pw().at(qmem), q_deriv.q_pw().ld(),
                                      v_tmp.at(memory_t::host), v_tmp.ld(), &la::constant<double>::zero(),
                                      tmp.at(memory_t::host), tmp.ld());
                    PROFILE_STOP("sirius::Stress|us|gemm");

                    for (int ia = 0; ia < atom_type.num_atoms(); ia++) {
                        for (int i = 0; i < nbf * (nbf + 1) / 2; i++) {
                            stress_us_(mu, nu) += tmp(i, ia) * dm(i, ia, ispin) * q_deriv.sym_weight(i);
                        }
                    }
                }
            }
        }
    }

    ctx_.comm().allreduce(&stress_us_(0, 0), 9);
    if (ctx_.gvec().reduced()) {
        stress_us_ *= 2;
    }

    stress_us_ *= (1.0 / ctx_.unit_cell().omega());

    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_us_);

    return stress_us_;
}

r3::matrix<double>
Stress::calc_stress_ewald()
{
    PROFILE("sirius::Stress|ewald");

    stress_ewald_.zero();

    double lambda = ctx_.ewald_lambda();

    auto& uc = ctx_.unit_cell();

    int ig0 = ctx_.gvec().skip_g0();
    /* sums of blocks of G-vectors are added in their order: the result does not depend on the number of threads */
    int const block_size{1024};
    int const num_blocks = (ctx_.gvec().count() + block_size - 1) / block_size;
    std::vector<r3::matrix<double>> sum(num_blocks);
    #pragma omp parallel for schedule(static)
    for (int ib = 0; ib < num_blocks; ib++) {
        auto& s = sum[ib];
        for (int igloc = std::max(ig0, ib * block_size); igloc < std::min(ctx_.gvec().count(), (ib + 1) * block_size);
             igloc++) {
            int ig = ctx_.gvec().offset() + igloc;

            auto G          = ctx_.gvec().gvec_cart(gvec_index_t::local(igloc));
            double g2       = std::pow(G.length(), 2);
            double g2lambda = g2 / 4.0 / lambda;

            std::complex<double> rho(0, 0);

            for (int ia = 0; ia < uc.num_atoms(); ia++) {
                rho += ctx_.gvec_phase_factor(ig, ia) * static_cast<double>(uc.atom(ia).zn());
            }

            double a1 = twopi * std::pow(std::abs(rho) / uc.omega(), 2) * std::exp(-g2lambda) / g2;

            for (int mu : {0, 1, 2}) {
                for (int nu : {0, 1, 2}) {
                    s(mu, nu) += a1 * G[mu] * G[nu] * 2 * (g2lambda + 1) / g2;
                }
            }

            for (int mu : {0, 1, 2}) {
                s(mu, mu) -= a1;
            }
        }
    }
    for (auto const& s : sum) {
        stress_ewald_ += s;
    }

    if (ctx_.gvec().reduced()) {
        stress_ewald_ *= 2;
    }

    ctx_.comm().allreduce(&stress_ewald_(0, 0), 9);

    for (int mu : {0, 1, 2}) {
        stress_ewald_(mu, mu) += twopi * std::pow(uc.num_electrons() / uc.omega(), 2) / 4 / lambda;
    }

    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        for (int i = 1; i < uc.num_nearest_neighbours(ia); i++) {
            auto ja = uc.nearest_neighbour(i, ia).atom_id;
            auto d  = uc.nearest_neighbour(i, ia).distance;
            auto rc = uc.nearest_neighbour(i, ia).rc;

            double a1 = (0.5 * uc.atom(ia).zn() * uc.atom(ja).zn() / uc.omega() / std::pow(d, 3)) *
                        (-2 * std::exp(-lambda * std::pow(d, 2)) * std::sqrt(lambda / pi) * d -
                         std::erfc(std::sqrt(lambda) * d));

            for (int mu : {0, 1, 2}) {
                for (int nu : {0, 1, 2}) {
                    stress_ewald_(mu, nu) += a1 * rc[mu] * rc[nu];
                }
            }
        }
    }

    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_ewald_);

    return stress_ewald_;
}

void
Stress::print_info(std::ostream& out__, int verbosity__) const
{
    auto print_stress = [&](std::string label__, r3::matrix<double> const& s) {
        out__ << "=== " << label__ << " ===" << std::endl;
        for (int mu : {0, 1, 2}) {
            out__ << ffmt(12, 6) << s(mu, 0) << ffmt(12, 6) << s(mu, 1) << ffmt(12, 6) << s(mu, 2) << std::endl;
        }
    };

    const double au2kbar = 2.94210119E5;
    if (verbosity__ == 1) {
        print_stress("stress_total [kbar]", stress_total_ * au2kbar);
        return;
    }

    auto stress_kin           = stress_kin_ * au2kbar;
    auto stress_har           = stress_har_ * au2kbar;
    auto stress_ewald         = stress_ewald_ * au2kbar;
    auto stress_vloc          = stress_vloc_ * au2kbar;
    auto stress_xc            = stress_xc_ * au2kbar;
    auto stress_nonloc        = stress_nonloc_ * au2kbar;
    auto stress_us            = stress_us_ * au2kbar;
    auto stress_hubbard       = stress_hubbard_ * au2kbar;
    auto stress_core          = stress_core_ * au2kbar;
    auto stress_vdw_total     = stress_vdw_total_ * au2kbar;
    auto stress_vdw_kernel    = stress_vdw_kernel_ * au2kbar;
    auto stress_vdw_gradient  = stress_vdw_gradient_ * au2kbar;
    auto stress_vdw_potential = stress_vdw_potential_ * au2kbar;

    out__ << "=== stress tensor components [kbar] ===" << std::endl;

    print_stress("stress_kin", stress_kin);

    print_stress("stress_har", stress_har);

    print_stress("stress_ewald", stress_ewald);

    print_stress("stress_vloc", stress_vloc);

    print_stress("stress_xc", stress_xc);

    print_stress("stress_core", stress_core);

    print_stress("stress_nonloc", stress_nonloc);

    print_stress("stress_us", stress_us);

    stress_us = stress_us + stress_nonloc;
    print_stress("stress_us_nl", stress_us);

    if (ctx_.hubbard_correction()) {
        print_stress("stress_hubbard", stress_hubbard);
    }

    if (ctx_.cfg().parameters().dftd3_correction()) {
        print_stress("stress_dftd3", stress_dftd3_);
    }

    if (ctx_.cfg().parameters().dftd4_correction()) {
        print_stress("stress_dftd4", stress_dftd4_);
    }

    print_stress("stress_vdw_total", stress_vdw_total);
    print_stress("stress_vdw_kernel", stress_vdw_kernel);
    print_stress("stress_vdw_gradient", stress_vdw_gradient);
    print_stress("stress_vdw_potential", stress_vdw_potential);

    auto stress_total = stress_total_ * au2kbar;
    print_stress("stress_total", stress_total);
}

r3::matrix<double>
Stress::calc_stress_har()
{
    PROFILE("sirius::Stress|har");

    stress_har_.zero();

    int ig0 = ctx_.gvec().skip_g0();
    for (int igloc = ig0; igloc < ctx_.gvec().count(); igloc++) {
        auto G    = ctx_.gvec().gvec_cart(gvec_index_t::local(igloc));
        double g2 = std::pow(G.length(), 2);
        auto z    = density_.rho().rg().f_pw_local(igloc);
        double d  = twopi * (std::pow(z.real(), 2) + std::pow(z.imag(), 2)) / g2;

        for (int mu : {0, 1, 2}) {
            for (int nu : {0, 1, 2}) {
                stress_har_(mu, nu) += d * 2 * G[mu] * G[nu] / g2;
            }
        }
        for (int mu : {0, 1, 2}) {
            stress_har_(mu, mu) -= d;
        }
    }

    if (ctx_.gvec().reduced()) {
        stress_har_ *= 2;
    }

    ctx_.comm().allreduce(&stress_har_(0, 0), 9);

    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_har_);

    return stress_har_;
}

template <typename T>
void
Stress::calc_stress_kin_aux()
{
    stress_kin_.zero();

    for (auto it : kset_.spl_num_kpoints()) {
        auto kp = kset_.get<T>(it.i);

        double fact = kp->gkvec().reduced() ? 2.0 : 1.0;
        fact *= kp->weight();

        #pragma omp parallel
        {
            r3::matrix<double> tmp;
            for (int ispin = 0; ispin < ctx_.num_spins(); ispin++) {
                #pragma omp for
                for (int i = 0; i < kp->num_occupied_bands(ispin); i++) {
                    for (int igloc = 0; igloc < kp->num_gkvec_loc(); igloc++) {
                        auto Gk = kp->gkvec().gkvec_cart(gvec_index_t::local(igloc));

                        double f = kp->band_occupancy(i, ispin);
                        auto z = kp->spinor_wave_functions().pw_coeffs(igloc, wf::spin_index(ispin), wf::band_index(i));
                        double d = fact * f * (std::pow(z.real(), 2) + std::pow(z.imag(), 2));
                        for (int mu : {0, 1, 2}) {
                            for (int nu : {0, 1, 2}) {
                                tmp(mu, nu) += Gk[mu] * Gk[nu] * d;
                            }
                        }
                    }
                }
            }
            #pragma omp critical
            stress_kin_ += tmp;
        }
    } // ikloc

    ctx_.comm().allreduce(&stress_kin_(0, 0), 9);

    stress_kin_ *= (-1.0 / ctx_.unit_cell().omega());

    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_kin_);
}

r3::matrix<double>
Stress::calc_stress_kin()
{
    PROFILE("sirius::Stress|kin");
    if (ctx_.cfg().parameters().precision_wf() == "fp32") {
#if defined(SIRIUS_USE_FP32)
        this->calc_stress_kin_aux<float>();
#endif
    } else {
        this->calc_stress_kin_aux<double>();
    }
    return stress_kin_;
}

r3::matrix<double>
Stress::calc_stress_vloc()
{
    PROFILE("sirius::Stress|vloc");

    stress_vloc_.zero();

    auto q                = ctx_.gvec().shells_len();
    auto const ri_vloc    = ctx_.ri().vloc_->values(q, ctx_.comm());
    auto const ri_vloc_dg = ctx_.ri().vloc_djl_->values(q, ctx_.comm());

    auto v  = make_periodic_function<true>(ctx_.unit_cell(), ctx_.gvec(), ctx_.phase_factors_t(), ri_vloc);
    auto dv = make_periodic_function<true>(ctx_.unit_cell(), ctx_.gvec(), ctx_.phase_factors_t(), ri_vloc_dg);

    double sdiag{0};

    int ig0 = ctx_.gvec().skip_g0();
    for (int igloc = ig0; igloc < ctx_.gvec().count(); igloc++) {

        auto G = ctx_.gvec().gvec_cart(gvec_index_t::local(igloc));

        for (int mu : {0, 1, 2}) {
            for (int nu : {0, 1, 2}) {
                stress_vloc_(mu, nu) +=
                        std::real(std::conj(density_.rho().rg().f_pw_local(igloc)) * dv[igloc]) * G[mu] * G[nu];
            }
        }

        sdiag += std::real(std::conj(density_.rho().rg().f_pw_local(igloc)) * v[igloc]);
    }

    if (ctx_.gvec().reduced()) {
        stress_vloc_ *= 2;
        sdiag *= 2;
    }
    if (ctx_.comm().rank() == 0) {
        auto rho = density_.rho().rg().f_pw_local(0);
        if (ctx_.cb().external_xc_) {
            rho -= ctx_.cfg().parameters().extra_charge() / ctx_.unit_cell().omega();
        }
        sdiag += std::real(std::conj(rho) * v[0]);
    }

    for (int mu : {0, 1, 2}) {
        stress_vloc_(mu, mu) -= sdiag;
    }

    ctx_.comm().allreduce(&stress_vloc_(0, 0), 9);

    symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_vloc_);

    return stress_vloc_;
}

r3::matrix<double>
Stress::calc_stress_nonloc()
{
    if (nonlocal_sum_.size()) {
        stress_nonloc_.zero();
        for (int ia = 0; ia < ctx_.unit_cell().num_atoms(); ia++) {
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    stress_nonloc_(i, j) -= nonlocal_sum_(j * 3 + i, ia) / ctx_.unit_cell().omega();
                }
            }
        }
        nonlocal_sum_ = mdarray<double, 2>();
        symmetrize_stress_tensor(ctx_.unit_cell().symmetry(), stress_nonloc_);
        return stress_nonloc_;
    }
    if (ctx_.cfg().parameters().precision_wf() == "fp32") {
#if defined(SIRIUS_USE_FP32)
        if (ctx_.gamma_point()) {
            calc_stress_nonloc_aux<float, float>();
        } else {
            calc_stress_nonloc_aux<float, std::complex<float>>();
        }
#else
        RTE_THROW("Not compiled with FP32 support");
#endif
    } else {
        if (ctx_.gamma_point()) {
            calc_stress_nonloc_aux<double, double>();
        } else {
            calc_stress_nonloc_aux<double, std::complex<double>>();
        }
    }

    return stress_nonloc_;
}

} // namespace sirius
