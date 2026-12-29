/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file potential.cpp
 *
 *  \brief Generate effective potential.
 */

#include "potential.hpp"
#include "xc_functional.hpp"
#include "lapw/generate_gvec_ylm.hpp"
#include "lapw/generate_sbessel_mt.hpp"
#include "lapw/lapw_radial_basis.hpp"
#include "symmetry/symmetrize_field4d.hpp"
#include "dft/energy.hpp"
#include "core/power.hpp"

namespace sirius {

Potential::Potential(Simulation_context& ctx__)
    : Field4D(ctx__, lmax_t(ctx__.lmax_pot()),
              {ctx__.periodic_function_ptr("veff"), ctx__.periodic_function_ptr("bz"),
               ctx__.periodic_function_ptr("bx"), ctx__.periodic_function_ptr("by")})
    , unit_cell_(ctx__.unit_cell())
    , comm_(ctx__.comm())
    , hubbard_potential_(ctx__)
{
    PROFILE("sirius::Potential");

    if (!ctx_.initialized()) {
        RTE_THROW("Simulation_context is not initialized");
    }

    int lmax{-1};

    if (ctx_.full_potential()) {
        lmax = std::max(ctx_.lmax_rho(), ctx_.lmax_pot());
    } else {
        lmax = 2 * ctx_.unit_cell().lmax();
    }
    lmax = std::max(lmax, ctx_.cfg().settings().sht_lmax());

    if (lmax >= 0) {
        sht_ = std::make_unique<SHT>(ctx_.processing_unit(), lmax, ctx_.cfg().settings().sht_coverage());
        if (ctx_.cfg().control().verification() >= 1) {
            sht_->check();
        }
        l_by_lm_ = sf::l_by_lm(lmax);

        /* precompute i^l */
        zil_.resize(lmax + 1);
        for (int l = 0; l <= lmax; l++) {
            zil_[l] = std::pow(std::complex<double>(0, 1), l);
        }

        zilm_.resize(sf::lmmax(lmax));
        for (int l = 0, lm = 0; l <= lmax; l++) {
            for (int m = -l; m <= l; m++, lm++) {
                zilm_[lm] = zil_[l];
            }
        }
    }

    /* create list of XC functionals */
    std::vector<double> weight(ctx_.xc_functionals().size(), 1.0);

    /* Check if the weights are given and if the number of elements match the number of functionals.
     * If empty, then default to 1.0 */
    if (!ctx_.xc_functionals_weight().empty() &&
        (ctx_.xc_functionals_weight().size() != ctx_.xc_functionals().size())) {
        RTE_THROW("The table containing the weight of each functional should have the same number of elements "
                  "than the xc_functionals parameter\n");
    }

    if (ctx_.xc_functionals_weight().size() == ctx_.xc_functionals().size()) {
        weight = ctx_.xc_functionals_weight();
    }

    int i{0};
    for (auto& xc_label : ctx_.xc_functionals()) {
        xc_func_.emplace_back(XC_functional(ctx_.spfft<double>(), ctx_.unit_cell().lattice_vectors(), xc_label,
                                            weight[i], ctx_.num_spins()));
        if (ctx_.cfg().parameters().xc_dens_tre() > 0) {
            xc_func_.back().set_dens_threshold(ctx_.cfg().parameters().xc_dens_tre());
        }
        i++;
    }

    using pf  = Periodic_function<double>;
    using spf = Smooth_periodic_function<double>;

    if (ctx_.meta_gga()) {
        int invalid{0};
        std::string error;
        try {
            if (ctx_.processing_unit() != device_t::CPU || ctx_.spfft<double>().processing_unit() != SPFFT_PU_HOST ||
                ctx_.spfft_coarse<double>().processing_unit() != SPFFT_PU_HOST || ctx_.num_mag_dims() == 3 ||
                ctx_.so_correction() || ctx_.cfg().parameters().precision_wf() != "fp64" || ctx_.veff_callback() ||
                ctx_.cfg().parameters().veff_pw_cutoff() > 0) {
                RTE_THROW("Libxc meta-GGA SCF currently requires CPU scalar/collinear fp64 orbitals");
            }
            if ((ctx_.full_potential() || unit_cell_.num_paw_atoms()) &&
                (ctx_.use_symmetry() || ctx_.cfg().settings().sht_coverage() != 0 ||
                 ctx_.cfg().parameters().extra_charge() != 0)) {
                RTE_THROW("PAW/LAPW meta-GGA requires a neutral cell, Lebedev quadrature and disabled symmetry");
            }
            if (ctx_.full_potential() &&
                (ctx_.cfg().control().use_second_variation() || ctx_.cfg().iterative_solver().type() != "exact" ||
                 ctx_.valence_relativity() != relativity_t::none ||
                 (unit_cell_.num_core_electrons() && ctx_.core_relativity() != relativity_t::none))) {
                RTE_THROW("LAPW meta-GGA requires nonrelativistic states and an exact single-variation solve");
            }
            if (unit_cell_.num_paw_atoms()) {
                paw_meta_fields_.resize(unit_cell_.num_atom_types());
            }
            for (int iat = 0; iat < unit_cell_.num_atom_types(); iat++) {
                auto const& type = unit_cell_.atom_type(iat);
                if (ctx_.full_potential()) {
                    continue;
                }
                if (type.spin_orbit_coupling() || type.augment() != type.is_paw()) {
                    RTE_THROW("Libxc meta-GGA requires scalar norm-conserving or charge-augmented PAW setups");
                }
                if (type.is_paw()) {
                    type.check_ps_core_kinetic_density();
                    type.paw_ae_core_kinetic_density();
                    auto const& rho = type.paw_ae_core_charge_density();
                    if (rho.size() != static_cast<size_t>(type.num_mt_points()) || type.radial_grid().first() <= 0 ||
                        std::any_of(rho.begin(), rho.end(), [](double v) { return !std::isfinite(v) || v < 0; })) {
                        RTE_THROW("PAW meta-GGA requires a finite AE core density on a positive radial grid");
                    }
                    // The Bloechl PAW energy excludes the compensation charge from both XC representations.
                    paw_meta_fields_[iat][0] = std::make_unique<PAW_local_fields>(type, true, false);
                    paw_meta_fields_[iat][1] = std::make_unique<PAW_local_fields>(type, false, false);
                    continue;
                }
                auto const& core = type.ps_core_charge_density();
                if (std::any_of(core.begin(), core.end(), [](double v) { return v != 0; })) {
                    RTE_THROW("meta-GGA nonlinear core correction requires matching core kinetic-density data");
                }
            }
            for (auto& functional : xc_func_) {
                auto flags = functional.handler()->info->flags;
                if (!(flags & XC_FLAGS_HAVE_EXC) || !(flags & XC_FLAGS_HAVE_VXC) || !(flags & XC_FLAGS_3D) ||
                    (flags & XC_FLAGS_VV10)) {
                    RTE_THROW("Libxc meta-GGA requires semilocal 3D terms with both energy and potential");
                }
                if (functional.is_meta_gga()) {
                    // Validate capabilities without evaluating any grid points.
                    functional.get_meta(0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
                } else if (!functional.is_lda() && !functional.is_gga()) {
                    RTE_THROW(
                            "Libxc meta-GGA combinations currently support LDA, GGA and tau-dependent meta-GGA terms");
                }
            }
        } catch (std::exception const& e) {
            invalid = 1;
            error   = e.what();
        }
        comm_.allreduce<int, mpi::op_t::max>(&invalid, 1);
        if (invalid) {
            RTE_THROW("invalid Libxc meta-GGA configuration on a context rank: " + error);
        }
    }
    external_xc_registered_ = bool(ctx_.cb().external_xc_);
    if (external_xc_registered_) {
        validate_external_xc_context(ctx_);
    }
    if (ctx_.meta_gga() || external_xc_registered_) {
        kinetic_potential_ = std::make_unique<Field4D>(ctx_, lmax_t(ctx_.lmax_pot()));
        kinetic_potential_->zero();
    }

    if (ctx_.full_potential()) {
        hartree_potential_ = std::make_unique<pf>(
                ctx_, [&](int ia) { return lmax_t(ctx_.lmax_pot()); }, &ctx_.unit_cell().spl_num_atoms());
        xc_potential_ = std::make_unique<pf>(
                ctx_, [&](int ia) { return lmax_t(ctx_.lmax_pot()); }, &ctx_.unit_cell().spl_num_atoms());
        xc_energy_density_ = std::make_unique<pf>(
                ctx_, [&](int ia) { return lmax_t(ctx_.lmax_pot()); }, &ctx_.unit_cell().spl_num_atoms());
    } else {
        hartree_potential_ = std::make_unique<pf>(ctx_);
        xc_potential_      = std::make_unique<pf>(ctx_);
        xc_energy_density_ = std::make_unique<pf>(ctx_);
    }

    if (this->is_gradient_correction()) {
        int nsigma = (ctx_.num_spins() == 1) ? 1 : 3;
        for (int i = 0; i < nsigma; i++) {
            vsigma_[i] = std::make_unique<spf>(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
        }
    }

    if (!ctx_.full_potential()) {
        local_potential_ = std::make_unique<spf>(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
        dveff_           = std::make_unique<spf>(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
        dveff_->zero();
    }

    vh_el_ = mdarray<double, 1>({unit_cell_.num_atoms()});

    aux_bf_ = mdarray<double, 2>({3, ctx_.unit_cell().num_atoms()});
    aux_bf_.zero();

    if (ctx_.cfg().parameters().reduce_aux_bf() > 0 && ctx_.cfg().parameters().reduce_aux_bf() < 1) {
        for (int ia = 0; ia < ctx_.unit_cell().num_atoms(); ia++) {
            for (int x : {0, 1, 2}) {
                aux_bf_(x, ia) = 1;
            }
        }
    }

    if (!ctx_.full_potential()) {
        d_mtrx_.resize(unit_cell_.num_atoms());
        for (int ia = 0; ia < unit_cell_.num_atoms(); ia++) {
            int nbf     = unit_cell_.atom(ia).mt_basis_size();
            d_mtrx_[ia] = mdarray<double, 3>({nbf, nbf, ctx_.num_mag_dims() + 1}, mdarray_label("d_mtrx_"));
            d_mtrx_[ia].zero();
        }
    }

    /* in case of PAW */
    init_PAW();

    if (ctx_.hubbard_correction()) {
        U_ = std::make_unique<Hubbard>(ctx_);
    }

    if (ctx_.cfg().parameters().dftd3_correction()) {
        dftd3_ = std::make_unique<dftd3>(ctx_, unit_cell_);
    }

    if (ctx_.cfg().parameters().dftd4_correction()) {
        dftd4_ = std::make_unique<dftd4>(ctx_, unit_cell_);
    }

    update();
}

void
Potential::update()
{
    PROFILE("sirius::Potential::update");

    if (!ctx_.full_potential()) {
        local_potential_->zero();
        generate_local_potential();
        ewald_energy_ = sirius::ewald_energy(ctx_, ctx_.gvec(), ctx_.unit_cell());
    } else {
        auto lmax   = std::max(ctx_.lmax_rho(), ctx_.lmax_pot());
        gvec_ylm_   = generate_gvec_ylm(ctx_, lmax);
        sbessel_mt_ = generate_sbessel_mt(ctx_, lmax + pseudo_density_order_ + 1);

        /* compute moments of spherical Bessel functions
         *
         * In[]:= Integrate[SphericalBesselJ[l,G*x]*x^(2+l),{x,0,R},Assumptions->{R>0,G>0,l>=0}]
         * Out[]= (Sqrt[\[Pi]/2] R^(3/2+l) BesselJ[3/2+l,G R])/G^(3/2)
         *
         * and use relation between Bessel and spherical Bessel functions:
         * Subscript[j, n](z)=Sqrt[\[Pi]/2]/Sqrt[z]Subscript[J, n+1/2](z) */
        sbessel_mom_ = mdarray<double, 3>({ctx_.lmax_rho() + 1, ctx_.gvec().count(), unit_cell_.num_atom_types()},
                                          mdarray_label("sbessel_mom_"));
        sbessel_mom_.zero();
        int ig0{0};
        if (ctx_.comm().rank() == 0) {
            /* for |G| = 0 */
            for (int iat = 0; iat < unit_cell_.num_atom_types(); iat++) {
                sbessel_mom_(0, 0, iat) = std::pow(unit_cell_.atom_type(iat).mt_radius(), 3) / 3.0;
            }
            ig0 = 1;
        }
        for (int iat = 0; iat < unit_cell_.num_atom_types(); iat++) {
            #pragma omp parallel for schedule(static)
            for (int igloc = ig0; igloc < ctx_.gvec().count(); igloc++) {
                auto len = ctx_.gvec().gvec_cart(gvec_index_t::local(igloc)).length();
                for (int l = 0; l <= ctx_.lmax_rho(); l++) {
                    sbessel_mom_(l, igloc, iat) = std::pow(unit_cell_.atom_type(iat).mt_radius(), l + 2) *
                                                  sbessel_mt_(l + 1, igloc, iat) / len;
                }
            }
        }

        /* compute Gamma[5/2 + n + l] / Gamma[3/2 + l] / R^l
         *
         * use Gamma[1/2 + p] = (2p - 1)!!/2^p Sqrt[Pi] */
        gamma_factors_R_ = mdarray<double, 2>({ctx_.lmax_rho() + 1, unit_cell_.num_atom_types()},
                                              mdarray_label("gamma_factors_R_"));
        for (int iat = 0; iat < unit_cell_.num_atom_types(); iat++) {
            for (int l = 0; l <= ctx_.lmax_rho(); l++) {
                long double Rl = std::pow(unit_cell_.atom_type(iat).mt_radius(), l);

                int n_min = (2 * l + 3);
                int n_max = (2 * l + 1) + (2 * pseudo_density_order_ + 2);
                /* split factorial product into two parts to avoid overflow */
                long double f1 = 1.0;
                long double f2 = 1.0;
                for (int n = n_min; n <= n_max; n += 2) {
                    if (f1 < Rl) {
                        f1 *= (n / 2.0);
                    } else {
                        f2 *= (n / 2.0);
                    }
                }
                gamma_factors_R_(l, iat) = static_cast<double>((f1 / Rl) * f2);
            }
        }
    }

    // VDWXC depends on unit cell, which might have changed.
    for (auto& xc : xc_func_) {
        if (xc.is_vdw()) {
            xc.vdw_update_unit_cell(ctx_.spfft<double>(), ctx_.unit_cell().lattice_vectors());
        }
    }

    // dftd3 depends on the unit cell
    if (ctx_.cfg().parameters().dftd3_correction()) {
        dftd3_ctx().update_dftd3_ctx();
    }

    // dftd3 depends on the unit cell
    if (ctx_.cfg().parameters().dftd4_correction()) {
        dftd4_ctx().update_dftd4_ctx();
    }
}

bool
Potential::is_gradient_correction() const
{
    bool is_gga{false};
    for (auto& ixc : xc_func_) {
        if (ixc.is_gga() || ixc.is_meta_gga() || ixc.is_vdw()) {
            is_gga = true;
        }
    }
    return is_gga;
}

void
Potential::generate(Density const& density__, bool use_symmetry__, bool transform_to_rg__)
{
    PROFILE("sirius::Potential::generate");
    power::Profile p1("generate_pot");

    if (use_symmetry__ && kinetic_potential_ && !external_xc_registered_ &&
        (ctx_.full_potential() || unit_cell_.num_paw_atoms())) {
        RTE_THROW("PAW/LAPW meta-GGA cannot symmetrize XC operators independently of their quadrature");
    }
    if (!ctx_.full_potential()) {
        /* save current effective potential */
        for (size_t ig = 0; ig < effective_potential().rg().f_pw_local().size(); ig++) {
            dveff_->f_pw_local(ig) = effective_potential().rg().f_pw_local(ig);
        }
    }

    /* zero effective potential and magnetic field */
    zero();

    auto veff_callback = ctx_.veff_callback();
    if (veff_callback) {
        veff_callback();
        // if (!ctx_.full_potential()) {
        //     /* add local ionic potential to the effective potential */
        //     effective_potential().add(local_potential());
        // }
        /* transform to real space */
        // fft_transform(1);
    } else {
        /* solve Poisson equation */
        poisson(density__.rho());

        /* add Hartree potential to the total potential */
        effective_potential() += hartree_potential();

        if (env::print_hash()) {
            auto h = effective_potential().rg().hash_f_rg();
            print_hash("Vha", h, ctx_.out());
        }

        if (ctx_.full_potential()) {
            xc(density__);
        } else {
            /* add local ionic potential to the effective potential */
            effective_potential().rg() += local_potential();
            /* construct XC potentials from rho + rho_core */
            xc<true>(density__);
        }
        /* add XC potential to the effective potential */
        effective_potential() += xc_potential();

        if (env::print_hash()) {
            auto h = effective_potential().rg().hash_f_rg();
            print_hash("Vha+Vxc", h, ctx_.out());
        }

        if (ctx_.full_potential()) {
            effective_potential().mt().sync(ctx_.unit_cell().spl_num_atoms());
            for (int j = 0; j < ctx_.num_mag_dims(); j++) {
                effective_magnetic_field(j).mt().sync(ctx_.unit_cell().spl_num_atoms());
            }
        }

        /* get plane-wave coefficients of effective potential;
         * they will be used in three places:
         *  1) compute D-matrix
         *  2) establish a mapping between fine and coarse FFT grid for the Hloc operator
         *  3) symmetrize effective potential */
        this->fft_transform(-1);
    }

    if (use_symmetry__) {
        /* symmetrize potential and effective magnetic field */
        symmetrize_field4d(*this);
        if (kinetic_potential_) {
            symmetrize_field4d(*kinetic_potential_);
            kinetic_potential_->fft_transform(1);
        }
        if (transform_to_rg__) {
            /* transform potential to real space after symmetrization */
            this->fft_transform(1);
        }
    }

    if (!ctx_.full_potential()) {
        /* this is needed later to compute scf correction to forces */
        for (size_t ig = 0; ig < effective_potential().rg().f_pw_local().size(); ig++) {
            dveff_->f_pw_local(ig) = effective_potential().rg().f_pw_local(ig) - dveff_->f_pw_local(ig);
        }
    }

    if (env::print_hash()) {
        auto h = effective_potential().rg().hash_f_pw();
        print_hash("V(G)", h, ctx_.out());
    }

    if (!ctx_.full_potential()) {
        generate_d_mtrx();
        generate_PAW_effective_potential(density__);
        if (ctx_.verbosity() >= 4) {
            rte::ostream out(ctx_.out(), "potential");
            out << "density matrix" << std::endl;
            for (int ia = 0; ia < ctx_.unit_cell().num_atoms(); ia++) {
                auto& atom = ctx_.unit_cell().atom(ia);
                out << "atom : " << ia << std::endl;
                for (int imagn = 0; imagn < ctx_.num_mag_comp(); imagn++) {
                    out << "  imagn : " << imagn << std::endl;
                    for (int ib2 = 0; ib2 < atom.mt_basis_size(); ib2++) {
                        out << "    ";
                        for (int ib1 = 0; ib1 < atom.mt_basis_size(); ib1++) {
                            out << ffmt(8, 3) << density__.density_matrix(ia)(ib1, ib2, imagn);
                        }
                        out << std::endl;
                    }
                }
            }

            out << "D operator matrix" << std::endl;
            for (int ia = 0; ia < ctx_.unit_cell().num_atoms(); ia++) {
                auto& atom = ctx_.unit_cell().atom(ia);
                out << "atom : " << ia << std::endl;
                for (int imagn = 0; imagn < ctx_.num_mag_dims() + 1; imagn++) {
                    out << "  imagn : " << imagn << std::endl;
                    for (int ib2 = 0; ib2 < atom.mt_basis_size(); ib2++) {
                        out << "    ";
                        for (int ib1 = 0; ib1 < atom.mt_basis_size(); ib1++) {
                            out << ffmt(8, 3) << d_mtrx_[ia](ib1, ib2, imagn);
                        }
                        out << std::endl;
                    }
                }
            }
        }
    }

    if (ctx_.full_potential()) {
        if (ctx_.verbosity() >= 4) {
            auto vs = this->get_spherical_potential();
            rte::ostream out(ctx_.out(), "potential");
            for (int ic = 0; ic < ctx_.unit_cell().num_atom_symmetry_classes(); ic++) {
                out << "ic : " << ic << ", v_spherical(Rmt) : " << vs[ic].back() << std::endl;
            }
        }
    }

    if (ctx_.hubbard_correction()) {
        ::sirius::generate_potential(density__.occupation_matrix(), this->hubbard_potential());
    }

    if (ctx_.cfg().parameters().reduce_aux_bf() > 0 && ctx_.cfg().parameters().reduce_aux_bf() < 1) {
        for (int ia = 0; ia < ctx_.unit_cell().num_atoms(); ia++) {
            for (int x : {0, 1, 2}) {
                aux_bf_(x, ia) *= ctx_.cfg().parameters().reduce_aux_bf();
            }
        }
    }
}

std::vector<std::vector<double>>
Potential::get_spherical_potential() const
{
    std::vector<std::vector<double>> vs(unit_cell_.num_atom_symmetry_classes());

    if (ctx_.full_potential()) {
        for (int ic = 0; ic < unit_cell_.num_atom_symmetry_classes(); ic++) {
            int ia   = unit_cell_.atom_symmetry_class(ic).atom_id(0);
            int nmtp = unit_cell_.atom(ia).num_mt_points();
            vs[ic]   = std::vector<double>(nmtp);

            for (int ir = 0; ir < nmtp; ir++) {
                vs[ic][ir] = y00 * effective_potential().mt()[ia](0, ir);
            }
        }
    }
    return vs;
}

mdarray<std::complex<double>, 2>
Potential::poisson_vmt(Spheric_function_set<double, atom_index_t> const& rhomt__) const
{
    PROFILE("sirius::Potential::poisson_vmt");

    mdarray<std::complex<double>, 2> qmt({ctx_.lmmax_rho(), unit_cell_.num_atoms()});
    qmt.zero();

    for (auto it : unit_cell_.spl_num_atoms()) {
        auto ia = it.i;

        auto qmt_re = poisson_vmt<false>(unit_cell_.atom(ia), rhomt__[ia], hartree_potential_->mt()[ia]);

        SHT::convert(ctx_.lmax_rho(), &qmt_re[0], &qmt(0, ia));
    }

    ctx_.comm().allreduce(&qmt(0, 0), (int)qmt.size());
    return qmt;
}

std::shared_ptr<LAPW_radial_basis>
Potential::create_lapw_basis() const
{
    if (!ctx_.full_potential()) {
        return nullptr;
    }

    if (lapw_xc_) {
        return std::make_shared<LAPW_radial_basis>(unit_cell_, ctx_.valence_relativity(), get_spherical_potential(),
                                                   lapw_xc_->core);
    }
    return std::make_shared<LAPW_radial_basis>(unit_cell_, ctx_.valence_relativity(), this->get_spherical_potential());
}

} // namespace sirius

namespace sirius {

void
Potential::generate_local_potential()
{
    PROFILE("sirius::Potential::generate_local_potential");

    /* get lenghts of all G shells */
    auto q = ctx_.gvec().shells_len();
    /* get form-factors for all G shells */
    auto const ff = ctx_.ri().vloc_->values(q, ctx_.comm());
    /* make Vloc(G) */
    auto v = make_periodic_function<true>(ctx_.unit_cell(), ctx_.gvec(), ctx_.phase_factors_t(), ff);

    std::copy(v.begin(), v.end(), &local_potential_->f_pw_local(0));

    local_potential_->fft_transform(1);

    if (env::print_checksum()) {
        auto cs  = local_potential_->checksum_pw();
        auto cs1 = local_potential_->checksum_rg();
        print_checksum("local_potential_pw", cs, ctx_.out());
        print_checksum("local_potential_rg", cs1, ctx_.out());
    }
}

} // namespace sirius
