/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file paw_potential.hpp
 *
 *  \brief Generate PAW potential.
 */

#include <exception>

#include "potential.hpp"
#include "symmetry/symmetrize_mt_function.hpp"

namespace sirius {

void
Potential::init_PAW()
{
    if (!unit_cell_.num_paw_atoms()) {
        return;
    }

    bool const is_global{true};
    paw_potential_ = std::make_unique<PAW_field4D<double>>("PAW potential", unit_cell_, is_global);

    paw_ae_exc_ = std::make_unique<Spheric_function_set<double, paw_atom_index_t>>(
            "paw_ae_exc_", unit_cell_, unit_cell_.paw_atoms(),
            [this](int ia) { return lmax_t(2 * this->unit_cell_.atom(ia).type().indexr().lmax()); });

    paw_ps_exc_ = std::make_unique<Spheric_function_set<double, paw_atom_index_t>>(
            "paw_ps_exc_", unit_cell_, unit_cell_.paw_atoms(),
            [this](int ia) { return lmax_t(2 * this->unit_cell_.atom(ia).type().indexr().lmax()); });

    /* initialize dij matrix */
    d_mtrx_paw_.resize(unit_cell_.num_paw_atoms());
    for (int i = 0; i < unit_cell_.num_paw_atoms(); i++) {
        int ia         = unit_cell_.paw_atom_index(paw_atom_index_t::global(i));
        int nbf        = unit_cell_.atom(ia).mt_basis_size();
        d_mtrx_paw_[i] = mdarray<double, 3>({nbf, nbf, ctx_.num_mag_dims() + 1});
        d_mtrx_paw_[i].zero();
    }
}

/// Function of an atom rotated by a symmetry operation (matrices of real spherical harmonics for each l), times s__.
static Flm
rotate(std::vector<mdarray<double, 2>> const& rotm__, double s__, Flm const& f__)
{
    int const nr = static_cast<int>(f__.size(1));
    Flm result(static_cast<int>(f__.size(0)), f__.radial_grid());
    result.zero();
    for (int l = 0; l * l < static_cast<int>(f__.size(0)); l++) {
        for (int m2 = 0; m2 < 2 * l + 1; m2++) {
            for (int m1 = 0; m1 < 2 * l + 1; m1++) {
                double const w = s__ * rotm__[l](m1, m2);
                /* most elements are zero for the operations which are used here */
                if (std::abs(w) < 1e-14) {
                    continue;
                }
                for (int ir = 0; ir < nr; ir++) {
                    result(l * l + m1, ir) += w * f__(l * l + m2, ir);
                }
            }
        }
    }
    return result;
}

/// True if the functions are equal at each radial point, apart from rounding errors.
static bool
is_equal(Flm const& a__, Flm const& b__)
{
    for (int ir = 0; ir < static_cast<int>(a__.size(1)); ir++) {
        double fmax{0};
        double diff{0};
        for (int lm = 0; lm < static_cast<int>(a__.size(0)); lm++) {
            fmax = std::max(fmax, std::abs(a__(lm, ir)));
            diff = std::max(diff, std::abs(a__(lm, ir) - b__(lm, ir)));
        }
        if (!(diff <= 1e-11 * fmax + 1e-14)) {
            return false;
        }
    }
    return true;
}

/// Find an operation that moves the atom ia__ to the atom ja__ and the points of the angular grid to each other.
/** Points of the Lebedev grids are only permuted if Cartesian axes are mapped to Cartesian axes. */
static int
find_operation(Crystal_symmetry const& sym__, int ia__, int ja__)
{
    for (int isym = 0; isym < sym__.size(); isym++) {
        auto const& op = sym__[isym].spg_op;
        if (op.sym_atom[ia__] != ja__) {
            continue;
        }
        bool ok{true};
        for (int i : {0, 1, 2}) {
            for (int j : {0, 1, 2}) {
                double const x = std::abs(op.Rc(i, j));
                ok             = ok && (x < 1e-12 || std::abs(x - 1) < 1e-12);
            }
        }
        if (ok) {
            return isym;
        }
    }
    return -1;
}

void
Potential::generate_PAW_effective_potential(Density const& density)
{
    PROFILE("sirius::Potential::generate_PAW_effective_potential");

    if (!unit_cell_.num_paw_atoms()) {
        return;
    }

    paw_potential_->zero();
    paw_ae_exc_->zero();
    paw_ps_exc_->zero();

    paw_hartree_total_energy_ = 0.0;

    /* calculate xc and hartree for atoms */
    bool const find_equivalent = use_equivalent_points_ && ctx_.use_symmetry() && comm_.size() == 1 &&
                                 ctx_.num_mag_dims() != 3 && ctx_.cfg().settings().sht_coverage() == 0 &&
                                 !ctx_.cb().external_xc_;
    /* for each atom: the atom from which the potential is taken and the operation, or the atom itself */
    std::vector<std::array<int, 3>> source;
    /* atoms for which the potential is computed, and Hartree energies of the all-electron and of the pseudo part */
    std::vector<int> todo;
    std::vector<std::array<double, 2>> energy;
    /* Take the potential from an equivalent atom: XC on the angular grid is the most expensive part. */
    auto find_source = [&](int ja, std::vector<Flm const*> const& ae, std::vector<Flm const*> const& ps) {
        auto const& sym = unit_cell_.symmetry();
        for (int i = 0; i < static_cast<int>(todo.size()); i++) {
            int const isym = find_operation(sym, todo[i], ja);
            if (isym < 0) {
                continue;
            }
            auto const& rotm = ctx_.rotm_rlm()[isym];
            auto rho_ae      = density.paw_ae_density(todo[i]);
            auto rho_ps      = density.paw_ps_density(todo[i]);
            bool equal{true};
            for (int j = 0; j < static_cast<int>(ae.size()) && equal; j++) {
                double const s = j ? sym[isym].spin_rotation(2, 2) : 1.0;
                equal = is_equal(*ae[j], rotate(rotm, s, *rho_ae[j])) && is_equal(*ps[j], rotate(rotm, s, *rho_ps[j]));
            }
            if (equal) {
                source.push_back({ja, i, isym});
                return true;
            }
        }
        return false;
    };
    for (auto it : unit_cell_.spl_num_paw_atoms()) {
        int ia = unit_cell_.paw_atom_index(it.i);
        if (find_equivalent && find_source(ia, density.paw_ae_density(ia), density.paw_ps_density(ia))) {
            continue;
        }
        source.push_back({ia, static_cast<int>(todo.size()), -1});
        todo.push_back(ia);
    }
    energy.resize(todo.size());
    std::exception_ptr error;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < 2 * static_cast<int>(todo.size()); i++) {
        int const ia = todo[i / 2];
        try {
            energy[i / 2][i % 2] = calc_PAW_local_potential(typename atom_index_t::global(ia), i % 2 == 0,
                                                            i % 2 ? density.paw_ps_density(ia)
                                                                  : density.paw_ae_density(ia));
        } catch (...) {
            #pragma omp critical(paw_potential_error)
            error = std::current_exception();
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(source.size()); i++) {
        auto [ja, is, isym] = source[i];
        if (isym < 0) {
            continue;
        }
        int const ia     = todo[is];
        auto const& rotm = ctx_.rotm_rlm()[isym];
        for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
            double const s = j ? unit_cell_.symmetry()[isym].spin_rotation(2, 2) : 1.0;
            auto& v_ae     = paw_potential_->ae_component(j);
            auto& v_ps     = paw_potential_->ps_component(j);
            v_ae[ja] += rotate(rotm, s, v_ae[ia]);
            v_ps[ja] += rotate(rotm, s, v_ps[ia]);
        }
        (*paw_ae_exc_)[ja] += rotate(rotm, 1, (*paw_ae_exc_)[ia]);
        (*paw_ps_exc_)[ja] += rotate(rotm, 1, (*paw_ps_exc_)[ia]);
    }
    for (auto const& e : source) {
        paw_hartree_total_energy_ += energy[e[1]][0] - energy[e[1]][1];
    }
    comm_.allreduce(&paw_hartree_total_energy_, 1);

    paw_potential_->sync();
    std::vector<Spheric_function_set<double, paw_atom_index_t>*> ae_comp;
    std::vector<Spheric_function_set<double, paw_atom_index_t>*> ps_comp;
    for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
        ae_comp.push_back(&paw_potential_->ae_component(j));
        ps_comp.push_back(&paw_potential_->ps_component(j));
    }
    sirius::symmetrize_mt_function(unit_cell_, ctx_.rotm_rlm(), ctx_.mpi_grid_mt_sym(), ctx_.num_mag_dims(), ae_comp);
    sirius::symmetrize_mt_function(unit_cell_, ctx_.rotm_rlm(), ctx_.mpi_grid_mt_sym(), ctx_.num_mag_dims(), ps_comp);

    /* symmetrize ae- component of Exc */
    paw_ae_exc_->sync(unit_cell_.spl_num_paw_atoms());
    ae_comp.clear();
    ae_comp.push_back(paw_ae_exc_.get());
    sirius::symmetrize_mt_function(unit_cell_, ctx_.rotm_rlm(), ctx_.mpi_grid_mt_sym(), 0, ae_comp);

    /* symmetrize ps- component of Exc */
    paw_ps_exc_->sync(unit_cell_.spl_num_paw_atoms());
    ps_comp.clear();
    ps_comp.push_back(paw_ps_exc_.get());
    sirius::symmetrize_mt_function(unit_cell_, ctx_.rotm_rlm(), ctx_.mpi_grid_mt_sym(), 0, ps_comp);

    /* calculate PAW Dij matrix */
    int n_paw_atoms_loc = unit_cell_.spl_num_paw_atoms().local_size();
    #pragma omp parallel for
    for (int ialoc = 0; ialoc < n_paw_atoms_loc; ialoc++) {
        auto i  = unit_cell_.spl_num_paw_atoms().global_index(paw_atom_index_t::local(ialoc));
        auto ia = unit_cell_.paw_atom_index(i);
        calc_PAW_local_Dij(ia, d_mtrx_paw_[i]);
    }
    if (ctx_.cb().external_xc_) {
        // Remove Q*Vxc from the nonlocal operator. Keeping the correction in the
        // PAW matrix also removes it from the one-electron double-counting term.
        xc_potential_->rg().fft_transform(-1);
        std::vector<Periodic_function<double> const*> xc_fields{xc_potential_.get()};
        for (int j = 0; j < ctx_.num_mag_dims(); j++) {
            xc_fields.push_back(&effective_magnetic_field(j));
        }
        std::vector<mdarray<double, 3>> qxc;
        for (int ia = 0; ia < unit_cell_.num_atoms(); ia++) {
            int n = unit_cell_.atom(ia).mt_basis_size();
            qxc.push_back(mdarray<double, 3>({n, n, ctx_.num_mag_dims() + 1}));
        }
        generate_d_mtrx(xc_fields, qxc);
        for (auto it : unit_cell_.spl_num_paw_atoms()) {
            auto ia = unit_cell_.paw_atom_index(it.i);
            auto& d = d_mtrx_paw_[it.i];
            for (size_t i = 0; i < d.size(); i++) {
                d[i] -= qxc[ia][i];
            }
        }
    }
    for (int i = 0; i < unit_cell_.num_paw_atoms(); i++) {
        auto location = unit_cell_.spl_num_paw_atoms().location(typename paw_atom_index_t::global(i));
        comm_.bcast(d_mtrx_paw_[i].at(memory_t::host), d_mtrx_paw_[i].size(), location.ib);
    }

    // The joint nonlocal XC energy is evaluated once on reconstructed fields.
    // Its local matrix derivatives supplement the electrostatic PAW terms.
    if (ctx_.cb().external_xc_) {
        for (int i = 0; i < unit_cell_.num_paw_atoms(); i++) {
            add_external_projector_d_mtrx(unit_cell_.paw_atom_index(paw_atom_index_t::global(i)), d_mtrx_paw_[i]);
        }
    }

    /* add paw Dij to uspp Dij */
    #pragma omp parallel for
    for (int i = 0; i < unit_cell_.num_paw_atoms(); i++) {
        auto ia    = unit_cell_.paw_atom_index(typename paw_atom_index_t::global(i));
        auto& atom = unit_cell_.atom(ia);

        for (int imagn = 0; imagn < ctx_.num_mag_dims() + 1; imagn++) {
            for (int ib2 = 0; ib2 < atom.mt_basis_size(); ib2++) {
                for (int ib1 = 0; ib1 < atom.mt_basis_size(); ib1++) {
                    d_mtrx_[ia](ib1, ib2, imagn) += d_mtrx_paw_[i](ib1, ib2, imagn);
                }
            }
        }
    }
}

double
xc_mt_paw(std::vector<XC_functional> const& xc_func__, int lmax__, int num_mag_dims__, SHT const& sht__,
          Radial_grid<double> const& rgrid__, std::vector<Flm const*> rho__, std::vector<double> const& rho_core__,
          std::vector<Flm>& vxc__, Flm& exclm__, bool use_lapl__)
{
    int lmmax = sf::lmmax(lmax__);

    /* new array to store core and valence densities */
    Flm rho0(lmmax, rgrid__);

    if (rho0.size(0) != rho__[0]->size(0)) {
        std::stringstream s;
        s << "Sizes of rho0 and rho do not match" << std::endl
          << "  rho0.size(0) : " << rho0.size(0) << std::endl
          << "  rho__[0]->size(0) : " << rho__[0]->size(0) << std::endl
          << "  lmax : " << lmax__;
        RTE_THROW(s);
    }

    rho0.zero();
    rho0 += (*rho__[0]);

    double invY00 = 1.0 / y00;

    /* add core density */
    for (int ir = 0; ir < rgrid__.num_points(); ir++) {
        rho0(0, ir) += invY00 * rho_core__[ir];
    }

    std::vector<Flm const*> rho;
    rho.push_back(&rho0);
    for (int j = 0; j < num_mag_dims__; j++) {
        rho.push_back(rho__[j + 1]);
    }

    std::vector<Flm*> vxc;
    for (int j = 0; j < num_mag_dims__ + 1; j++) {
        vxc.push_back(&vxc__[j]);
    }

    sirius::xc_mt(rgrid__, sht__, xc_func__, num_mag_dims__, rho, vxc, &exclm__, use_lapl__);
    return inner(exclm__, rho0);
}

double
Potential::calc_PAW_hartree_potential(Atom const& atom__, Flm const& rho__, Flm& v_tot__)
{
    auto lmmax = rho__.angular_domain_size();

    auto& grid = rho__.radial_grid();

    /* array passed to poisson solver */
    Flm v_ha(lmmax, grid);
    v_ha.zero();

    poisson_vmt<true>(atom__, rho__, v_ha);

    /* add hartree contribution */
    v_tot__ += v_ha;

    return 0.5 * inner(rho__, v_ha);
}

double
Potential::calc_PAW_local_potential(typename atom_index_t::global ia__, bool ae__, std::vector<Flm const*> density__)
{
    auto& atom = unit_cell_.atom(ia__);

    auto component = [&](int i) -> Flm& {
        return ae__ ? paw_potential_->ae_component(i)[ia__] : paw_potential_->ps_component(i)[ia__];
    };

    /* calculation of XC potential */
    if (!ctx_.cb().external_xc_) {
        auto& core  = ae__ ? atom.type().paw_ae_core_charge_density() : atom.type().ps_core_charge_density();
        auto& exc   = ae__ ? (*paw_ae_exc_)[ia__] : (*paw_ps_exc_)[ia__];
        auto& rgrid = atom.type().radial_grid();
        int l_max   = 2 * atom.type().indexr().lmax();

        std::vector<Flm> vxc;
        for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
            vxc.emplace_back(sf::lmmax(l_max), rgrid);
        }
        sirius::xc_mt_paw(xc_func_, l_max, ctx_.num_mag_dims(), *sht_, rgrid, density__, core, vxc, exc,
                          ctx_.cfg().settings().xc_use_lapl());
        for (int i = 0; i < ctx_.num_mag_dims() + 1; i++) {
            component(i) += vxc[i];
        }
    }

    return calc_PAW_hartree_potential(atom, *density__[0], component(0));
}

void
Potential::calc_PAW_local_Dij(typename atom_index_t::global ia__, mdarray<double, 3>& paw_dij__)
{
    paw_dij__.zero();

    auto& atom = unit_cell_.atom(ia__);

    auto& atom_type = atom.type();

    auto& paw_ae_wfs = atom_type.ae_paw_wfs_array();
    auto& paw_ps_wfs = atom_type.ps_paw_wfs_array();

    /* get lm size for density */
    int lmax  = atom_type.indexr().lmax();
    int lmmax = sf::lmmax(2 * lmax);

    auto l_by_lm = sf::l_by_lm(2 * lmax);

    auto& GC = gaunt_coefficients_rrr(lmax);

    auto nbrf = atom_type.num_beta_radial_functions();

    /* store integrals here */
    mdarray<double, 3> integrals({lmmax, nbrf * (nbrf + 1) / 2, ctx_.num_mag_dims() + 1});

    auto& rgrid = atom_type.radial_grid();

    /* the integral of a spline is a sum of its values with fixed weights */
    int nr       = rgrid.num_points();
    auto const w = Spline<double>(rgrid).integration_weights();

    int lmax3 = 2 * lmax;
    std::vector<double> ae_part(nr);
    std::vector<double> ps_part(nr * (lmax3 + 1));

    for (int irb2 = 0; irb2 < nbrf; irb2++) {
        for (int irb1 = 0; irb1 <= irb2; irb1++) {
            for (int irad = 0; irad < nr; irad++) {
                ae_part[irad] = w[irad] * paw_ae_wfs(irad, irb1) * paw_ae_wfs(irad, irb2);
            }
            for (int l3 = 0; l3 <= lmax3; l3++) {
                auto& q = atom_type.q_radial_function(irb1, irb2, l3);
                for (int irad = 0; irad < nr; irad++) {
                    ps_part[l3 + (lmax3 + 1) * irad] =
                            w[irad] * (paw_ps_wfs(irad, irb1) * paw_ps_wfs(irad, irb2) + q(irad));
                }
            }

            for (int imagn = 0; imagn < ctx_.num_mag_dims() + 1; imagn++) {
                auto& ae_atom_pot = paw_potential_->ae_component(imagn)[ia__];
                auto& ps_atom_pot = paw_potential_->ps_component(imagn)[ia__];

                auto* result = &integrals(0, packed_index(irb1, irb2), imagn);
                std::fill(result, result + lmmax, 0.0);
                for (int irad = 0; irad < nr; irad++) {
                    auto const* ae = &ae_atom_pot(0, irad);
                    auto const* ps = &ps_atom_pot(0, irad);
                    auto const* pq = &ps_part[(lmax3 + 1) * irad];
                    for (int lm3 = 0; lm3 < lmmax; lm3++) {
                        result[lm3] += ae[lm3] * ae_part[irad] - ps[lm3] * pq[l_by_lm[lm3]];
                    }
                }
            }
        }
    }

    /* calculate Dij */
    for (int ib2 = 0; ib2 < atom_type.mt_basis_size(); ib2++) {
        for (int ib1 = 0; ib1 <= ib2; ib1++) {

            /* get lm quantum numbers (lm index) of the basis functions */
            int lm1 = atom_type.indexb(ib1).lm;
            int lm2 = atom_type.indexb(ib2).lm;

            /* get radial basis functions indices */
            int irb1 = atom_type.indexb(ib1).idxrf;
            int irb2 = atom_type.indexb(ib2).idxrf;

            /* common index */
            int iqij = packed_index(irb1, irb2);

            /* get num of non-zero GC */
            int num_non_zero_gk = GC.num_gaunt(lm1, lm2);

            for (int imagn = 0; imagn < ctx_.num_mag_dims() + 1; imagn++) {
                /* add nonzero coefficients */
                for (int inz = 0; inz < num_non_zero_gk; inz++) {
                    auto& lm3coef = GC.gaunt(lm1, lm2, inz);

                    /* add to atom Dij an integral of dij array */
                    paw_dij__(ib1, ib2, imagn) += lm3coef.coef * integrals(lm3coef.lm3, iqij, imagn);
                }

                if (ib1 != ib2) {
                    paw_dij__(ib2, ib1, imagn) = paw_dij__(ib1, ib2, imagn);
                }
            }
        }
    }
}

double
Potential::calc_PAW_one_elec_energy(Atom const& atom__, mdarray<double, 2> const& density_matrix__,
                                    mdarray<double, 3> const& paw_dij__) const
{
    double energy{0.0};
    int const num_mag_dims = ctx_.num_mag_dims();

    for (int ib2 = 0; ib2 < atom__.mt_basis_size(); ib2++) {
        for (int ib1 = 0; ib1 < atom__.mt_basis_size(); ib1++) {
            for (int imagn = 0; imagn < num_mag_dims + 1; imagn++) {
                energy += density_matrix__(packed_index(ib1, ib2), imagn) * paw_dij__(ib1, ib2, imagn);
            }
        }
    }
    return energy;
}

double
Potential::PAW_xc_total_energy(Density const& density__) const
{
    if (!unit_cell_.num_paw_atoms() || ctx_.cb().external_xc_) {
        return 0;
    }
    /* compute contribution from the core */
    double ecore{0};
    int n_paw_atoms_loc = unit_cell_.spl_num_paw_atoms().local_size();
    #pragma omp parallel for reduction(+ : ecore)
    for (int ialoc = 0; ialoc < n_paw_atoms_loc; ialoc++) {
        auto i  = unit_cell_.spl_num_paw_atoms().global_index(paw_atom_index_t::local(ialoc));
        auto ia = unit_cell_.paw_atom_index(i);

        auto& atom = unit_cell_.atom(ia);

        auto& atom_type = atom.type();

        auto& ps_core = atom_type.ps_core_charge_density();
        auto& ae_core = atom_type.paw_ae_core_charge_density();

        Spline<double> s(atom_type.radial_grid());
        auto y00inv = 1.0 / y00;
        for (int ir = 0; ir < atom_type.num_mt_points(); ir++) {
            s(ir) = y00inv * ((*paw_ae_exc_)[ia](0, ir) * ae_core[ir] - (*paw_ps_exc_)[ia](0, ir) * ps_core[ir]) *
                    std::pow(atom_type.radial_grid(ir), 2);
        }
        ecore += s.interpolate().integrate(0);
    }
    comm_.allreduce(&ecore, 1);

    return inner(*paw_ae_exc_, density__.paw_density().ae_component(0)) -
           inner(*paw_ps_exc_, density__.paw_density().ps_component(0)) + ecore;
}

double
Potential::PAW_one_elec_energy(Density const& density__) const
{
    double e{0};
    int n_paw_atoms_loc = unit_cell_.spl_num_paw_atoms().local_size();
    #pragma omp parallel for reduction(+ : e)
    for (int ialoc = 0; ialoc < n_paw_atoms_loc; ialoc++) {
        auto i  = unit_cell_.spl_num_paw_atoms().global_index(paw_atom_index_t::local(ialoc));
        auto ia = unit_cell_.paw_atom_index(i);
        auto dm = density__.density_matrix_aux(atom_index_t::global(ia));
        e += calc_PAW_one_elec_energy(unit_cell_.atom(ia), dm, d_mtrx_paw_[i]);
    }
    comm_.allreduce(&e, 1);
    return e;
}

} // namespace sirius
