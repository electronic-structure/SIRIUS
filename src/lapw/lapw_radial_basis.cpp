/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file lapw_radial_basis.cpp
 *
 *  \brief Radial basis functions of the LAPW method.
 */

#include "lapw/lapw_radial_basis.hpp"
#include "radial/radial_solver.hpp"
#include "core/la/linalg.hpp"
#include "core/mpi/pstdout.hpp"
#include "core/json.hpp"

namespace sirius {

void
lapw_radial_basis_t::save_spherical_potential() const
{
    nlohmann::json dict;
    dict["x"]                   = atom_type_.radial_grid().values();
    dict["z"]                   = atom_type_.zn();
    dict["rmt"]                 = atom_type_.mt_radius();
    dict["spherical_potential"] = spherical_potential_;
    write_json_to_file(dict, "spherical_potential_" + atom_type_.label() + ".json");
}

void
lapw_radial_basis_t::save_radial_functions(std::string const& fname__) const
{
    nlohmann::json dict;
    dict["x"]                   = atom_type_.radial_grid().values();
    dict["z"]                   = atom_type_.zn();
    dict["rmt"]                 = atom_type_.mt_radius();
    dict["spherical_potential"] = spherical_potential_;

    std::vector<double> veff(spherical_potential_.size());
    for (int ir = 0; ir < atom_type_.num_mt_points(); ir++) {
        veff[ir] = spherical_potential_[ir] + atom_type_.zn() / atom_type_.radial_grid(ir);
    }
    dict["spherical_potential_el"] = veff;

    dict["radial_functions"] = nlohmann::json::array();
    for (int idxrf = 0; idxrf < atom_type_.indexr().size(); idxrf++) {
        std::vector<double> u(atom_type_.num_mt_points());
        std::vector<double> rdudr(atom_type_.num_mt_points());

        for (int ir = 0; ir < atom_type_.num_mt_points(); ir++) {
            u[ir]     = radial_functions_(ir, idxrf, 0);
            rdudr[ir] = radial_functions_(ir, idxrf, 1);
        }

        auto const& rfd = atom_type_.indexr(idxrf);
        dict["radial_functions"].push_back({{"idxrf", idxrf},
                                            {"l", rfd.am.l()},
                                            {"order", rfd.order},
                                            {"idxlo", static_cast<int>(rfd.idxlo)},
                                            {"u", u},
                                            {"rdudr", rdudr}});
    }

    write_json_to_file(dict, fname__);
}

} // namespace sirius

namespace sirius {

int
lapw_radial_basis_t::find_enu()
{
    PROFILE("sirius::lapw_radial_basis_t::find_enu");

    /* unroll {n,l} -> enu map to enable omp for loop */
    std::vector<std::pair<std::pair<int, int>, enu_search_t>> nl_enu_vec(enu_search_.begin(), enu_search_.end());

    std::vector<std::string> errors(nl_enu_vec.size());
    std::vector<int> status(nl_enu_vec.size(), 0);

    #pragma omp parallel for
    for (size_t i = 0; i < nl_enu_vec.size(); i++) {
        int n = nl_enu_vec[i].first.first;
        int l = nl_enu_vec[i].first.second;
        try {
            nl_enu_vec[i].second = sirius::find_enu(rel_, atom_type_.zn(), n, l, atom_type_.radial_grid(),
                                                    spherical_potential_, nl_enu_vec[i].second);
            status[i]            = 1;
        } catch (std::exception const& e) {
            errors[i] = e.what();
        }
    }
    int ierr{0};
    std::stringstream s;
    s << "lapw_radial_basis_t::find_enu()"
      << std::endl
      //<< "  atom symmetry class id : " << id_ << std::endl
      << "  atom type label        : " << atom_type_.label() << std::endl
      << "  atom symbol            : " << atom_type_.symbol() << std::endl;
    for (size_t i = 0; i < nl_enu_vec.size(); i++) {
        if (status[i]) {
            enu_search_[nl_enu_vec[i].first] = nl_enu_vec[i].second;
        } else {
            ierr++;
            s << errors[i] << std::endl;
        }
    }
    if (ierr) {
        RTE_WARNING(s);
    }

    /* update the {n,l} -> enu map */
    for (auto& e : nl_enu_vec) {
        enu_search_[e.first] = e.second;
    }

    /* update AW linearization energies */
    for (int l = 0; l < atom_type_.num_aw_descriptors(); l++) {
        for (auto& d : this->aw_descriptors_[l]) {
            if (d.auto_enu) {
                d.enu = enu_search_[{d.n, d.l}].enu;
            }
        }
    }
    /* update LO linearization energies */
    for (int idxlo = 0; idxlo < atom_type_.num_lo_descriptors(); idxlo++) {
        for (auto& d : this->lo_descriptors_[idxlo].rsd_set) {
            if (d.auto_enu) {
                d.enu = enu_search_[{d.n, d.l}].enu;
            }
        }
    }

    return ierr;
}

int
lapw_radial_basis_t::generate_aw_radial_functions()
{
    return generate_aw(radial_functions_, surface_derivatives_);
}

int
lapw_radial_basis_t::generate_aw(mdarray<double, 3>& rf, mdarray<double, 2>& sd, radial_response_t* dr,
                                 std::vector<double> const* dv, decltype(lapw_point_core_t::states) const* dcore,
                                 enu_directions_t const* directions) const
{
    int nmtp = atom_type_.num_mt_points();

    Radial_solver solver(atom_type_.zn(), spherical_potential_, atom_type_.radial_grid());

    struct compute_all_orders_result
    {
        bool success{false};
        std::string error;
    };

    auto compute_all_orders = [&](int l, double enu_shift) -> compute_all_orders_result {
        Spline<double> s(atom_type_.radial_grid());

        compute_all_orders_result r;
        std::stringstream sinfo;
        sinfo << " l = " << l << ", enu_shift = " << enu_shift << std::endl;

        for (int order = 0; order < (int)atom_type_.aw_descriptor(l).size(); order++) {
            sinfo << "  order = " << order << std::endl;
            auto rsd = this->aw_descriptors_[l][order];

            auto idxrf = atom_type_.indexr().index_of(angular_momentum(l), order);

            try {
                /* integrate radial equation forward and find radial solution */
                radial_solver_result_t result;
                if (dr) {
                    auto const& direction = rsd.auto_enu ? directions->at({rsd.n, rsd.l}) : *dv;
                    auto [f, df] = solver.solve_potential_response(rsd.dme, rsd.l, rsd.enu + enu_shift, direction);
                    if (point_core_) {
                        point_core_->project_response(rsd.l, atom_type_.radial_grid(), f, df, *dcore);
                    }
                    result = std::move(f);
                    for (int ir = 0; ir < nmtp; ++ir) {
                        dr->radial(ir, idxrf, 0) = df.p[ir];
                        dr->radial(ir, idxrf, 1) = df.rdudr[ir];
                    }
                    for (int i : {0, 1, 2}) {
                        dr->surface(i, idxrf) = df.uderiv[i];
                    }
                } else {
                    result = solver.solve(rel_, rsd.dme, rsd.l, rsd.enu + enu_shift);
                    if (point_core_) {
                        point_core_->project(rsd.l, atom_type_.radial_grid(), result);
                    }
                }
                for (int ir = 0; ir < nmtp; ir++) {
                    rf(ir, idxrf, 0) = result.p[ir];
                    rf(ir, idxrf, 1) = result.rdudr[ir];
                }
                for (int i : {0, 1, 2}) {
                    sd(i, idxrf) = result.uderiv[i];
                }
            } catch (std::exception const& e) {
                r.success = false;
                sinfo << e.what();
                r.error = sinfo.str();
                return r;
            }

            /* orthogonalize to previous radial functions */
            for (int order1 = 0; order1 < order; order1++) {
                auto idxrf1 = atom_type_.indexr().index_of(angular_momentum(l), order1);

                for (int ir = 0; ir < nmtp; ir++) {
                    s(ir) = rf(ir, idxrf, 0) * rf(ir, idxrf1, 0);
                }

                /* <u_{\nu'}|u_{\nu}> */
                double ovlp = s.interpolate().integrate(0);
                if (dr) {
                    for (int ir = 0; ir < nmtp; ++ir) {
                        s(ir) = dr->radial(ir, idxrf, 0) * rf(ir, idxrf1, 0) +
                                rf(ir, idxrf, 0) * dr->radial(ir, idxrf1, 0);
                    }
                    double dovlp = s.interpolate().integrate(0);
                    for (int q : {0, 1}) {
                        for (int ir = 0; ir < nmtp; ++ir) {
                            dr->radial(ir, idxrf, q) -= dr->radial(ir, idxrf1, q) * ovlp + rf(ir, idxrf1, q) * dovlp;
                        }
                    }
                    for (int i : {0, 1, 2}) {
                        dr->surface(i, idxrf) -= dr->surface(i, idxrf1) * ovlp + sd(i, idxrf1) * dovlp;
                    }
                }

                for (int ir = 0; ir < nmtp; ir++) {
                    rf(ir, idxrf, 0) -= rf(ir, idxrf1, 0) * ovlp;
                    rf(ir, idxrf, 1) -= rf(ir, idxrf1, 1) * ovlp;
                }
                for (int i : {0, 1, 2}) {
                    sd(i, idxrf) -= sd(i, idxrf1) * ovlp;
                }
            }

            /* normalize orthogonal function */
            for (int ir = 0; ir < nmtp; ir++) {
                s(ir) = std::pow(rf(ir, idxrf, 0), 2);
            }
            auto norm = s.interpolate().integrate(0);

            /* in case of linear dependency return failure */
            if (std::abs(norm) < 1e-8) {
                r.success = false;
                sinfo << "  linear dependent radial function" << std::endl << "  norm : " << norm << std::endl;
                r.error = sinfo.str();
                return r;
            }

            if (dr) {
                for (int ir = 0; ir < nmtp; ++ir) {
                    s(ir) = rf(ir, idxrf, 0) * dr->radial(ir, idxrf, 0);
                }
                double dlognorm = s.interpolate().integrate(0) / norm;
                double invnorm  = 1 / std::sqrt(norm);
                for (int q : {0, 1}) {
                    for (int ir = 0; ir < nmtp; ++ir) {
                        dr->radial(ir, idxrf, q) = (dr->radial(ir, idxrf, q) - rf(ir, idxrf, q) * dlognorm) * invnorm;
                    }
                }
                for (int i : {0, 1, 2}) {
                    dr->surface(i, idxrf) = (dr->surface(i, idxrf) - sd(i, idxrf) * dlognorm) * invnorm;
                }
            }
            norm = 1.0 / std::sqrt(norm);

            for (int ir = 0; ir < nmtp; ir++) {
                rf(ir, idxrf, 0) *= norm;
                rf(ir, idxrf, 1) *= norm;
            }
            /* aw radial function can't be zero at MT boundary */
            if (std::abs(rf(nmtp - 1, idxrf, 0)) < 1e-2) {
                r.success = false;
                sinfo << "  radial function is zero at the muffin-tin boundary"
                      << "  value : " << rf(nmtp - 1, idxrf, 0);
                r.error = sinfo.str();
                return r;
            }
            for (int i : {0, 1, 2}) {
                sd(i, idxrf) *= norm;
            }
        } // order
        r.success = true;
        return r;
    };

    std::vector<std::string> errors(atom_type_.num_aw_descriptors());
    std::vector<int> status(atom_type_.num_aw_descriptors(), 0);

    #pragma omp parallel for schedule(dynamic, 1) default(shared)
    for (int l = 0; l < atom_type_.num_aw_descriptors(); l++) {
        /* take first radial function */
        auto rsd = aw_descriptors_[l][0];
        /* try to increase linearisation energy several times in order to find linearly independent
         * radial functions */
        compute_all_orders_result r;
        /* Enu for this level was searched; this should not produce degenerate radial functions */
        double e_shift{0.0};
        if (rsd.auto_enu) {
            r = compute_all_orders(l, e_shift);
        } else {
            /* for high l values, Enu is typically set in the species files and is not searched;
             * in case of trouble with them we need to increase linearisation energies */
            double de{0.1};
            for (int k = 0; k < 100; k++) {
                r = compute_all_orders(l, e_shift);
                if (r.success) {
                    break;
                } else {
                    e_shift += de;
                    de *= 1.1;
                }
            }
        }

        if (r.success) {
            status[l] = 1;
            /* divide by r */
            for (int order = 0; order < (int)atom_type_.aw_descriptor(l).size(); order++) {
                auto idxrf = atom_type_.indexr().index_of(angular_momentum(l), order);
                for (int ir = 0; ir < nmtp; ir++) {
                    rf(ir, idxrf, 0) *= atom_type_.radial_grid().x_inv(ir);
                    if (dr) {
                        dr->radial(ir, idxrf, 0) *= atom_type_.radial_grid().x_inv(ir);
                    }
                }
            }
        } else {
            errors[l] = r.error;
        }
    } // l

    int ierr{0};
    std::stringstream s;
    s << "lapw_radial_basis_t::generate_aw_radial_functions()"
      << std::endl
      //<< "  atom symmetry class id : " << id_ << std::endl
      << "  atom type label        : " << atom_type_.label() << std::endl
      << "  atom symbol            : " << atom_type_.symbol() << std::endl;
    for (int i = 0; i < atom_type_.num_aw_descriptors(); i++) {
        if (!status[i]) {
            ierr++;
            s << errors[i] << std::endl;
        }
    }
    if (ierr) {
        RTE_WARNING(s);
    }
    return ierr;
}

// At a band edge the boundary condition F(V-E)=0 fixes dE. Top: u(R)=0, bottom: p'(R)=0.
lapw_radial_basis_t::enu_directions_t
lapw_radial_basis_t::enu_directions(std::vector<double> const& dv) const
{
    enu_directions_t result;
    if (enu_search_.empty()) {
        return result;
    }
    auto const& grid = atom_type_.radial_grid();
    Radial_solver solver(atom_type_.zn(), spherical_potential_, grid);
    std::vector<double> ones(dv.size(), 1);
    for (auto const& [nl, band] : enu_search_) {
        auto edge = [&](double energy, bool top) {
            auto boundary = [&](auto const& f) { return top ? f.uderiv[0] : f.uderiv[0] + grid.last() * f.uderiv[1]; };
            auto [f, df]  = solver.solve_potential_response(0, nl.second, energy, dv);
            auto shift    = solver.solve_potential_response(0, nl.second, energy, ones);
            double denominator = boundary(shift.second);
            double de          = boundary(df) / denominator;
            if (!std::isfinite(de) || !(std::abs(boundary(f) / denominator) < 1e-7)) {
                RTE_THROW("Invalid radial boundary root for linearization energy response");
            }
            return de;
        };
        // For a coarse bottom (mode 3) the search bracket shifts with the top.
        double de = band.auto_enu == 2 ? edge(band.ebot, false) : edge(band.etop, true);
        if (band.auto_enu == 1) {
            de = 0.5 * (de + edge(band.ebot, false));
        }
        auto& shift = result[nl];
        shift       = dv;
        for (double& value : shift) {
            value -= de;
        }
    }
    return result;
}

/// Response of the valence basis, including its matching data at the fixed muffin-tin surface.
lapw_radial_basis_t::radial_response_t
lapw_radial_basis_t::potential_response(std::vector<double> const& dv,
                                        decltype(lapw_point_core_t::states) const& dcore) const
{
    if (rel_ != relativity_t::none) {
        RTE_THROW("Radial valence response requires nonrelativistic radial functions");
    }
    radial_response_t primal(atom_type_), tangent(atom_type_);
    auto directions = enu_directions(dv);
    if (generate_aw(primal.radial, primal.surface, &tangent, &dv, &dcore, &directions)) {
        RTE_THROW("Failed to generate augmented-wave response");
    }
    for (int j = 0; j < atom_type_.num_lo_descriptors(); ++j) {
        auto dlo = local_orbital_response(j, dv, dcore, directions);
        auto idx = atom_type_.indexr().index_of(rf_lo_index(j));
        for (int q : {0, 1}) {
            for (int ir = 0; ir < atom_type_.num_mt_points(); ++ir) {
                tangent.radial(ir, idx, q) = dlo(ir, q);
            }
        }
    }
    return tangent;
}

using lo_surface_matrix_t = std::array<std::array<double, 3>, 3>;

static int
solve_lo_matching(lo_surface_matrix_t surface, int n, double* rhs)
{
    return la::wrap(la::lib_t::lapack).gesv(n, 1, surface[0].data(), 3, rhs, 3);
}

/// Directional change of a normalized local orbital at fixed radius.
mdarray<double, 2>
lapw_radial_basis_t::local_orbital_response(int idxlo, std::vector<double> const& dv,
                                            decltype(lapw_point_core_t::states) const& dcore,
                                            enu_directions_t const& directions) const
{
    if (rel_ != relativity_t::none) {
        RTE_THROW("Local-orbital potential response requires nonrelativistic radial functions");
    }
    auto const& grid = atom_type_.radial_grid();
    auto const& set  = lo_descriptors_.at(idxlo).rsd_set;
    int n = static_cast<int>(set.size()), nr = grid.num_points();
    RTE_ASSERT(n >= 1 && n <= 3);
    Radial_solver solver(atom_type_.zn(), spherical_potential_, grid);
    std::array<std::pair<radial_solver_result_t, radial_solver_result_t>, 3> radial;
    lo_surface_matrix_t surface{};
    for (int j = 0; j < n; ++j) {
        auto const& rsd       = set[j];
        auto const& direction = rsd.auto_enu ? directions.at({rsd.n, rsd.l}) : dv;
        radial[j]             = solver.solve_potential_response(rsd.dme, rsd.l, rsd.enu, direction);
        auto& [f, df]         = radial[j];
        if (point_core_) {
            point_core_->project_response(rsd.l, grid, f, df, dcore);
        }
        surface[j] = f.uderiv;
    }
    // B b = e for the local orbital, hence B db = -(dB) b for its response.
    std::array<double, 3> b{}, db{};
    b[n - 1] = 1;
    if (solve_lo_matching(surface, n, b.data()) != 0) {
        RTE_THROW("Singular local-orbital matching matrix");
    }
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
            db[k] -= radial[j].second.uderiv[k] * b[j];
        }
    }
    if (solve_lo_matching(surface, n, db.data()) != 0) {
        RTE_THROW("Singular local-orbital matching matrix for response");
    }
    mdarray<double, 2> u({nr, 2}), du({nr, 2});
    u.zero();
    du.zero();
    Spline<double> norm2(grid), overlap(grid);
    for (int i = 0; i < nr; ++i) {
        for (int j = 0; j < n; ++j) {
            auto const& [f, df] = radial[j];
            u(i, 0) += b[j] * f.p[i] * grid.x_inv(i);
            u(i, 1) += b[j] * f.rdudr[i];
            du(i, 0) += (db[j] * f.p[i] + b[j] * df.p[i]) * grid.x_inv(i);
            du(i, 1) += db[j] * f.rdudr[i] + b[j] * df.rdudr[i];
        }
        norm2(i)   = u(i, 0) * u(i, 0);
        overlap(i) = u(i, 0) * du(i, 0);
    }
    double n2       = norm2.interpolate().integrate(2);
    double dlognorm = overlap.interpolate().integrate(2) / n2;
    double invnorm  = 1 / std::sqrt(n2);
    for (int q = 0; q < 2; ++q) {
        for (int i = 0; i < nr; ++i) {
            du(i, q) = (du(i, q) - u(i, q) * dlognorm) * invnorm;
        }
    }
    return du;
}

int
lapw_radial_basis_t::generate_lo_radial_functions()
{
    int nmtp = atom_type_.num_mt_points();

    Radial_solver solver(atom_type_.zn(), spherical_potential_, atom_type_.radial_grid());

    std::vector<std::string> errors(atom_type_.num_lo_descriptors());
    std::vector<int> status(atom_type_.num_lo_descriptors(), 0);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int idxlo = 0; idxlo < atom_type_.num_lo_descriptors(); idxlo++) {
        try {
            Spline<double> s(atom_type_.radial_grid());
            lo_surface_matrix_t rderiv{};

            /* number of radial functions */
            int num_rf = static_cast<int>(this->lo_descriptors_[idxlo].rsd_set.size());
            RTE_ASSERT(num_rf <= 3);

            std::vector<std::vector<double>> u(num_rf);
            std::vector<std::vector<double>> rdudr(num_rf);

            for (int irf = 0; irf < num_rf; irf++) {
                auto rsd = this->lo_descriptors_[idxlo].rsd_set[irf];

                auto result = solver.solve(rel_, rsd.dme, rsd.l, rsd.enu);
                if (point_core_) {
                    point_core_->project(rsd.l, atom_type_.radial_grid(), result);
                }

                u[irf]     = result.p;
                rdudr[irf] = result.rdudr;

                /* divide by r */
                for (int ir = 0; ir < nmtp; ir++) {
                    /* store u(r) = p(r)/r */
                    u[irf][ir] *= atom_type_.radial_grid().x_inv(ir);
                }

                for (int i = 0; i < num_rf; i++) {
                    /* matrix of derivatives */
                    rderiv[irf][i] = result.uderiv[i];
                }
            }

            double b[]    = {0, 0, 0};
            b[num_rf - 1] = 1.0;

            int info = solve_lo_matching(rderiv, num_rf, b);

            if (info) {
                std::stringstream s;
                s << "a[i][j] = ";
                for (int i = 0; i < num_rf; i++) {
                    for (int j = 0; j < num_rf; j++) {
                        s << rderiv[i][j] << " ";
                    }
                }
                s << std::endl;
                s << "atom: " << atom_type_.label() << std::endl
                  << "zn: " << atom_type_.zn() << std::endl
                  << "l: " << this->lo_descriptors_[idxlo].am.l() << std::endl;
                s << "gesv returned " << info;
                RTE_THROW(s);
            }

            /* index of local orbital radial function */
            auto idxrf = atom_type_.indexr().index_of(rf_lo_index(idxlo));
            /* take linear combination of radial solutions */
            for (int order = 0; order < num_rf; order++) {
                for (int ir = 0; ir < nmtp; ir++) {
                    /* u(r) function */
                    radial_functions_(ir, idxrf, 0) += b[order] * u[order][ir];
                    /* r(du/dr) function */
                    radial_functions_(ir, idxrf, 1) += b[order] * rdudr[order][ir];
                }
            }

            /* find norm of constructed local orbital */
            for (int ir = 0; ir < nmtp; ir++) {
                s(ir) = std::pow(radial_functions_(ir, idxrf, 0), 2);
            }
            double norm = 1.0 / std::sqrt(s.interpolate().integrate(2));

            /* normalize */
            for (int ir = 0; ir < nmtp; ir++) {
                radial_functions_(ir, idxrf, 0) *= norm;
                radial_functions_(ir, idxrf, 1) *= norm;
            }

            if (std::abs(radial_functions_(nmtp - 1, idxrf, 0)) > 1e-10) {
                std::stringstream s;
                s << "local orbital " << idxlo << " is not zero at MT boundary"
                  << std::endl
                  //<< "  atom symmetry class id : " << id() << " (" << atom_type().symbol() << ")" << std::endl
                  << "  value : " << radial_functions_(nmtp - 1, idxrf, 0) << std::endl
                  << "  number of MT points: " << nmtp << std::endl
                  << "  MT radius: " << atom_type_.radial_grid().last() << std::endl
                  << "  matrix of derivatives:" << std::endl;
                for (int i = 0; i < num_rf; i++) {
                    for (int j = 0; j < num_rf; j++) {
                        s << rderiv[i][j] << " ";
                    }
                    s << std::endl;
                }
                s << "  b_coeffs: ";
                for (int j = 0; j < num_rf; j++) {
                    s << b[j] << " ";
                }
                s << std::endl;
                s << "  norm: " << norm << std::endl;
                double d{0};
                for (int i = 0; i < num_rf; i++) {
                    d += b[i] * rderiv[i][0];
                }
                s << "  expected value at MT boundary from the linear equations: " << d << std::endl;
                for (int i = 0; i < num_rf; i++) {
                    s << " rderiv, u: " << rderiv[i][0] << " " << u[i][nmtp - 1] << std::endl;
                }
                RTE_WARNING(s);
            }
            status[idxlo] = 1;
        } catch (std::exception const& e) {
            errors[idxlo] = e.what();
        }
    }

    int ierr{0};
    std::stringstream s;
    s << "lapw_radial_basis_t::generate_lo_radial_functions()" << std::endl
      << "  atom type label        : " << atom_type_.label() << std::endl
      << "  atom symbol            : " << atom_type_.symbol() << std::endl;
    for (int idxlo = 0; idxlo < atom_type_.num_lo_descriptors(); idxlo++) {
        if (!status[idxlo]) {
            ierr++;
            s << "  local orbital index    : " << idxlo << std::endl << errors[idxlo] << std::endl;
        }
    }
    if (ierr) {
        RTE_WARNING(s);
    }

    if (!ierr && atom_type_.parameters().cfg().control().verification() > 0 && atom_type_.num_lo_descriptors() > 0) {
        check_lo_linear_independence(0.0001);
    }

    return ierr;
}

std::vector<int>
lapw_radial_basis_t::check_lo_linear_independence(double tol__) const
{
    int nmtp = atom_type_.num_mt_points();
    int nlo  = atom_type_.num_lo_descriptors();

    Spline<double> s(atom_type_.radial_grid());
    la::dmatrix<double> loprod(nlo, nlo);
    loprod.zero();
    for (int idxlo1 = 0; idxlo1 < nlo; idxlo1++) {

        int idxrf1 = atom_type_.indexr().index_of(rf_lo_index(idxlo1));

        for (int idxlo2 = 0; idxlo2 < nlo; idxlo2++) {

            int idxrf2 = atom_type_.indexr().index_of(rf_lo_index(idxlo2));

            if (lo_descriptors_[idxlo1].am == lo_descriptors_[idxlo2].am) {

                for (int ir = 0; ir < nmtp; ir++) {
                    s(ir) = radial_functions_(ir, idxrf1, 0) * radial_functions_(ir, idxrf2, 0);
                }
                loprod(idxlo1, idxlo2) = s.interpolate().integrate(2);
            }
        }
    }

    mdarray<double, 2> ovlp({nlo, nlo});
    copy(loprod, ovlp);

    auto stdevp = la::Eigensolver_factory("lapack");

    std::vector<double> loprod_eval(nlo);
    la::dmatrix<double> loprod_evec(nlo, nlo);

    stdevp->solve(nlo, loprod, &loprod_eval[0], loprod_evec);

    if (loprod_eval[0] < tol__) {
        std::cout << "local orbitals are almost linearly dependent" << std::endl << "overlap matrix" << std::endl;
        for (int i = 0; i < nlo; i++) {
            for (int j = 0; j < nlo; j++) {
                std::cout << ovlp(i, j) << " ";
            }
            std::cout << std::endl;
        }
        std::cout << "overlap matrix eigen-values:" << std::endl;
        for (int i = 0; i < nlo; i++) {
            std::cout << loprod_eval[i] << " ";
        }
        std::cout << std::endl;
        std::cout << "smallest eigenvalue: " << loprod_eval[0] << std::endl;
    }

    std::vector<int> inc(nlo, 0);

    /* try all local orbitals */
    for (int i = 0; i < nlo; i++) {
        inc[i] = 1;

        std::vector<int> ilo;
        for (int j = 0; j < nlo; j++) {
            if (inc[j] == 1) {
                ilo.push_back(j);
            }
        }

        std::vector<double> eval(ilo.size());
        la::dmatrix<double> evec(static_cast<int>(ilo.size()), static_cast<int>(ilo.size()));
        la::dmatrix<double> tmp(static_cast<int>(ilo.size()), static_cast<int>(ilo.size()));
        for (int j1 = 0; j1 < (int)ilo.size(); j1++) {
            for (int j2 = 0; j2 < (int)ilo.size(); j2++) {
                tmp(j1, j2) = ovlp(ilo[j1], ilo[j2]);
            }
        }

        stdevp->solve(static_cast<int>(ilo.size()), tmp, &eval[0], evec);

        if (eval[0] < tol__) {
            std::cout << "local orbital " << i << " can be removed" << std::endl;
            inc[i] = 0;
        }
    }
    return inc;
}

int
lapw_radial_basis_t::generate_radial_functions()
{
    PROFILE("sirius::lapw_radial_basis_t::generate_radial_functions");

    //if (update_enu__) {
    //    auto ierr_enu = this->find_enu(rel__);
    //    /* write spherical potential */
    //    if (ierr_enu && atom_type().parameters().cfg().control().save_rf()) {
    //        save_spherical_potential();
    //    }
    //}

    auto ierr_aw = this->generate_aw_radial_functions();
    if (ierr_aw) {
        std::stringstream s;
        s << "generate_aw_radial_functions() failed";
        RTE_WARNING(s);
    }

    auto ierr_lo = this->generate_lo_radial_functions();
    if (ierr_lo) {
        std::stringstream s;
        s << "generate_lo_radial_functions() failed";
        RTE_WARNING(s);
    }

    //if (ierr_aw + ierr_lo == 0) {
    //    copy(rf, radial_functions_);
    //    copy(sd, surface_derivatives_);
    //    if (atom_type().parameters().cfg().control().ortho_rf()) {
    //        orthogonalize_radial_functions();
    //    }
    //} else {
    //    std::stringstream s;
    //    s << "radial functions for atom class " << id_ << " were not found";
    //    RTE_WARNING(s);
    //    if (atom_type().parameters().cfg().control().save_rf()) {
    //        save_spherical_potential();
    //    }
    //}

    //if (atom_type().parameters().cfg().control().save_rf()) {
    //    static int count{0};
    //    std::string fname =
    //            "radial_functions_class_" + std::to_string(id_) + "_step_" + std::to_string(count) + ".json";
    //    save_radial_functions(fname);
    //    count++;
    //}
    return ierr_aw + ierr_lo;
}

void
lapw_radial_basis_t::generate_h_spherical_integrals()
{
    int nmtp  = atom_type_.num_mt_points();
    double a2 = (rel_ == relativity_t::none) ? 0 : sq_alpha_half;

    h_spherical_integrals_.zero();
    #pragma omp parallel default(shared)
    {
        Spline<double> s(atom_type_.radial_grid());
        #pragma omp for
        for (int i1 = 0; i1 < atom_type_.mt_radial_basis_size(); i1++) {
            for (int i2 = 0; i2 < atom_type_.mt_radial_basis_size(); i2++) {
                /* for spherical part of potential integrals are diagonal in l */
                if (atom_type_.indexr(i1).am.l() == atom_type_.indexr(i2).am.l()) {
                    int ll = atom_type_.indexr(i1).am.l() * (atom_type_.indexr(i1).am.l() + 1);
                    for (int ir = 0; ir < nmtp; ir++) {
                        double Minv = 1.0 / (1 - spherical_potential_[ir] * a2);
                        /* u_1(r) * u_2(r) */
                        double t0 = radial_functions_(ir, i1, 0) * radial_functions_(ir, i2, 0);
                        /* r*u'_1(r) * r*u'_2(r) */
                        double t1 = radial_functions_(ir, i1, 1) * radial_functions_(ir, i2, 1);
                        s(ir)     = 0.5 * t1 * Minv +
                                    t0 * (0.5 * ll * Minv +
                                          spherical_potential_[ir] * std::pow(atom_type_.radial_grid(ir), 2));
                    }
                    h_spherical_integrals_(i1, i2) = s.interpolate().integrate(0) / y00;
                }
            }
        }
    }
}

void
lapw_radial_basis_t::generate_o_radial_integrals()
{
    int nmtp = atom_type_.num_mt_points();

    o_radial_integrals_.zero();
    #pragma omp parallel default(shared)
    {
        Spline<double> s(atom_type_.radial_grid());
        #pragma omp for
        for (int l = 0; l <= atom_type_.indexr().lmax(); l++) {
            int nrf = atom_type_.indexr().max_order(l);

            for (int order1 = 0; order1 < nrf; order1++) {
                auto idxrf1 = atom_type_.indexr().index_of(angular_momentum(l), order1);
                for (int order2 = 0; order2 < nrf; order2++) {
                    auto idxrf2 = atom_type_.indexr().index_of(angular_momentum(l), order2);
                    if (order1 == order2) {
                        o_radial_integrals_(l, order1, order2) = 1.0;
                    } else {
                        if (atom_type_.parameters().cfg().settings().simple_lapw_ri()) {
                            for (int ir = 0; ir < nmtp; ir++) {
                                s(ir) = radial_functions_(ir, idxrf1, 0) * radial_functions_(ir, idxrf2, 0) *
                                        std::pow(atom_type_.radial_grid(ir), 2);
                            }
                            o_radial_integrals_(l, order1, order2) = s.interpolate().integrate(0);
                        } else {
                            for (int ir = 0; ir < nmtp; ir++) {
                                s(ir) = radial_functions_(ir, idxrf1, 0) * radial_functions_(ir, idxrf2, 0);
                            }
                            o_radial_integrals_(l, order1, order2) = s.interpolate().integrate(2);
                        }
                    }
                }
            }
        }
    }
}

void
lapw_radial_basis_t::generate_o1_radial_integrals()
{
    int nmtp  = atom_type_.num_mt_points();
    double a2 = (rel_ == relativity_t::none) ? 0 : sq_alpha_half;

    o1_radial_integrals_.zero();
    #pragma omp parallel for
    for (int i1 = 0; i1 < atom_type_.mt_radial_basis_size(); i1++) {
        Spline<double> s(atom_type_.radial_grid());
        for (int i2 = 0; i2 < atom_type_.mt_radial_basis_size(); i2++) {
            /* for spherical part of potential integrals are diagonal in l */
            if (atom_type_.indexr(i1).am.l() == atom_type_.indexr(i2).am.l()) {
                int ll = atom_type_.indexr(i1).am.l() * (atom_type_.indexr(i1).am.l() + 1);
                for (int ir = 0; ir < nmtp; ir++) {
                    double Minv2 = std::pow(1 - spherical_potential_[ir] * a2, -2);
                    /* u_1(r) * u_2(r) */
                    double t0 = radial_functions_(ir, i1, 0) * radial_functions_(ir, i2, 0);
                    /* r*u'_1(r) * r*u'_2(r) */
                    double t1 = radial_functions_(ir, i1, 1) * radial_functions_(ir, i2, 1);
                    s(ir)     = a2 * 0.5 * Minv2 * (t1 + t0 * ll);
                }
                o1_radial_integrals_(i1, i2) = s.interpolate().integrate(0);
            }
        }
    }
}

void
lapw_radial_basis_t::generate_so_radial_integrals()
{
    int nmtp   = atom_type_.num_mt_points();
    double soc = std::pow(2 * speed_of_light, -2);

    Spline<double> s(atom_type_.radial_grid());
    Spline<double> s1(atom_type_.radial_grid());
    Spline<double> ve(atom_type_.radial_grid());

    for (int i = 0; i < nmtp; i++) {
        ve(i) = spherical_potential_[i] + atom_type_.zn() / atom_type_.radial_grid(i);
    }
    ve.interpolate();

    so_radial_integrals_.zero();
    for (int l = 0; l <= atom_type_.indexr().lmax(); l++) {
        int nrf = atom_type_.indexr().max_order(l);

        for (int order1 = 0; order1 < nrf; order1++) {
            auto idxrf1 = atom_type_.indexr().index_of(angular_momentum(l), order1);
            for (int order2 = 0; order2 < nrf; order2++) {
                auto idxrf2 = atom_type_.indexr().index_of(angular_momentum(l), order2);

                for (int ir = 0; ir < nmtp; ir++) {
                    double M = 1.0 - 2 * soc * spherical_potential_[ir];
                    /* first part <f| dVe / dr |f'> */
                    s(ir) = radial_functions_(ir, idxrf1, 0) * radial_functions_(ir, idxrf2, 0) * soc *
                            ve.deriv(1, ir) / pow(M, 2);

                    /* second part <f| d(z/r) / dr |f'> */
                    s1(ir) = radial_functions_(ir, idxrf1, 0) * radial_functions_(ir, idxrf2, 0) * soc *
                             atom_type_.zn() / pow(M, 2);
                }
                s.interpolate();
                s1.interpolate();

                so_radial_integrals_(l, order1, order2) = s.integrate(1) + s1.integrate(-1);
            }
        }
    }
}

void
lapw_radial_basis_t::generate_radial_integrals()
{
    PROFILE("sirius::lapw_radial_basis_t::generate_radial_integrals");

    generate_h_spherical_integrals();
    generate_o_radial_integrals();

    if (rel_ == relativity_t::iora) {
        generate_o1_radial_integrals();
    }

    if (atom_type_.parameters().so_correction()) {
        generate_so_radial_integrals();
    }
}

void
LAPW_radial_basis::sync_radial_integrals(int ic__, int rank__)
{
    auto& rb = radial_basis_of_symmetry_class[ic__];

    unit_cell_.comm().bcast(rb.h_spherical_integrals_.at(memory_t::host),
                            static_cast<int>(rb.h_spherical_integrals_.size()), rank__);
    unit_cell_.comm().bcast(rb.o_radial_integrals_.at(memory_t::host), static_cast<int>(rb.o_radial_integrals_.size()),
                            rank__);
    unit_cell_.comm().bcast(rb.so_radial_integrals_.at(memory_t::host),
                            static_cast<int>(rb.so_radial_integrals_.size()), rank__);
    if (rb.rel_ == relativity_t::iora) {
        unit_cell_.comm().bcast(rb.o1_radial_integrals_.at(memory_t::host),
                                static_cast<int>(rb.o1_radial_integrals_.size()), rank__);
    }
}

void
LAPW_radial_basis::write_enu(std::ostream& out__) const
{
    if (unit_cell_.parameters().verbosity() >= 2) {
        mpi::pstdout pout(unit_cell_.comm());
        if (unit_cell_.comm().rank() == 0) {
            pout << std::endl << "Linearization energies" << std::endl;
        }

        for (auto it : unit_cell_.spl_num_atom_symmetry_classes()) {
            radial_basis_of_symmetry_class[it.i].write_enu(pout);
        }
        RTE_OUT(out__) << pout.flush(0);
    }
}

} // namespace sirius
