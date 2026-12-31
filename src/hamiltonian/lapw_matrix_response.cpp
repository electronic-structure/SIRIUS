/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "lapw_matrix_response.hpp"
#include "lapw/valence_map.hpp"
#include "lapw/kinetic_density.hpp"

namespace sirius {
// The sphere form factor is R^3 j_1(z)/z, with derivative -R^4 j_2(z)/z for z=|G|R.
std::vector<std::complex<double>>
lapw_interstitial_mask_derivative(Unit_cell const& uc, fft::Gvec const& gvec, xc_geometry_direction_t const& direction,
                                  r3::matrix<double> const& strain)
{
    std::vector<std::complex<double>> mask(gvec.num_gvec());
    double trace = strain(0, 0) + strain(1, 1) + strain(2, 2);
    for (int ig = 0; ig < gvec.num_gvec(); ++ig) {
        auto g     = gvec.gvec_cart(gvec_index_t::global(ig));
        auto dg    = dot(transpose(strain), g) * (-1.);
        double len = g.length(), dl = len == 0 ? 0 : dot(dg, g) / len;
        for (int ia = 0; ia < uc.num_atoms(); ++ia) {
            auto const& atom = uc.atom(ia);
            auto x           = uc.get_cartesian_coordinates(atom.position());
            auto const& d    = direction.atoms[ia];
            r3::vector<double> dx{d[0], d[1], d[2]};
            double r = atom.mt_radius(), z = len * r;
            double f  = std::pow(r, 3) * (z == 0 ? 1. / 3 : gsl_sf_bessel_j1(z) / z);
            double df = z == 0 ? 0 : -std::pow(r, 4) * gsl_sf_bessel_j2(z) / z * dl;
            mask[ig] -= (fourpi / uc.omega()) * std::exp(std::complex<double>(0, -dot(g, x))) *
                        (df - f * std::complex<double>(trace, dot(dg, x) + dot(g, dx)));
        }
    }
    return mask;
}

namespace {
using zmat        = matrix<std::complex<double>>;
using dist_matrix = la::dmatrix<std::complex<double>>;

// Project d(M^H A M) directly into the local block of the distributed PW/LO matrix.
void
add_projected(zmat const& m, zmat const& dm, std::complex<double> const* a, zmat const& da, dist_matrix& out)
{
    int mt = m.size(0), nr = out.num_rows_local(), nc = out.num_cols_local();
    if (!nr || !nc || (!dm.size() && !da.size()))
        return;
    zmat row({mt, nr}), drow({mt, nr}), col({mt, nc}), dcol({mt, nc}), work({mt, nc});
    for (int j = 0; j < nr; ++j) {
        std::copy_n(m.at(memory_t::host, 0, out.irow(j)), mt, row.at(memory_t::host, 0, j));
        if (dm.size())
            std::copy_n(dm.at(memory_t::host, 0, out.irow(j)), mt, drow.at(memory_t::host, 0, j));
    }
    for (int j = 0; j < nc; ++j) {
        std::copy_n(m.at(memory_t::host, 0, out.icol(j)), mt, col.at(memory_t::host, 0, j));
        if (dm.size())
            std::copy_n(dm.at(memory_t::host, 0, out.icol(j)), mt, dcol.at(memory_t::host, 0, j));
    }
    auto blas = la::wrap(la::lib_t::blas);
    auto one = la::constant<std::complex<double>>::one(), zero = la::constant<std::complex<double>>::zero();
    auto right = [&](std::complex<double> const* op, zmat const& c, auto beta) {
        blas.gemm('N', 'N', mt, nc, mt, &one, op, mt, c.at(memory_t::host), c.ld(), &beta, work.at(memory_t::host),
                  work.ld());
    };
    auto left = [&](zmat const& r) {
        blas.gemm('C', 'N', nr, nc, mt, &one, r.at(memory_t::host), r.ld(), work.at(memory_t::host), work.ld(), &one,
                  out.at(memory_t::host), out.ld());
    };
    if (dm.size()) {
        right(a, col, zero);
        left(drow);
        right(a, dcol, zero);
    }
    if (da.size())
        right(da.at(memory_t::host), col, dm.size() ? one : zero);
    left(row);
}

// Variation of the spherical kinetic/potential integrals and of the nonspherical
// and discrete XC contractions in the local AW/LO basis, before matching to PW.
zmat
atom_hamiltonian_direction(Hamiltonian0<double> const& h, int ia, int s, mdarray<double, 3> const* dr,
                           std::vector<double> const* dvs, Periodic_function<double> const* dv,
                           lapw_xc_field_adjoint_t const* dxc)
{
    auto const& ctx  = h.ctx();
    auto const& atom = ctx.unit_cell().atom(ia);
    auto const& type = atom.type();
    auto const& rb   = h.lapw_basis().radial_basis(atom_index_t::global(ia));
    auto const& rf   = rb.radial_functions_;
    auto const& grid = type.radial_grid();
    auto const& pot  = h.potential();
    auto const& v    = pot.effective_potential().mt()[ia];
    auto const& xc   = pot.lapw_point_xc()->local[ia];
    auto w           = Spline<double>(grid).integration_weights();
    int mt           = type.mt_basis_size();
    zmat result({mt, mt});
    result.zero();
    #pragma omp parallel for schedule(dynamic)
    for (int j = 0; j < mt; ++j) {
        auto const& b = type.indexb(j);
        for (int i = 0; i <= j; ++i) {
            auto const& a = type.indexb(i);
            int li = a.am.l(), lj = b.am.l();
            auto& out = result(i, j);
            for (auto const& g : type.gaunt_coefs().gaunt_vector(a.lm, b.lm)) {
                auto lm        = g.lm3;
                double angular = 0.5 * (li * (li + 1) + lj * (lj + 1) - g.l3 * (g.l3 + 1));
                double sum{0};
                for (int ir = 0; ir < grid.num_points(); ++ir) {
                    double r2    = grid[ir] * grid[ir];
                    double rho   = lapw_radial_product(rf, nullptr, ir, a.idxrf, b.idxrf, 0);
                    double dprod = dr ? lapw_radial_product(rf, dr, ir, a.idxrf, b.idxrf, 0) : 0.;
                    double dgrad = dr ? lapw_radial_product(rf, dr, ir, a.idxrf, b.idxrf, 1) : 0.;
                    if (!lm) {
                        sum += w[ir] / y00 *
                               (0.5 * dgrad + (0.5 * li * (li + 1) + rb.spherical_potential_[ir] * r2) * dprod +
                                (dvs ? (*dvs)[ir] * r2 * rho : 0.));
                    }
                    if (lm < v.angular_domain_size()) {
                        double u = lm ? v(lm, ir) : 0.;
                        if (ctx.num_mag_dims())
                            u += (1 - 2 * s) * pot.effective_magnetic_field(0).mt()[ia](lm, ir);
                        sum += w[ir] * r2 * (u * dprod + (lm && dv ? dv->mt()[ia](lm, ir) * rho : 0.));
                    }
                    if (lm < xc[0][s].angular_domain_size()) {
                        sum += xc[0][s](lm, ir) * dprod + xc[1][s](lm, ir) * (dgrad + angular * dprod) / (2 * r2);
                        if (dxc) {
                            auto const& d = dxc->local[ia];
                            double grad   = lapw_radial_product(rf, nullptr, ir, a.idxrf, b.idxrf, 1);
                            sum += d[0][s](lm, ir) * rho + d[1][s](lm, ir) * (grad + angular * rho) / (2 * r2);
                        }
                    }
                }
                out += g.coef * sum;
            }
            result(j, i) = std::conj(out);
        }
    }
    return result;
}

} // namespace

LAPW_matrix_response::LAPW_matrix_response(Hamiltonian0<double> const& h, xc_geometry_direction_t const* geometry,
                                           std::vector<lapw_radial_basis_t::radial_response_t> const* radial,
                                           std::vector<std::vector<double>> const& dvs,
                                           Periodic_function<double> const* dv, lapw_xc_field_adjoint_t const* dxc)
    : h_(h)
    , geometry_(geometry)
    , radial_(radial)
{
    auto& ctx      = h.ctx();
    auto const& uc = ctx.unit_cell();
    int ns = ctx.num_spins(), ng = ctx.gvec().num_gvec(), nc = uc.num_atom_symmetry_classes();
    if (!ctx.full_potential() || !h.potential().lapw_point_xc() || ctx.valence_relativity() != relativity_t::none ||
        ctx.num_mag_dims() == 3 || ctx.cfg().control().use_second_variation() ||
        ctx.hubbard_constrained_calculation() ||
        (geometry && geometry->atoms.size() != static_cast<size_t>(uc.num_atoms())) ||
        (radial && radial->size() != static_cast<size_t>(nc)) ||
        (!dvs.empty() && dvs.size() != static_cast<size_t>(nc))) {
        RTE_THROW("Invalid scalar/collinear point-XC LAPW Hamiltonian direction");
    }
    for (int ia = 0; !dvs.empty() && ia < uc.num_atoms(); ++ia) {
        if (dvs[uc.atom(ia).symmetry_class().id()].size() != static_cast<size_t>(uc.atom(ia).type().num_mt_points()))
            RTE_THROW("Spherical potential direction does not match the radial grid");
    }
    strain_ = geometry ? lapw_strain(uc, *geometry) : r3::matrix<double>{};
    mask_   = geometry ? lapw_interstitial_mask_derivative(uc, ctx.gvec(), *geometry, strain_)
                       : std::vector<std::complex<double>>(ng);
    Smooth_periodic_function<double> mask(ctx.spfft<double>(), ctx.gvec_fft_sptr());
    for (int i = 0; i < ctx.gvec().count(); ++i)
        mask.f_pw_local(i) = mask_[ctx.gvec().offset() + i];
    mask.fft_transform(1);
    for (int s = 0; s < ns; ++s) {
        Smooth_periodic_function<double> val(ctx.spfft<double>(), ctx.gvec_fft_sptr());
        for (int ir = 0; ir < ctx.spfft<double>().local_slice_size(); ++ir) {
            double u = h.potential().effective_potential().rg().value(ir);
            if (ns == 2)
                u += (1 - 2 * s) * h.potential().effective_magnetic_field(0).rg().value(ir);
            val.value(ir) = mask.value(ir) * u + (dv ? ctx.theta(ir) * dv->rg().value(ir) : 0.);
        }
        val.fft_transform(-1);
        potential_.push_back(val.gather_f_pw());
        tau_.push_back(mask_);
        if (dxc) {
            auto v = dxc->rho[s].gather_f_pw(), t = dxc->tau[s].gather_f_pw();
            for (int ig = 0; ig < ng; ++ig) {
                potential_[s][ig] += v[ig];
                tau_[s][ig] += t[ig];
            }
        }
    }
    atom_.resize(uc.num_atoms());
    for (int ia = 0; ia < uc.num_atoms(); ++ia) {
        atom_index_t::global idx(ia);
        auto const& atom = uc.atom(ia);
        int mt = atom.type().mt_basis_size(), ic = atom.symmetry_class().id();
        int owner = uc.spl_num_atoms().location(idx).ib;
        for (int s = 0; s < ns; ++s) {
            if (uc.comm().rank() == owner) {
                atom_[ia].push_back(atom_hamiltonian_direction(h, ia, s, radial ? &(*radial)[ic].radial : nullptr,
                                                               dvs.empty() ? nullptr : &dvs[ic], dv, dxc));
            } else {
                atom_[ia].emplace_back(std::array<index_range, 2>{mt, mt});
            }
            uc.comm().bcast(atom_[ia][s].at(memory_t::host), mt * mt, owner);
        }
    }
}

void
LAPW_matrix_response::apply(K_point<double> const& kp, int spin, dist_matrix& dh, dist_matrix& ds) const
{
    auto const& ctx    = kp.ctx();
    auto const& uc     = ctx.unit_cell();
    auto const& basis  = h_.lapw_basis();
    auto geometry      = geometry_;
    auto radial        = radial_;
    auto const& strain = strain_;
    ds.zero();
    dh.zero();
    for (int j = 0; j < kp.num_gkvec_col(); ++j) {
        auto gj = kp.gkvec_col().gvec(gvec_index_t::local(j));
        auto qj = kp.gkvec_col().gkvec_cart(gvec_index_t::local(j));
        for (int i = 0; i < kp.num_gkvec_row(); ++i) {
            auto gi        = kp.gkvec_row().gvec(gvec_index_t::local(i));
            auto qi        = kp.gkvec_row().gkvec_cart(gvec_index_t::local(i));
            int ig         = ctx.gvec().index_g12(gi, gj);
            double kinetic = 0.5 * dot(qi, qj);
            double dk      = -0.5 * (dot(dot(transpose(strain), qi), qj) + dot(qi, dot(transpose(strain), qj)));
            ds(i, j)       = mask_[ig];
            dh(i, j) = potential_[spin][ig] + kinetic * tau_[spin][ig] + dk * (ctx.theta_pw(ig) + h_.vtau_pw(ig, spin));
        }
    }
    int lo = kp.num_gkvec();
    for (int ia = 0; ia < uc.num_atoms(); ++ia) {
        auto const& atom = uc.atom(ia);
        auto const& type = atom.type();
        auto const& rb   = basis.radial_basis(atom_index_t::global(ia));
        auto const* dr   = radial ? &(*radial)[atom.symmetry_class().id()] : nullptr;
        auto d           = geometry ? geometry->atoms[ia] : std::array<double, 3>{};
        r3::vector<double> dx{d[0], d[1], d[2]};
        auto m = lapw_atom_map(kp, atom, rb, lo, nullptr, nullptr, strain);
        zmat dm;
        if (dr || geometry)
            dm = lapw_atom_map(kp, atom, rb, lo, dr, geometry ? &dx : nullptr, strain);
        int mt = type.mt_basis_size(), naw = type.mt_aw_basis_size(), nrf = type.mt_radial_basis_size();
        zmat a({mt, mt}), da;
        matrix<double> dori;
        if (dr) {
            da = zmat({mt, mt});
            da.zero();
            dori = matrix<double>({nrf, nrf});
            dori.zero();
            auto const& grid = type.radial_grid();
            Spline<double> f(grid);
            bool simple = ctx.cfg().settings().simple_lapw_ri();
            for (int j = 0; j < nrf; ++j) {
                for (int i = 0; i < j; ++i) {
                    if (type.indexr(i).am.l() != type.indexr(j).am.l())
                        continue;
                    for (int ir = 0; ir < grid.num_points(); ++ir) {
                        auto v = dr->radial(ir, i, 0) * rb.radial_function(ir, j) +
                                 rb.radial_function(ir, i) * dr->radial(ir, j, 0);
                        f(ir)  = simple ? v * grid[ir] * grid[ir] : v;
                    }
                    dori(i, j) = dori(j, i) = f.interpolate().integrate(simple ? 0 : 2);
                }
            }
        }
        a.zero();
        for (int j = 0; j < mt; ++j) {
            auto const& b = type.indexb(j);
            for (int i = 0; i < mt; ++i) {
                auto const& c = type.indexb(i);
                if (b.lm != c.lm)
                    continue;
                bool aw = i < naw && j < naw;
                a(i, j) = aw ? (i == j) : rb.o_radial_integral(c.am.l(), c.order, b.order);
                if (dr && !aw)
                    da(i, j) = dori(c.idxrf, b.idxrf);
            }
        }
        add_projected(m, dm, a.at(memory_t::host), da, ds);
        add_projected(m, dm, h_.hmt(ia).at(memory_t::host, 0, 0, spin), atom_[ia][spin], dh);
        lo += type.mt_lo_basis_size();
    }
}

} // namespace sirius
