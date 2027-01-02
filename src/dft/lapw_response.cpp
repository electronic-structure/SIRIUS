/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "lapw_response.hpp"
#include <fmt/format.h>
#include "mixer/anderson_stable_mixer.hpp"
#include "lapw/valence_map.hpp"

namespace sirius {

LAPW_response::LAPW_response(Hamiltonian0<double> const& h, K_point_set& ks)
    : h_(h)
    , ks_(ks)
    , spectrum_(h, ks)
    , occupied_(spectrum_.density_matrices())
{
    if (!h.potential().lapw_point_xc())
        RTE_THROW("LAPW orbital response requires external point XC");
}

LAPW_response::result_t
LAPW_response::potential_response(Periodic_function<double> const& dv, lapw_xc_field_adjoint_t const& dxc,
                                  xc_geometry_direction_t const* geometry) const
{
    auto& ctx         = ks_.ctx();
    auto const& uc    = ctx.unit_cell();
    auto const& basis = h_.lapw_basis();
    auto const& xc    = h_.potential().lapw_point_xc()->core;
    auto const& split = uc.spl_num_atom_symmetry_classes();
    int nc            = uc.num_atom_symmetry_classes();
    std::vector<lapw_radial_basis_t::radial_response_t> dr;
    std::vector<std::vector<double>> dvs(nc);
    std::vector<std::array<std::vector<double>, 2>> core(nc);
    double core_energy{0};
    for (int ic = 0; ic < nc; ++ic) {
        auto const& cls = uc.atom_symmetry_class(ic);
        int ia = cls.atom_id(0), nr = cls.atom_type().num_mt_points();
        dvs[ic].resize(nr);
        // Poisson distributes spheres by atom, the radial solver by symmetry class.
        int owner = uc.spl_num_atoms().location(atom_index_t::global(ia)).ib;
        if (ctx.comm().rank() == owner) {
            for (int ir = 0; ir < nr; ++ir)
                dvs[ic][ir] = y00 * dv.mt()[ia](0, ir);
        }
        ctx.comm().bcast(dvs[ic].data(), nr, owner);
        dr.emplace_back(cls.atom_type());
        for (auto& f : core[ic])
            f.resize(nr);
    }
    ctx.comm().collective_call([&] {
        for (auto it : split) {
            int ic          = it.i;
            auto const& cls = uc.atom_symmetry_class(ic);
            auto const& rb  = basis.radial_basis(atom_index_t::global(cls.atom_id(0)));
            if (!rb.point_core_)
                RTE_THROW("Missing external-XC LAPW core on its symmetry-class owner");
            std::array<std::vector<double>, 2> x, dx;
            for (int q = 0; q < 2; ++q) {
                int nr = dvs[ic].size();
                x[q].resize(nr);
                dx[q].resize(nr);
                for (int j = 0; j < cls.num_atoms(); ++j) {
                    int ia = cls.atom_id(j);
                    for (int ir = 0; ir < nr; ++ir) {
                        x[q][ir] += xc[ia][q][ir] / cls.num_atoms();
                        dx[q][ir] += dxc.core.at(ia)[q].at(ir) / cls.num_atoms();
                    }
                }
            }
            auto const& c = *rb.point_core_;
            auto dc       = c.orbital_response(cls.atom_type(), rb.spherical_potential_, x, dvs[ic], dx);
            dr[ic]        = rb.potential_response(dvs[ic], dc);
            for (auto const& [l, shells] : dc) {
                for (size_t j = 0; j < shells.size(); ++j) {
                    double occ = c.occupations.at(l).at(j);
                    core_energy += cls.num_atoms() * occ * shells[j].energy;
                    for (size_t ir = 0; ir < dvs[ic].size(); ++ir) {
                        core[ic][0][ir] += occ * shells[j].rho[ir];
                        core[ic][1][ir] += occ * shells[j].tau[ir];
                    }
                }
            }
        }
    });
    ctx.comm().allreduce(&core_energy, 1);
    for (int ic = 0; ic < nc; ++ic) {
        int owner = split.location(atom_symmetry_class_index_t::global(ic)).ib;
        ctx.comm().bcast(dr[ic].radial.at(memory_t::host), dr[ic].radial.size(), owner);
        ctx.comm().bcast(dr[ic].surface.at(memory_t::host), dr[ic].surface.size(), owner);
        for (auto& f : core[ic])
            ctx.comm().bcast(f.data(), f.size(), owner);
    }
    LAPW_matrix_response matrices(h_, geometry, &dr, dvs, &dv, &dxc);
    auto bands  = spectrum_.apply([&](auto const& kp, int s, auto& dh, auto& ds) { matrices.apply(kp, s, dh, ds); });
    auto fields = lapw_valence_fields(ks_, basis, bands.density);
    auto moving = lapw_valence_fields(ks_, basis, occupied_, geometry, &dr);
    for (int s = 0; s < ctx.num_spins(); ++s) {
        axpy(1., moving.rho.component(s), fields.rho.component(s));
        axpy(1., moving.tau.component(s), fields.tau.component(s));
    }
    // Closed core shells contribute to the total fields, not the magnetization.
    for (auto it : uc.spl_num_atoms()) {
        auto const& atom = uc.atom(it.i);
        int ic           = atom.symmetry_class().id();
        for (int ir = 0; ir < atom.num_mt_points(); ++ir) {
            fields.rho.scalar().mt()[it.i](0, ir) += core[ic][0][ir] / y00;
            fields.tau.scalar().mt()[it.i](0, ir) += core[ic][1][ir] / y00;
        }
    }
    fields.rho.scalar().mt().sync(uc.spl_num_atoms());
    fields.tau.scalar().mt().sync(uc.spl_num_atoms());
    return {std::move(fields.rho), std::move(fields.tau), bands.band_energy, core_energy, bands.entropy};
}

LAPW_response::result_t
LAPW_response::solve(Density const& density, result_t const& rhs, double tolerance, int max_iterations) const
{
    auto& ctx      = ks_.ctx();
    auto const& uc = ctx.unit_cell();
    if (!(tolerance > 0) || !std::isfinite(tolerance) || max_iterations < 1 || &density.ctx() != &ctx ||
        &rhs.rho.ctx() != &ctx || &rhs.tau.ctx() != &ctx)
        RTE_THROW("Invalid LAPW response solver inputs");
    using vec = std::vector<double>;
    // Mix owned MT samples and the actual real-space FFT slabs. Rebuild the reciprocal
    // coefficients from the mixed samples before passing them to Poisson and XC.
    auto visit = [&](auto& rho, auto& tau, auto op) {
        for (int s = 0; s < ctx.num_spins(); ++s)
            for (int part = 0; part < 2; ++part) {
                auto& field = part ? tau.component(s) : rho.component(s);
                op(field.rg().values(), 2 * s + part, true);
                for (auto it : uc.spl_num_atoms())
                    op(field.mt()[it.i], 2 * s + part, false);
            }
    };
    auto pack = [&](auto const& f) {
        vec data;
        visit(f.rho, f.tau, [&](auto const& block, int, bool) {
            if (block.size())
                data.insert(data.end(), block.at(memory_t::host), block.at(memory_t::host) + block.size());
        });
        return data;
    };
    Field4D xr(ctx, lmax_t(ctx.lmax_rho())), xt(ctx, lmax_t(ctx.lmax_rho()));
    auto b = pack(rhs), x = b;
    std::array<size_t, 4> end{}, fft_end{};
    size_t off{0};
    visit(xr, xt, [&](auto const& block, int slot, bool fft) {
        off += block.size();
        end[slot] = off;
        if (fft)
            fft_end[slot] = off;
    });
    int nslots        = 2 * ctx.num_spins();
    double fft_weight = double(ctx.comm_fft().size()) / ctx.comm().size();
    mixer::FunctionProperties<vec> operations(
            [&](vec const& a, vec const& b) {
                double sum{0};
                size_t i{0};
                for (int s = 0; s < nslots; ++s) {
                    for (; i < fft_end[s]; ++i)
                        sum += fft_weight * a[i] * b[i];
                    for (; i < end[s]; ++i)
                        sum += a[i] * b[i];
                }
                ctx.comm().allreduce(&sum, 1);
                return sum;
            },
            [](double w, vec& a) {
                for (auto& x : a)
                    x *= w;
            },
            [](vec const& a, vec& b) { b = a; },
            [](double w, vec const& a, vec& b) {
                for (size_t i = 0; i < a.size(); ++i)
                    b[i] += w * a[i];
            },
            [](double c, double s, vec& a, vec& b) {
                for (size_t i = 0; i < a.size(); ++i) {
                    double u = a[i], v = b[i];
                    a[i] = c * u + s * v;
                    b[i] = c * v - s * u;
                }
            });
    mixer::Anderson_stable<vec> mixer(8, 0.5);
    mixer.initialize_function<0>(operations, x, x.size());
    double residual{0};
    for (int it = 1; it <= max_iterations; ++it) {
        off = 0;
        visit(xr, xt, [&](auto& block, int, bool) {
            if (block.size())
                std::copy_n(x.data() + off, block.size(), block.at(memory_t::host));
            off += block.size();
        });
        for (auto* f : {&xr, &xt}) {
            f->fft_transform(-1);
            for (int s = 0; s < ctx.num_spins(); ++s)
                f->component(s).mt().sync(uc.spl_num_atoms());
        }
        auto dv = h_.potential().hartree_response(xr.scalar());
        auto xc = h_.potential().lapw_xc_response(density, &xr, &xt);
        auto y  = potential_response(*dv, xc);
        for (int s = 0; s < ctx.num_spins(); ++s) {
            axpy(1., rhs.rho.component(s), y.rho.component(s));
            axpy(1., rhs.tau.component(s), y.tau.component(s));
        }
        auto next = pack(y);
        std::array<double, 8> norms{};
        size_t i{0};
        for (int s = 0; s < nslots; ++s) {
            for (; i < end[s]; ++i) {
                double diff = std::abs(next[i] - x[i]);
                norms[2 * s] =
                        std::isfinite(diff) ? std::max(norms[2 * s], diff) : std::numeric_limits<double>::infinity();
                norms[2 * s + 1] = std::max({norms[2 * s + 1], std::abs(next[i]), std::abs(x[i]), std::abs(b[i])});
            }
        }
        ctx.comm().allreduce<double, mpi::op_t::max>(norms.data(), 2 * nslots);
        residual = 0.;
        for (int s = 0; s < nslots; ++s) {
            if (!std::isfinite(norms[2 * s]) || !std::isfinite(norms[2 * s + 1]))
                RTE_THROW("Nonfinite LAPW response residual");
            residual = std::max(residual, norms[2 * s] / std::max(norms[2 * s + 1], 1e-12));
        }
        if (residual <= tolerance) {
            y.band_energy += rhs.band_energy;
            y.core_energy += rhs.core_energy;
            y.entropy += rhs.entropy;
            y.iterations = it;
            y.residual   = residual;
            return y;
        }
        mixer.set_input<0>(next);
        mixer.mix(0);
        mixer.get_output<0>(x);
    }
    throw std::runtime_error(fmt::format("LAPW SCF response did not converge. Relative residual: {}", residual));
}

LAPW_response::result_t
LAPW_response::geometry_response(Density const& density, xc_geometry_direction_t const& direction, double tolerance,
                                 int max_iterations) const
{
    auto dv  = h_.potential().hartree_geometry_response(density.rho(), direction);
    auto xc  = h_.potential().lapw_xc_response(density, nullptr, nullptr, &direction);
    auto rhs = potential_response(*dv, xc, &direction);
    return solve(density, rhs, tolerance, max_iterations);
}

double
LAPW_response::free_energy_derivative(Density const& density, xc_geometry_direction_t const& direction,
                                      result_t const& response, xc_geometry_derivatives_t const& explicit_xc) const
{
    auto& ctx      = ks_.ctx();
    auto const& uc = ctx.unit_cell();
    auto& p        = h_.potential();
    if (direction.atoms.size() != static_cast<size_t>(uc.num_atoms()) ||
        explicit_xc.atoms.size() != direction.atoms.size() || &density.ctx() != &ctx || &response.rho.ctx() != &ctx ||
        &response.tau.ctx() != &ctx)
        RTE_THROW("Mismatched fields or atom displacements in the LAPW free-energy response");
    auto strain  = lapw_strain(uc, direction);
    double trace = strain(0, 0) + strain(1, 1) + strain(2, 2);
    auto mask    = lapw_interstitial_mask_derivative(uc, ctx.gvec(), direction, strain);
    Smooth_periodic_function<double> measure(ctx.spfft<double>(), ctx.gvec_fft_sptr());
    for (int i = 0; i < ctx.gvec().count(); ++i)
        measure.f_pw_local(i) = mask[ctx.gvec().offset() + i];
    measure.fft_transform(1);
    auto dv     = p.hartree_response(response.rho.scalar());
    auto moving = p.hartree_geometry_response(density.rho(), direction);
    axpy(1., *moving, *dv);
    auto const& vh = p.hartree_potential();
    double dha     = inner(response.rho.scalar(), vh) + inner(density.rho(), *dv) +
                     inner(density.rho().rg(), vh.rg(), [&](int i) { return measure.value(i) + trace * ctx.theta(i); });
    double dnuc{0};
    for (auto it : uc.spl_num_atoms())
        dnuc -= 0.5 * uc.atom(it.i).zn() * y00 * dv->mt()[it.i](0, 0);
    ctx.comm().allreduce(&dnuc, 1);

    // In E_xc - <u,v_xc> the field variation cancels. Differentiate the
    // covectors and the Fourier volume normalization, and add explicit grid motion.
    auto dxc         = p.lapw_xc_response(density, &response.rho, &response.tau, &direction);
    auto const& base = *p.lapw_point_xc();
    for (int s = 0; s < ctx.num_spins(); ++s)
        for (int i = 0; i < ctx.gvec().count(); ++i) {
            dxc.rho[s].f_pw_local(i) += trace * base.rho[s].f_pw_local(i);
            dxc.tau[s].f_pw_local(i) += trace * base.tau[s].f_pw_local(i);
        }
    auto dc = p.lapw_xc_contractions(density, &dxc);
    double exc{0};
    for (int ia = 0; ia < uc.num_atoms(); ++ia)
        for (int k = 0; k < 3; ++k)
            exc += explicit_xc.atoms[ia][k] * direction.atoms[ia][k];
    for (int k = 0; k < 9; ++k)
        exc += explicit_xc.lattice[k] * direction.lattice[k];
    double result = response.band_energy + response.core_energy + response.entropy - 0.5 * dha + dnuc + exc - dc.rho -
                    dc.magnetic - dc.tau;
    if (!std::isfinite(result))
        RTE_THROW("Nonfinite LAPW free-energy derivative");
    return result;
}

} // namespace sirius
