/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "lapw_valence_fields.hpp"
#include "lapw/valence_map.hpp"
#include "lapw/kinetic_density.hpp"

namespace sirius {
namespace {

using zmat        = mdarray<std::complex<double>, 2>;
using spin_matrix = mdarray<std::complex<double>, 3>;

// The atom density matrix uses conjugate(c_i) c_j, i.e. the transpose of M P M^H.
void
add_atom_matrix(zmat const& m, zmat const& dm, spin_matrix const& p, double weight, spin_matrix& out)
{
    int mt = m.size(0), n = m.size(1), ns = p.size(2);
    zmat work({mt, n}), local({mt, mt});
    auto one = la::constant<std::complex<double>>::one(), zero = la::constant<std::complex<double>>::zero();
    auto const& right = dm.size() ? dm : m;
    for (int s = 0; s < ns; ++s) {
        la::wrap(la::lib_t::blas)
                .gemm('N', 'N', mt, n, n, &one, m.at(memory_t::host), m.ld(), p.at(memory_t::host, 0, 0, s), p.ld(),
                      &zero, work.at(memory_t::host), work.ld());
        la::wrap(la::lib_t::blas)
                .gemm('N', 'C', mt, mt, n, &one, work.at(memory_t::host), work.ld(), right.at(memory_t::host),
                      right.ld(), &zero, local.at(memory_t::host), local.ld());
        for (int j = 0; j < mt; ++j) {
            for (int i = 0; i < mt; ++i) {
                out(i, j, s) += weight * (dm.size() ? local(j, i) + std::conj(local(i, j)) : local(j, i));
            }
        }
    }
}

// Contract the radial products and the radial and angular parts of grad(phi_i)^* grad(phi_j).
void
add_atom_fields(Atom const& atom, int ia, mdarray<double, 3> const& rf, mdarray<double, 3> const* dr,
                spin_matrix const& dm, lapw_valence_fields_t& fields)
{
    auto const& type = atom.type();
    auto const& grid = type.radial_grid();
    int ns = dm.size(2), n = type.mt_basis_size();
    for (int j = 0; j < n; ++j) {
        auto const& b = type.indexb()[j];
        for (int i = 0; i <= j; ++i) {
            auto const& a = type.indexb()[i];
            int l1 = a.am.l(), l2 = b.am.l();
            for (auto const& g : type.gaunt_coefs().gaunt_vector(a.lm, b.lm)) {
                if (g.lm3 >= fields.rho.scalar().mt()[ia].angular_domain_size()) {
                    continue;
                }
                double angular = 0.5 * (l1 * (l1 + 1) + l2 * (l2 + 1) - g.l3 * (g.l3 + 1));
                double up      = (i == j ? 1 : 2) * std::real(dm(i, j, 0) * g.coef);
                double dn      = ns == 2 ? (i == j ? 1 : 2) * std::real(dm(i, j, 1) * g.coef) : 0;
                for (int ir = 0; ir < grid.num_points(); ++ir) {
                    double rho = lapw_radial_product(rf, dr, ir, a.idxrf, b.idxrf, 0);
                    double tau = (lapw_radial_product(rf, dr, ir, a.idxrf, b.idxrf, 1) + angular * rho) /
                                 (2 * grid[ir] * grid[ir]);
                    fields.rho.scalar().mt()[ia](g.lm3, ir) += (up + dn) * rho;
                    fields.tau.scalar().mt()[ia](g.lm3, ir) += (up + dn) * tau;
                    if (ns == 2) {
                        fields.rho.vector(0).mt()[ia](g.lm3, ir) += (up - dn) * rho;
                        fields.tau.vector(0).mt()[ia](g.lm3, ir) += (up - dn) * tau;
                    }
                }
            }
        }
    }
}

} // namespace

lapw_valence_fields_t
lapw_valence_fields(K_point_set& ks__, LAPW_radial_basis const& basis__, std::vector<spin_matrix> const& p__,
                    xc_geometry_direction_t const* geometry__,
                    std::vector<lapw_radial_basis_t::radial_response_t> const* radial__)
{
    auto& ctx      = ks__.ctx();
    auto const& uc = ctx.unit_cell();
    int ns = ctx.num_spins(), na = uc.num_atoms(), ng = ctx.gvec_coarse().num_gvec();
    bool tangent = geometry__ || radial__;
    int invalid  = !ctx.full_potential() || ctx.num_mag_dims() == 3 || ctx.gvec_coarse().reduced() ||
                   p__.size() != static_cast<size_t>(ks__.spl_num_kpoints().local_size()) ||
                   (geometry__ && geometry__->atoms.size() != static_cast<size_t>(na)) ||
                   (radial__ && radial__->size() != static_cast<size_t>(uc.num_atom_symmetry_classes()));
    size_t ik{0};
    for (auto it : ks__.spl_num_kpoints()) {
        auto n = static_cast<size_t>(ks__.get<double>(it.i)->gklo_basis_size());
        invalid |= ik >= p__.size() || p__[ik].size(0) != n || p__[ik].size(1) != n ||
                   p__[ik].size(2) != static_cast<size_t>(ns);
        ++ik;
    }
    ctx.comm().allreduce<int, mpi::op_t::max>(&invalid, 1);
    if (invalid) {
        RTE_THROW("Invalid scalar/collinear LAPW valence field inputs");
    }
    auto strain  = geometry__ ? lapw_strain(uc, *geometry__) : r3::matrix<double>{};
    double trace = strain(0, 0) + strain(1, 1) + strain(2, 2);
    spin_matrix fg({ng, ns, 2});
    fg.zero();
    std::vector<spin_matrix> local, local_radial;
    for (int ia = 0; ia < na; ++ia) {
        int mt = uc.atom(ia).type().mt_basis_size();
        std::array<index_range, 3> shape{mt, mt, ns};
        local.emplace_back(shape).zero();
        if (radial__) {
            local_radial.emplace_back(shape).zero();
        }
    }
    ik = 0;
    for (auto it : ks__.spl_num_kpoints()) {
        auto const& kp = *ks__.get<double>(it.i);
        auto const& p  = p__[ik++];
        auto const& gv = kp.gkvec();
        for (int i = 0; (!tangent || geometry__) && i < gv.count(); ++i) {
            int row = gv.offset() + i;
            auto gi = gv.gvec(gvec_index_t::local(i));
            auto qi = gv.gkvec_cart(gvec_index_t::local(i));
            for (int j = 0; j < gv.num_gvec(); ++j) {
                int ig = ctx.gvec_coarse().index_by_gvec(gi - gv.gvec(gvec_index_t::global(j)));
                if (ig < 0) {
                    invalid = 1;
                    continue;
                }
                auto qj         = gv.gkvec_cart(gvec_index_t::global(j));
                double kinetic  = 0.5 * dot(qi, qj);
                double dkinetic = -0.5 * (dot(dot(transpose(strain), qi), qj) + dot(qi, dot(transpose(strain), qj)));
                for (int s = 0; s < ns; ++s) {
                    auto v = kp.weight() / uc.omega() * p(row, j, s);
                    fg(ig, s, 0) += (tangent ? -trace : 1.0) * v;
                    fg(ig, s, 1) += (tangent ? dkinetic - trace * kinetic : kinetic) * v;
                }
            }
        }
        int lo = gv.num_gvec();
        for (int ia = 0; ia < na; ++ia) {
            auto const& atom = uc.atom(ia);
            auto const& rb   = basis__.radial_basis(atom_index_t::global(ia));
            auto m           = lapw_atom_map(kp, atom, rb, lo, nullptr, nullptr, strain);
            zmat dm;
            if (tangent) {
                auto xyz = geometry__ ? geometry__->atoms[ia] : std::array<double, 3>{};
                r3::vector<double> dx{xyz[0], xyz[1], xyz[2]};
                dm = lapw_atom_map(kp, atom, rb, lo, radial__ ? &(*radial__)[atom.symmetry_class().id()] : nullptr,
                                   geometry__ ? &dx : nullptr, strain);
            }
            if (ia % kp.comm().size() == kp.comm().rank()) {
                add_atom_matrix(m, dm, p, kp.weight(), local[ia]);
                if (radial__) {
                    add_atom_matrix(m, {}, p, kp.weight(), local_radial[ia]);
                }
            }
            lo += atom.type().mt_lo_basis_size();
        }
    }
    ctx.comm().allreduce<int, mpi::op_t::max>(&invalid, 1);
    if (invalid) {
        RTE_THROW("Plane-wave products outside the LAPW density grid");
    }
    lapw_valence_fields_t out{Field4D(ctx, lmax_t(ctx.lmax_rho())), Field4D(ctx, lmax_t(ctx.lmax_rho()))};
    out.rho.zero();
    out.tau.zero();
    ctx.comm().allreduce(fg.at(memory_t::host), fg.size());
    for (int q = 0; q < 2; ++q) {
        auto& f = q ? out.tau : out.rho;
        for (int i = 0; i < ctx.gvec_coarse().count(); ++i) {
            int ig = ctx.gvec_coarse().offset() + i, fine = ctx.gvec().gvec_base_mapping(i);
            auto up = fg(ig, 0, q), dn = ns == 2 ? fg(ig, 1, q) : std::complex<double>{};
            f.scalar().rg().f_pw_local(fine) = up + dn;
            if (ns == 2) {
                f.vector(0).rg().f_pw_local(fine) = up - dn;
            }
        }
        f.fft_transform(1);
    }
    for (int ia = 0; ia < na; ++ia) {
        ctx.comm().allreduce(local[ia].at(memory_t::host), local[ia].size());
        if (radial__) {
            ctx.comm().allreduce(local_radial[ia].at(memory_t::host), local_radial[ia].size());
        }
    }
    for (auto it : uc.spl_num_atoms()) {
        auto const& atom = uc.atom(it.i);
        auto const& rf   = basis__.radial_basis(it.i).radial_functions_;
        add_atom_fields(atom, it.i, rf, nullptr, local[it.i], out);
        if (radial__) {
            add_atom_fields(atom, it.i, rf, &(*radial__)[atom.symmetry_class().id()].radial, local_radial[it.i], out);
        }
    }
    for (int s = 0; s < ns; ++s) {
        out.rho.component(s).mt().sync(uc.spl_num_atoms());
        out.tau.component(s).mt().sync(uc.spl_num_atoms());
    }
    return out;
}

} // namespace sirius
