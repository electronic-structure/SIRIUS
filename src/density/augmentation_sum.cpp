/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file augmentation_sum.cpp
 *
 *  \brief Sums with the augmentation charges Q(G) on the host without the matrix Q(G).
 */

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

#include "augmentation_sum.hpp"
#include "core/omp.hpp"
#include "core/packed_index.hpp"
#include "core/sf/specfunc.hpp"
#include "core/sht/gaunt.hpp"

namespace sirius {

template <bool jl_deriv>
std::vector<mdarray<double, 2>>
Augmentation_sum::radial_values(Radial_integrals_aug<jl_deriv> const& ri__) const
{
    int ns = num_shells();
    std::vector<mdarray<double, 2>> q(lmax_ + 1);
    for (int l = 0; l <= lmax_; l++) {
        q[l] = mdarray<double, 2>({std::max<int>(1, rf_pairs_[l].size()), std::max(1, ns)});
    }
    #pragma omp parallel for
    for (int s = 0; s < ns; s++) {
        auto v = ri__.values(atom_type_.id(), gvec_.gvec_shell_len_local(s));
        for (int l = 0; l <= lmax_; l++) {
            for (int i = 0; i < static_cast<int>(rf_pairs_[l].size()); i++) {
                q[l](i, s) = v(rf_pairs_[l][i], l);
            }
        }
    }
    return q;
}

Augmentation_sum::Augmentation_sum(Atom_type const& atom_type__, fft::Gvec const& gvec__,
                                   Radial_integrals_aug<false> const& ri__)
    : atom_type_(atom_type__)
    , gvec_(gvec__)
{
    int lmax_beta = atom_type_.indexr().lmax();
    lmax_         = 2 * lmax_beta;
    lmmax_        = sf::lmmax(lmax_);

    lm_begin_ = std::vector<int>(lmax_ + 1);
    int n{0};
    for (int parity : {0, 1}) {
        if (parity == 1) {
            num_even_ = n;
        }
        for (int l = parity; l <= lmax_; l += 2) {
            lm_begin_[l] = n;
            n += 2 * l + 1;
        }
    }

    /* list of Gaunt coefficients */
    auto& gaunt = gaunt_coefficients_rrr(lmax_beta);
    rf_pairs_.resize(lmax_ + 1);
    for (int xi2 = 0; xi2 < atom_type_.mt_basis_size(); xi2++) {
        for (int xi1 = 0; xi1 <= xi2; xi1++) {
            auto& b1 = atom_type_.indexb(xi1);
            auto& b2 = atom_type_.indexb(xi2);
            int p    = packed_index(b1.idxrf, b2.idxrf);
            for (auto& g : gaunt.gaunt_vector(b2.lm, b1.lm)) {
                auto& pairs = rf_pairs_[g.l3];
                auto it     = std::find(pairs.begin(), pairs.end(), p);
                int irf     = static_cast<int>(it - pairs.begin());
                if (it == pairs.end()) {
                    pairs.push_back(p);
                }
                terms_.push_back({packed_index(xi1, xi2), g.l3, g.lm3 - g.l3 * g.l3, irf, g.coef});
            }
            weight_.push_back(xi1 == xi2 ? 1.0 : 2.0);
        }
    }

    /* order G-vectors by shells */
    int ngv = gvec_.count();
    all_.shell_begin.assign(gvec_.num_gvec_shells_local() + 1, 0);
    for (int ig = 0; ig < ngv; ig++) {
        all_.shell_begin[gvec_.gvec_shell_idx_local(ig) + 1]++;
    }
    std::partial_sum(all_.shell_begin.begin(), all_.shell_begin.end(), all_.shell_begin.begin());
    all_.order.resize(ngv);
    auto pos = all_.shell_begin;
    for (int ig = 0; ig < ngv; ig++) {
        all_.order[pos[gvec_.gvec_shell_idx_local(ig)]++] = ig;
    }

    auto const& tp = gvec_.gvec_tp();
    all_.rlm       = mdarray<double, 2>({lmmax_, std::max(1, ngv)});
    #pragma omp parallel
    {
        std::vector<double> rlm(lmmax_);
        #pragma omp for
        for (int j = 0; j < ngv; j++) {
            int ig = all_.order[j];
            sf::spherical_harmonics(lmax_, tp(ig, 0), tp(ig, 1), rlm.data());
            for (int l = 0; l <= lmax_; l++) {
                /* (-i)^l is 1, -i, -1, i, 1, ... */
                double sign = ((l + 1) / 2) % 2 ? -1.0 : 1.0;
                for (int m = 0; m < 2 * l + 1; m++) {
                    all_.rlm(lm_begin_[l] + m, j) = sign * rlm[l * l + m];
                }
            }
        }
    }

    q_ = radial_values(ri__);
}

std::vector<mdarray<double, 2>>
Augmentation_sum::contract(mdarray<double, 3> const& dm__) const
{
    int na = static_cast<int>(dm__.size(1));
    int nv = static_cast<int>(dm__.size(2));

    std::vector<mdarray<double, 2>> c(lmax_ + 1);
    for (int l = 0; l <= lmax_; l++) {
        c[l] = mdarray<double, 2>({(2 * l + 1) * na * nv, std::max<int>(1, rf_pairs_[l].size())});
        c[l].zero();
    }
    for (int iv = 0; iv < nv; iv++) {
        for (int ia = 0; ia < na; ia++) {
            for (auto& t : terms_) {
                c[t.l](t.m + (2 * t.l + 1) * (ia + na * iv), t.irf) += t.c * weight_[t.xi12] * dm__(t.xi12, ia, iv);
            }
        }
    }
    return c;
}

void
Augmentation_sum::contract_radial(std::vector<mdarray<double, 2>> const& c__,
                                  std::vector<mdarray<double, 2>> const& q__, int n__, int s0__, int ns__,
                                  mdarray<double, 3>& f__) const
{
    mdarray<double, 2> tmp({(2 * lmax_ + 1) * n__, ns__});
    for (int l = 0; l <= lmax_; l++) {
        int nrf = static_cast<int>(rf_pairs_[l].size());
        int nm  = 2 * l + 1;
        if (nrf) {
            la::wrap(la::lib_t::blas)
                    .gemm('N', 'N', nm * n__, ns__, nrf, &la::constant<double>::one(), c__[l].at(memory_t::host),
                          c__[l].ld(), q__[l].at(memory_t::host, 0, s0__), q__[l].ld(), &la::constant<double>::zero(),
                          tmp.at(memory_t::host), tmp.ld());
        }
        for (int s = 0; s < ns__; s++) {
            for (int j = 0; j < n__; j++) {
                for (int m = 0; m < nm; m++) {
                    f__(lm_begin_[l] + m, j, s) = nrf ? tmp(m + nm * j, s) : 0.0;
                }
            }
        }
    }
}

std::vector<std::complex<double>>
Augmentation_sum::values(int igloc__) const
{
    int s = gvec_.gvec_shell_idx_local(igloc__);
    int j = static_cast<int>(
            std::find(all_.order.begin() + all_.shell_begin[s], all_.order.begin() + all_.shell_begin[s + 1], igloc__) -
            all_.order.begin());
    std::vector<std::complex<double>> result(weight_.size(), 0);
    for (auto& t : terms_) {
        double x = fourpi / gvec_.omega() * t.c * all_.rlm(lm_begin_[t.l] + t.m, j) * q_[t.l](t.irf, s);
        result[t.xi12] += (t.l % 2) ? std::complex<double>(0, x) : std::complex<double>(x, 0);
    }
    return result;
}

void
Augmentation_sum::set_stars(Symmetry_pw_table const& table__, Crystal_symmetry const& sym__,
                            std::vector<std::vector<mdarray<double, 2>>> const& rotm__)
{
    /* position of G-vectors in the order of shells */
    std::vector<char> is_first(gvec_.count(), 0);
    for (int ig : table__.star_gvec()) {
        is_first[ig] = 1;
    }
    int const ns = num_shells();
    stars_.order = std::vector<int>();
    stars_.rlm   = mdarray<double, 2>({lmmax_, table__.num_stars()});
    stars_.shell_begin.assign(ns + 1, 0);
    for (int s = 0; s < ns; s++) {
        for (int j = all_.shell_begin[s]; j < all_.shell_begin[s + 1]; j++) {
            if (is_first[all_.order[j]]) {
                std::copy(&all_.rlm(0, j), &all_.rlm(0, j) + lmmax_, &stars_.rlm(0, stars_.order.size()));
                stars_.order.push_back(all_.order[j]);
            }
        }
        stars_.shell_begin[s + 1] = static_cast<int>(stars_.order.size());
    }

    int const na = atom_type_.num_atoms();
    std::vector<int> index(sym__.num_atoms(), -1);
    for (int i = 0; i < na; i++) {
        index[atom_type_.atom_id(i)] = i;
    }
    for (int iv : {0, 1}) {
        sym_terms_[iv] = std::vector<std::vector<sym_term_t>>(lmax_ + 1);
        for (int l = 0; l <= lmax_; l++) {
            int const nm = 2 * l + 1;
            for (int i = 0; i < na; i++) {
                /* matrices of all operations that move the atom i to the atom j */
                std::map<int, std::vector<double>> sum;
                for (int isym = 0; isym < sym__.size(); isym++) {
                    int const j = index[sym__[isym].spg_op.sym_atom[atom_type_.atom_id(i)]];
                    double w    = 1.0 / sym__.size();
                    if (iv == 1) {
                        w *= sym__[isym].spin_rotation(2, 2);
                    }
                    auto& a = sum[j];
                    a.resize(nm * nm, 0);
                    for (int m2 = 0; m2 < nm; m2++) {
                        for (int m1 = 0; m1 < nm; m1++) {
                            a[m1 + nm * m2] += w * rotm__[isym][l](m1, m2);
                        }
                    }
                }
                for (auto& e : sum) {
                    for (int m2 = 0; m2 < nm; m2++) {
                        for (int m1 = 0; m1 < nm; m1++) {
                            double const w = e.second[m1 + nm * m2];
                            /* most elements are zero at an atom with a high symmetry */
                            if (std::abs(w) > 1e-15) {
                                sym_terms_[iv][l].push_back({m1 + nm * e.first, m2 + nm * i, w});
                            }
                        }
                    }
                }
            }
        }
    }
}

void
Augmentation_sum::sum_projectors(mdarray<double, 3> const& dm__,
                                 std::function<void(int, int const*, std::complex<double> const*)> const& f__,
                                 bool stars__) const
{
    auto const& g = stars__ ? stars_ : all_;
    int n    = static_cast<int>(dm__.size(1) * dm__.size(2));
    auto c   = contract(dm__);
    int ns   = num_shells();
    double w = fourpi / gvec_.omega();

    #pragma omp parallel
    {
        mdarray<double, 3> f({lmmax_, n, block_size_});
        std::vector<std::complex<double>> sum;
        #pragma omp for schedule(static)
        for (int s0 = 0; s0 < ns; s0 += block_size_) {
            int nsb = std::min(block_size_, ns - s0);
            int ig0 = g.shell_begin[s0];
            int ngb = g.shell_begin[s0 + nsb] - ig0;
            sum.resize(static_cast<size_t>(n) * ngb);
            contract_radial(c, q_, n, s0, nsb, f);
            for (int s = 0; s < nsb; s++) {
                for (int ig = g.shell_begin[s0 + s]; ig < g.shell_begin[s0 + s + 1]; ig++) {
                    double const* r = &g.rlm(0, ig);
                    auto* sum_g     = &sum[static_cast<size_t>(n) * (ig - ig0)];
                    for (int j = 0; j < n; j++) {
                        double const* fj = &f(0, j, s);
                        double re{0};
                        double im{0};
                        #pragma omp simd reduction(+ : re)
                        for (int lm = 0; lm < num_even_; lm++) {
                            re += r[lm] * fj[lm];
                        }
                        #pragma omp simd reduction(+ : im)
                        for (int lm = num_even_; lm < lmmax_; lm++) {
                            im += r[lm] * fj[lm];
                        }
                        sum_g[j] = std::complex<double>(w * re, w * im);
                    }
                }
            }
            if (ngb) {
                f__(ngb, &g.order[ig0], sum.data());
            }
        }
    }
}

void
Augmentation_sum::sum_projectors_deriv(
        Radial_integrals_aug<true> const& ri_dq__, mdarray<double, 3> const& dm__,
        std::function<void(int, int const*, std::complex<double> const*)> const& f__) const
{
    int n   = static_cast<int>(dm__.size(1) * dm__.size(2));
    auto c  = contract(dm__);
    auto dq = radial_values(ri_dq__);
    int ns  = num_shells();

    #pragma omp parallel
    {
        mdarray<double, 3> f({lmmax_, n, block_size_});
        mdarray<double, 3> df({lmmax_, n, block_size_});
        std::vector<std::complex<double>> sum;
        /* derivatives of R_lm over the angles, in the order of (l, m) of this class */
        std::vector<double> buf(4 * lmmax_, 0);
        double* dt_lm = buf.data();
        double* dp_lm = buf.data() + lmmax_;
        double* dt    = buf.data() + 2 * lmmax_;
        double* dp    = buf.data() + 3 * lmmax_;
        #pragma omp for schedule(static)
        for (int s0 = 0; s0 < ns; s0 += block_size_) {
            int nsb = std::min(block_size_, ns - s0);
            int ig0 = all_.shell_begin[s0];
            int ngb = all_.shell_begin[s0 + nsb] - ig0;
            sum.resize(static_cast<size_t>(3 * n) * ngb);
            contract_radial(c, q_, n, s0, nsb, f);
            contract_radial(c, dq, n, s0, nsb, df);
            for (int s = 0; s < nsb; s++) {
                for (int ig = all_.shell_begin[s0 + s]; ig < all_.shell_begin[s0 + s + 1]; ig++) {
                    double const* r = &all_.rlm(0, ig);
                    auto* sum_g     = &sum[static_cast<size_t>(3 * n) * (ig - ig0)];
                    auto g          = gvec_.gvec_cart(gvec_index_t::local(all_.order[ig]));
                    /* derivative of R_lm times the length of G */
                    r3::vector<double> dtheta;
                    r3::vector<double> dphi;
                    if (sf::dRlm_dr_parts(lmax_, g, dt_lm, dp_lm, dtheta, dphi) == 0) {
                        std::fill(buf.begin(), buf.end(), 0.0);
                    }
                    for (int l = 0; l <= lmax_; l++) {
                        double sign = ((l + 1) / 2) % 2 ? -1.0 : 1.0;
                        for (int m = 0; m < 2 * l + 1; m++) {
                            dt[lm_begin_[l] + m] = sign * dt_lm[l * l + m];
                            dp[lm_begin_[l] + m] = sign * dp_lm[l * l + m];
                        }
                    }
                    for (int j = 0; j < n; j++) {
                        double const* fj  = &f(0, j, s);
                        double const* dfj = &df(0, j, s);
                        /* three sums over (l, m) which do not depend on the component of the derivative */
                        double t0{0}, p0{0}, r0{0}, t1{0}, p1{0}, r1{0};
                        #pragma omp simd reduction(+ : t0, p0, r0)
                        for (int lm = 0; lm < num_even_; lm++) {
                            t0 += dt[lm] * fj[lm];
                            p0 += dp[lm] * fj[lm];
                            r0 += r[lm] * dfj[lm];
                        }
                        #pragma omp simd reduction(+ : t1, p1, r1)
                        for (int lm = num_even_; lm < lmmax_; lm++) {
                            t1 += dt[lm] * fj[lm];
                            p1 += dp[lm] * fj[lm];
                            r1 += r[lm] * dfj[lm];
                        }
                        for (int nu : {0, 1, 2}) {
                            sum_g[j + n * nu] =
                                    std::complex<double>(fourpi * (t0 * dtheta[nu] + p0 * dphi[nu] + r0 * g[nu]),
                                                         fourpi * (t1 * dtheta[nu] + p1 * dphi[nu] + r1 * g[nu]));
                        }
                    }
                }
            }
            if (ngb) {
                f__(ngb, &all_.order[ig0], sum.data());
            }
        }
    }
}

void
Augmentation_sum::sum_gvec(std::function<void(int, int const*, std::complex<double>*)> const& f__,
                           mdarray<double, 3>& d__, bool stars__) const
{
    auto const& g = stars__ ? stars_ : all_;
    int na   = static_cast<int>(d__.size(1));
    int nv   = static_cast<int>(d__.size(2));
    int n    = na * nv;
    int ns   = num_shells();
    double w = fourpi / gvec_.omega();

    /* sums over shells for each l; kept for each thread and added in a fixed order */
    std::vector<std::vector<mdarray<double, 2>>> b(omp_get_max_threads());

    #pragma omp parallel
    {
        auto& bt = b[omp_get_thread_num()];
        bt.resize(lmax_ + 1);
        for (int l = 0; l <= lmax_; l++) {
            bt[l] = mdarray<double, 2>({(2 * l + 1) * n, std::max<int>(1, rf_pairs_[l].size())});
            bt[l].zero();
        }
        mdarray<double, 3> a({lmmax_, n, block_size_});
        mdarray<double, 2> tmp({(2 * lmax_ + 1) * n, block_size_});
        std::vector<std::complex<double>> values;
        #pragma omp for schedule(static)
        for (int s0 = 0; s0 < ns; s0 += block_size_) {
            int nsb = std::min(block_size_, ns - s0);
            int ig0 = g.shell_begin[s0];
            int ngb = g.shell_begin[s0 + nsb] - ig0;
            values.resize(static_cast<size_t>(n) * ngb);
            if (ngb) {
                f__(ngb, &g.order[ig0], values.data());
            }
            a.zero();
            for (int s = 0; s < nsb; s++) {
                for (int ig = g.shell_begin[s0 + s]; ig < g.shell_begin[s0 + s + 1]; ig++) {
                    double const* r = &g.rlm(0, ig);
                    auto const* v   = &values[static_cast<size_t>(n) * (ig - ig0)];
                    for (int j = 0; j < n; j++) {
                        double* aj = &a(0, j, s);
                        double re  = v[j].real();
                        double im  = v[j].imag();
                        #pragma omp simd
                        for (int lm = 0; lm < num_even_; lm++) {
                            aj[lm] += r[lm] * re;
                        }
                        #pragma omp simd
                        for (int lm = num_even_; lm < lmmax_; lm++) {
                            aj[lm] += r[lm] * im;
                        }
                    }
                }
            }
            for (int l = 0; l <= lmax_; l++) {
                int nrf = static_cast<int>(rf_pairs_[l].size());
                int nm  = 2 * l + 1;
                if (!nrf) {
                    continue;
                }
                for (int s = 0; s < nsb; s++) {
                    for (int j = 0; j < n; j++) {
                        for (int m = 0; m < nm; m++) {
                            tmp(m + nm * j, s) = a(lm_begin_[l] + m, j, s);
                        }
                    }
                }
                la::wrap(la::lib_t::blas)
                        .gemm('N', 'T', nm * n, nrf, nsb, &w, tmp.at(memory_t::host), tmp.ld(),
                              q_[l].at(memory_t::host, 0, s0), q_[l].ld(), &la::constant<double>::one(),
                              bt[l].at(memory_t::host), bt[l].ld());
            }
        }
    }

    if (stars__) {
        /* sum of all threads first */
        for (size_t i = 1; i < b.size(); i++) {
            for (size_t l = 0; l < b[i].size(); l++) {
                for (size_t j = 0; j < b[i][l].size(); j++) {
                    b[0][l][j] += b[i][l][j];
                }
            }
            b[i].clear();
        }
        for (int l = 0; l <= lmax_; l++) {
            auto& b0 = b[0][l];
            mdarray<double, 2> b1({b0.size(0), b0.size(1)});
            b1.zero();
            int const nm = (2 * l + 1) * na;
            for (size_t irf = 0; irf < b0.size(1); irf++) {
                for (int iv = 0; iv < nv; iv++) {
                    for (auto& t : sym_terms_[iv][l]) {
                        b1(t.row + nm * iv, irf) += t.w * b0(t.col + nm * iv, irf);
                    }
                }
            }
            b0 = std::move(b1);
        }
    }

    d__.zero();
    for (auto& bt : b) {
        if (bt.empty()) {
            continue;
        }
        for (int iv = 0; iv < nv; iv++) {
            for (int ia = 0; ia < na; ia++) {
                for (auto& t : terms_) {
                    d__(t.xi12, ia, iv) += t.c * bt[t.l](t.m + (2 * t.l + 1) * (ia + na * iv), t.irf);
                }
            }
        }
    }
}

} // namespace sirius
