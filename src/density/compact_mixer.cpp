/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file compact_mixer.cpp
 *
 *  \brief Density mixer for pseudopotentials with a small history.
 */

#include "density/compact_mixer.hpp"
#include "density/density.hpp"
#include "mixer/mixer_factory.hpp"

namespace sirius {

namespace {

/// Call f__ for each array of the occupation matrix which is mixed.
template <typename M, typename F>
void
for_each_array(M& om__, F&& f__)
{
    for (int i = 0; i < om__.num_atomic_levels(); i++) {
        f__(om__.local(i));
    }
    for (int i = 0; i < om__.num_nonlocal(); i++) {
        f__(om__.nonlocal(i));
    }
    if (om__.ctx().hubbard_constrained_calculation()) {
        for (int i = 0; i < om__.num_atomic_levels(); i++) {
            f__(om__.multipliers_constraint(i));
        }
    }
}

/// Real part of the product of two arrays of complex numbers.
double
dot(size_t n__, double const* x__, double const* y__)
{
    double s{0};
    #pragma omp simd reduction(+ : s)
    for (size_t i = 0; i < 2 * n__; i++) {
        s += x__[i] * y__[i];
    }
    return s;
}

} // namespace

Compact_mixer::Vector
Compact_mixer::init(Density& density__)
{
    auto& ctx    = const_cast<Simulation_context&>(density__.ctx());
    auto& uc     = ctx.unit_cell();
    auto& gvec   = ctx.gvec();
    num_comp_    = ctx.num_mag_dims() + 1;
    num_gvec_    = gvec.count();
    reduced_     = gvec.reduced();

    /* the same products as in mixer/mixer_functions.cpp */
    double const s = reduced_ ? 2 : 1;
    factor_rho_    = s * twopi * uc.omega();
    factor_mag_    = s * 0.5 * uc.omega() / pi;
    factor_rg_     = uc.omega();
    ig_coarse_.clear();
    w_coarse_.clear();
    for (int ig = ctx.gvec_coarse().skip_g0(); ig < ctx.gvec_coarse().count(); ig++) {
        int ig1 = gvec.gvec_base_mapping(ig);
        ig_coarse_.push_back(ig1);
        w_coarse_.push_back(1 / std::pow(gvec.gvec_len(gvec_index_t::local(ig1)), 2));
    }

    offs_weight_ = 2 * static_cast<size_t>(num_gvec_) * num_comp_;
    offs_paw_    = offs_weight_ + num_comp_;
    offs_dm_     = offs_paw_;
    paw_.clear();
    for (int i = 0; i < uc.num_paw_atoms(); i++) {
        int ia     = uc.paw_atom_index(paw_atom_index_t::global(i));
        auto& type = uc.atom(ia).type();
        paw_t p;
        p.ia        = ia;
        int nrf     = type.num_beta_radial_functions();
        p.num_pairs = nrf * (nrf + 1) / 2;
        p.l_by_lm   = sf::l_by_lm(2 * type.indexr().lmax());
        p.lmmax     = static_cast<int>(p.l_by_lm.size());
        p.metric    = &density__.paw_metric(type);
        paw_.push_back(p);
        offs_dm_ += static_cast<size_t>(p.num_pairs) * p.lmmax * num_comp_;
    }
    offs_om_ = offs_dm_;
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        offs_om_ += 2 * density__.density_matrix(ia).size();
    }
    size_ = offs_om_;
    if (ctx.hubbard_correction()) {
        for_each_array(density__.occupation_matrix(), [&](auto& a) { size_ += 2 * a.size(); });
    }

    /* split the starting density */
    auto& fft    = ctx.spfft<double>();
    int const np = fft.local_slice_size();
    extra_rg_.assign(num_comp_, {});
    extra_pw_.assign(num_comp_, {});
    extra_norm_ = 0;
    std::vector<double> f(np);
    Vector v0(size_);
    pack(density__, v0.x);
    for (int j = 0; j < num_comp_; j++) {
        auto& c = density__.component(j).rg();
        fft.backward(reinterpret_cast<double const*>(&c.f_pw_local(0)), SPFFT_PU_HOST);
        fft::spfft_output(fft, f.data());
        double diff{0};
        double fmax{0};
        for (int ir = 0; ir < np; ir++) {
            f[ir] = c.value(ir) - f[ir];
            diff  = std::max(diff, std::abs(f[ir]));
            fmax  = std::max(fmax, std::abs(c.value(ir)));
        }
        /* rounding errors of the transform are not worth to be stored */
        if (diff <= 1e-13 * fmax) {
            continue;
        }
        extra_pw_[j].resize(2 * num_gvec_);
        fft::spfft_input(fft, f.data());
        fft.forward(SPFFT_PU_HOST, extra_pw_[j].data(), SPFFT_FULL_SCALING);
        if (j == 0) {
            double n2{0};
            for (int ir = 0; ir < np; ir++) {
                n2 += f[ir] * f[ir];
            }
            n2 /= fft::spfft_grid_size(fft);
            auto const* d = extra_pw_[j].data();
            extra_norm_   = n2 - (s * dot(num_gvec_, d, d) - (reduced_ ? d[0] * d[0] : 0.0));
        }
        extra_rg_[j]           = f;
        v0.x[offs_weight_ + j] = 1;
    }

    return v0;
}

Compact_mixer::Compact_mixer(Density& density__, config_t::mixer_t const& cfg__)
    : use_hartree_(cfg__.use_hartree())
{
    auto v0 = init(density__);

    /* scaling, sums and rotations are the same for all elements */
    auto prop = mixer::FunctionProperties<Vector>(
            [this](Vector const& x, Vector const& y) -> double { return this->inner(x.x, y.x); },
            [](double a, Vector& x) -> void {
                #pragma omp parallel for simd schedule(static)
                for (size_t i = 0; i < x.x.size(); i++) {
                    x.x[i] *= a;
                }
            },
            [](Vector const& x, Vector& y) -> void { std::copy(x.x.begin(), x.x.end(), y.x.begin()); },
            [](double a, Vector const& x, Vector& y) -> void {
                #pragma omp parallel for simd schedule(static)
                for (size_t i = 0; i < x.x.size(); i++) {
                    y.x[i] += a * x.x[i];
                }
            },
            [](double c, double s, Vector& x, Vector& y) -> void {
                #pragma omp parallel for simd schedule(static)
                for (size_t i = 0; i < x.x.size(); i++) {
                    double xi = x.x[i];
                    double yi = y.x[i];
                    x.x[i]    = xi * c + yi * s;
                    y.x[i]    = xi * -s + yi * c;
                }
            });
    mixer_ = mixer::Mixer_factory<Vector>(cfg__);
    mixer_->initialize_function<0>(prop, v0, size_);
}

bool
Compact_mixer::restart(Density& density__, std::vector<int> const& gvec_map__)
{
    size_t const n0    = num_gvec_;
    size_t const offs0 = offs_weight_;
    size_t const size0 = size_;
    auto v0            = init(density__);
    if (size_ - offs_weight_ != size0 - offs0 || (gvec_map__.empty() && size_ != size0) ||
        (!gvec_map__.empty() && gvec_map__.size() != static_cast<size_t>(num_gvec_))) {
        return false;
    }
    mixer_->for_each_stored<0>([&](Vector& v) {
        if (!gvec_map__.empty()) {
            std::vector<double> x(size_, 0);
            for (int j = 0; j < num_comp_; j++) {
                double const* src = &v.x[2 * n0 * j];
                double* dst       = &x[2 * static_cast<size_t>(num_gvec_) * j];
                for (int ig = 0; ig < num_gvec_; ig++) {
                    int i = gvec_map__[ig];
                    if (i) {
                        dst[2 * ig]     = src[2 * (std::abs(i) - 1)];
                        dst[2 * ig + 1] = (i > 0 ? 1 : -1) * src[2 * (std::abs(i) - 1) + 1];
                    }
                }
            }
            std::copy(v.x.begin() + offs0, v.x.end(), x.begin() + offs_weight_);
            v.x = std::move(x);
        }
        /* the function which belongs to this weight does not exist any more */
        std::fill(v.x.begin() + offs_weight_, v.x.begin() + offs_paw_, 0.0);
    });
    mixer_->input<0>().x = std::move(v0.x);
    return mixer_->restart();
}

void
Compact_mixer::pack(Density const& density__, std::vector<double>& x__) const
{
    for (int j = 0; j < num_comp_; j++) {
        auto const* z = reinterpret_cast<double const*>(&density__.component(j).rg().f_pw_local(0));
        std::copy(z, z + 2 * num_gvec_, x__.begin() + 2 * static_cast<size_t>(num_gvec_) * j);
        x__[offs_weight_ + j] = 0;
    }
    size_t offs = offs_paw_;
    for (auto const& p : paw_) {
        density__.paw_coefficients(p.ia, &x__[offs]);
        offs += static_cast<size_t>(p.num_pairs) * p.lmmax * num_comp_;
    }
    auto put = [&](auto const& a) {
        auto const* z = reinterpret_cast<double const*>(a.at(memory_t::host));
        std::copy(z, z + 2 * a.size(), x__.begin() + offs);
        offs += 2 * a.size();
    };
    for (int ia = 0; ia < density__.ctx().unit_cell().num_atoms(); ia++) {
        put(density__.density_matrix(ia));
    }
    if (density__.ctx().hubbard_correction()) {
        for_each_array(density__.occupation_matrix(), put);
    }
}

double
Compact_mixer::inner(std::vector<double> const& x__, std::vector<double> const& y__) const
{
    double result{0};
    for (int j = 0; j < num_comp_; j++) {
        double const* x = &x__[2 * static_cast<size_t>(num_gvec_) * j];
        double const* y = &y__[2 * static_cast<size_t>(num_gvec_) * j];
        if (j > 0 || use_hartree_) {
            int const n     = static_cast<int>(ig_coarse_.size());
            int const* ig   = ig_coarse_.data();
            double const* w = w_coarse_.data();
            double s{0};
            if (j == 0) {
                #pragma omp parallel for simd schedule(static) reduction(+ : s)
                for (int i = 0; i < n; i++) {
                    s += w[i] * (x[2 * ig[i]] * y[2 * ig[i]] + x[2 * ig[i] + 1] * y[2 * ig[i] + 1]);
                }
            } else {
                #pragma omp parallel for simd schedule(static) reduction(+ : s)
                for (int i = 0; i < n; i++) {
                    s += x[2 * ig[i]] * y[2 * ig[i]] + x[2 * ig[i] + 1] * y[2 * ig[i] + 1];
                }
            }
            result += s * (j == 0 ? factor_rho_ : factor_mag_);
        } else {
            /* integral over the unit cell */
            auto product = [&](double const* a, double const* b) {
                return reduced_ ? 2 * dot(num_gvec_, a, b) - a[0] * b[0] : dot(num_gvec_, a, b);
            };
            double s = product(x, y);
            if (!extra_pw_[j].empty()) {
                double const* d = extra_pw_[j].data();
                double const wx = x__[offs_weight_ + j];
                double const wy = y__[offs_weight_ + j];
                s += wy * product(x, d) + wx * product(d, y) + wx * wy * (product(d, d) + extra_norm_);
            }
            result += s * factor_rg_;
        }
    }
    size_t offs = offs_paw_;
    for (auto const& p : paw_) {
        int const n = p.num_pairs;
        for (int j = 0; j < num_comp_; j++) {
            for (int lm = 0; lm < p.lmmax; lm++) {
                double const* m = p.metric->data() + static_cast<size_t>(n) * n * p.l_by_lm[lm];
                double const* x = &x__[offs];
                double const* y = &y__[offs];
                for (int i2 = 0; i2 < n; i2++) {
                    double t{0};
                    #pragma omp simd reduction(+ : t)
                    for (int i1 = 0; i1 < n; i1++) {
                        t += m[i1 + n * i2] * x[i1];
                    }
                    result += t * y[i2];
                }
                offs += n;
            }
        }
    }
    return result;
}

double
Compact_mixer::mix(Density& density__, double rms_min__)
{
    PROFILE("sirius::Compact_mixer::mix");

    pack(density__, mixer_->input<0>().x);
    double rms    = mixer_->mix(rms_min__);
    auto const& x = mixer_->output<0>().x;

    auto& ctx = const_cast<Simulation_context&>(density__.ctx());
    for (int j = 0; j < num_comp_; j++) {
        auto& c       = density__.component(j).rg();
        auto* z       = reinterpret_cast<double*>(&c.f_pw_local(0));
        auto const* y = &x[2 * static_cast<size_t>(num_gvec_) * j];
        std::copy(y, y + 2 * num_gvec_, z);
        c.fft_transform(1);
        if (!extra_rg_[j].empty()) {
            double const w = x[offs_weight_ + j];
            auto* rg       = c.data_rg();
            #pragma omp parallel for simd schedule(static)
            for (size_t ir = 0; ir < extra_rg_[j].size(); ir++) {
                rg[ir] += w * extra_rg_[j][ir];
            }
            #pragma omp parallel for simd schedule(static)
            for (int i = 0; i < 2 * num_gvec_; i++) {
                z[i] += w * extra_pw_[j][i];
            }
        }
    }
    size_t offs = offs_dm_;
    auto get    = [&](auto& a) {
        auto* z = reinterpret_cast<double*>(a.at(memory_t::host));
        std::copy(x.begin() + offs, x.begin() + offs + 2 * a.size(), z);
        offs += 2 * a.size();
    };
    for (int ia = 0; ia < ctx.unit_cell().num_atoms(); ia++) {
        get(density__.density_matrix(ia));
    }
    if (ctx.hubbard_correction()) {
        for_each_array(density__.occupation_matrix(), get);
    }
    density__.generate_paw_density();
    return rms;
}

} // namespace sirius
