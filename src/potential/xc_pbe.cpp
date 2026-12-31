/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file xc_pbe.cpp
 *
 *  \brief Vectorised LDA, PBE and PBEsol exchange and correlation.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "xc_pbe.hpp"

namespace sirius {

namespace pbe {

namespace {

double const pi = 3.1415926535897932384626433832795;

/* a call that is not inlined prevents the vectorisation of a loop */
#if defined(__GNUC__)
#define PBE_INLINE inline __attribute__((always_inline))
#else
#define PBE_INLINE inline
#endif

/* Elementary functions without branches and calls, so that the loops over points can be vectorised. Arguments are
 * normal positive numbers for log and cbrt. The errors are of the order of one unit in the last place. */

PBE_INLINE int64_t
to_bits(double x__)
{
    int64_t i;
    std::memcpy(&i, &x__, sizeof(i));
    return i;
}

PBE_INLINE double
from_bits(int64_t i__)
{
    double x;
    std::memcpy(&x, &i__, sizeof(x));
    return x;
}

PBE_INLINE double
vexp(double x__)
{
    /* results below exp(-700) or above exp(700) make no difference here */
    double x = std::min(std::max(x__, -700.0), 700.0);
    /* the sum with 1.5 * 2^52 has the nearest integer in its lowest bits */
    double const shift = 6755399441055744.0;
    double k           = x * 1.4426950408889634074 + shift;
    int64_t ik         = to_bits(k) - to_bits(shift);
    k -= shift;
    double r = (x - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
    double p = 1.0 / 6227020800.0;
    p        = p * r + 1.0 / 479001600.0;
    p        = p * r + 1.0 / 39916800.0;
    p        = p * r + 1.0 / 3628800.0;
    p        = p * r + 1.0 / 362880.0;
    p        = p * r + 1.0 / 40320.0;
    p        = p * r + 1.0 / 5040.0;
    p        = p * r + 1.0 / 720.0;
    p        = p * r + 1.0 / 120.0;
    p        = p * r + 1.0 / 24.0;
    p        = p * r + 1.0 / 6.0;
    p        = p * r + 0.5;
    p        = p * r + 1.0;
    p        = p * r + 1.0;
    return p * from_bits((ik + 1023) << 52);
}

PBE_INLINE double
vlog(double x__)
{
    /* x = 2^k m with m between sqrt(1/2) and sqrt(2) */
    int64_t const offset = 0x3fe6a09e667f3bcdLL;
    int64_t ix           = to_bits(x__) - offset;
    int64_t k            = ix >> 52;
    double m             = from_bits(to_bits(x__) - (k << 52));
    double dk            = static_cast<double>(static_cast<int32_t>(k));
    double f             = (m - 1.0) / (m + 1.0);
    double s             = f * f;
    double p             = 1.0 / 23.0;
    p                    = p * s + 1.0 / 21.0;
    p                    = p * s + 1.0 / 19.0;
    p                    = p * s + 1.0 / 17.0;
    p                    = p * s + 1.0 / 15.0;
    p                    = p * s + 1.0 / 13.0;
    p                    = p * s + 1.0 / 11.0;
    p                    = p * s + 1.0 / 9.0;
    p                    = p * s + 1.0 / 7.0;
    p                    = p * s + 1.0 / 5.0;
    p                    = p * s + 1.0 / 3.0;
    return dk * 6.93147180369123816490e-01 + (2.0 * f + (2.0 * f * s * p + dk * 1.90821492927058770002e-10));
}

/// Power -1/3.
PBE_INLINE double
vicbrt(double x__)
{
    /* minus one third of the exponent and of the mantissa is a guess good to 4 %; a step takes the fourth power of the
     * error */
    double h = 1430188287.0 - static_cast<double>(static_cast<int32_t>(to_bits(x__) >> 32)) * (1.0 / 3);
    double y = from_bits(static_cast<int64_t>(static_cast<int32_t>(h)) << 32);
    double d = 1.0 - x__ * y * y * y;
    y += y * d * (1.0 / 3 + d * (2.0 / 9 + d * (14.0 / 81)));
    d = 1.0 - x__ * y * y * y;
    y += y * d * (1.0 / 3 + d * (2.0 / 9 + d * (14.0 / 81)));
    /* remove the rounding error */
    return y + y * (1.0 - x__ * y * y * y) * (1.0 / 3);
}

/// Function G of Perdew and Wang, Phys. Rev. B 45, 13244 (1992), and its derivative with respect to rs.
struct pw92_t
{
    double a, a1, b1, b2, b3, b4;

    PBE_INLINE void
    eval(double rs__, double srs__, double isrs__, double& g__, double& dg__) const
    {
        double q0  = -2.0 * a * (1.0 + a1 * rs__);
        double q1  = 2.0 * a * srs__ * (b1 + srs__ * (b2 + srs__ * (b3 + srs__ * b4)));
        double dq1 = a * (b1 * isrs__ + 2.0 * b2 + srs__ * (3.0 * b3 + 4.0 * b4 * srs__));
        double d   = 1.0 / (q1 * (q1 + 1.0));
        double l   = vlog(1.0 + (q1 + 1.0) * d);
        g__        = q0 * l;
        dg__       = -2.0 * a * a1 * l - q0 * dq1 * d;
    }
};

pw92_t const pw_para{0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294};
pw92_t const pw_ferro{0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517};
pw92_t const pw_alpha{0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671};

double const gamma_c = (1.0 - 0.69314718055994530942) / (pi * pi);

/// Gradient correction H(eps, phi, t^2) and its derivatives.
PBE_INLINE void
eval_h(double beta__, double eps__, double phi__, double t2__, double& h__, double& h_eps__, double& h_phi__,
       double& h_t2__)
{
    double const b = beta__ / gamma_c;
    double gphi3   = gamma_c * phi__ * phi__ * phi__;
    double x       = vexp(-eps__ / gphi3);
    double a       = b / (x - 1.0);
    double q       = a * t2__;
    double d       = 1.0 + q + q * q;
    double w       = 1.0 + b * t2__ * (1.0 + q) / d;
    h__            = gphi3 * vlog(w);
    double c       = gphi3 * b / (w * d * d);
    h_t2__         = c * (1.0 + 2.0 * q);
    /* dH/dA * dA/dx * x */
    double hx = c * t2__ * t2__ * q * (2.0 + q) * a * a / b * x;
    h_eps__   = -hx / gphi3;
    h_phi__   = 3.0 * h__ / phi__ + hx * 3.0 * eps__ / (gphi3 * phi__);
}

int const block_size{256};

} // namespace

namespace {

/// Exchange of the homogeneous electron gas.
void
lda_exchange(double dthr__, int n__, double const* rho__, double* e__, double* vrho__)
{
    double const cx = -0.75 * std::cbrt(3.0 / pi);

    #pragma omp simd
    for (int i = 0; i < n__; i++) {
        double n  = std::max(rho__[i], dthr__);
        double y  = vicbrt(n);
        double on = (rho__[i] < dthr__ || 0.5 * n <= dthr__) ? 0.0 : 1.0;
        e__[i]    = on * cx * n * y * y;
        vrho__[i] = 4.0 / 3 * e__[i];
    }
}

void
lda_exchange(double dthr__, int n__, double const* rho_up__, double const* rho_dn__, double* e__, double* vrho_up__,
             double* vrho_dn__)
{
    /* exchange of one spin is that of the density 2 n_s */
    double const cx = -0.75 * std::cbrt(6.0 / pi);

    #pragma omp simd
    for (int i = 0; i < n__; i++) {
        double r0    = std::max(rho_up__[i], dthr__);
        double r1    = std::max(rho_dn__[i], dthr__);
        double y0    = vicbrt(r0);
        double y1    = vicbrt(r1);
        double on    = rho_up__[i] + rho_dn__[i] < dthr__ ? 0.0 : 1.0;
        double e0    = (r0 <= dthr__ ? 0.0 : on) * cx * r0 * y0 * y0;
        double e1    = (r1 <= dthr__ ? 0.0 : on) * cx * r1 * y1 * y1;
        e__[i]       = (e0 * r0 + e1 * r1) / (r0 + r1);
        vrho_up__[i] = 4.0 / 3 * e0;
        vrho_dn__[i] = 4.0 / 3 * e1;
    }
}

/// Correlation energy of the electron gas for one polarisation, Perdew and Zunger, Phys. Rev. B 23, 5048 (1981).
struct pz81_t
{
    double gamma, beta1, beta2, a, b, c, d;

    PBE_INLINE void
    eval(double rs__, double srs__, double isrs__, double lrs__, double& e__, double& de__) const
    {
        double q   = 1.0 / (1.0 + beta1 * srs__ + beta2 * rs__);
        double e0  = gamma * q;
        double de0 = -e0 * q * (0.5 * beta1 * isrs__ + beta2);
        double e1  = a * lrs__ + b + rs__ * (c * lrs__ + d);
        double de1 = a * isrs__ * isrs__ + c * (lrs__ + 1.0) + d;
        e__        = rs__ >= 1.0 ? e0 : e1;
        de__       = rs__ >= 1.0 ? de0 : de1;
    }
};

pz81_t const pz_para{-0.1423, 1.0529, 0.3334, 0.0311, -0.048, 0.0020, -0.0116};
pz81_t const pz_ferro{-0.0843, 1.3981, 0.2611, 0.01555, -0.0269, 0.0007, -0.0048};

/// Correlation of Perdew and Zunger with the spin interpolation of von Barth and Hedin.
struct lda_c_pz_t
{
    PBE_INLINE void
    eval(double rs__, double& e__, double& de__) const
    {
        double srs = std::sqrt(rs__);
        pz_para.eval(rs__, srs, 1.0 / srs, vlog(rs__), e__, de__);
    }

    /// Energy and its derivatives with respect to rs and zeta; f(zeta) and its derivative are input.
    PBE_INLINE void
    eval(double rs__, double z__, double fz__, double dfz__, double& e__, double& de__, double& dz__) const
    {
        double srs  = std::sqrt(rs__);
        double isrs = 1.0 / srs;
        double lrs  = vlog(rs__);
        double e0, de0, e1, de1;
        pz_para.eval(rs__, srs, isrs, lrs, e0, de0);
        pz_ferro.eval(rs__, srs, isrs, lrs, e1, de1);
        e__  = e0 + (e1 - e0) * fz__;
        de__ = de0 + (de1 - de0) * fz__;
        dz__ = (e1 - e0) * dfz__;
    }
};

/// Correlation of Perdew and Wang.
struct lda_c_pw_t
{
    pw92_t para, ferro, alpha;
    /* second derivative of f(zeta) at zero */
    double ddf0;

    PBE_INLINE void
    eval(double rs__, double& e__, double& de__) const
    {
        double srs = std::sqrt(rs__);
        para.eval(rs__, srs, 1.0 / srs, e__, de__);
    }

    PBE_INLINE void
    eval(double rs__, double z__, double fz__, double dfz__, double& e__, double& de__, double& dz__) const
    {
        double srs  = std::sqrt(rs__);
        double isrs = 1.0 / srs;
        double e0, de0, e1, de1, ma, dma;
        para.eval(rs__, srs, isrs, e0, de0);
        ferro.eval(rs__, srs, isrs, e1, de1);
        /* minus spin stiffness */
        alpha.eval(rs__, srs, isrs, ma, dma);
        double z3 = z__ * z__ * z__;
        double z4 = z3 * z__;
        double ca = fz__ * (1.0 - z4) / ddf0;
        double c1 = fz__ * z4;
        e__       = e0 - ma * ca + (e1 - e0) * c1;
        de__      = de0 - dma * ca + (de1 - de0) * c1;
        dz__      = -ma * (dfz__ * (1.0 - z4) - 4.0 * z3 * fz__) / ddf0 + (e1 - e0) * (dfz__ * z4 + 4.0 * z3 * fz__);
    }
};

template <typename F>
void
lda_correlation(F const& f__, double dthr__, int n__, double const* rho__, double* e__, double* vrho__)
{
    double const crs = std::cbrt(0.75 / pi);
    F const f        = f__;

    #pragma omp simd
    for (int i = 0; i < n__; i++) {
        double rs = crs * vicbrt(std::max(rho__[i], dthr__));
        double eps, deps;
        f.eval(rs, eps, deps);
        double on = rho__[i] < dthr__ ? 0.0 : 1.0;
        e__[i]    = on * eps;
        vrho__[i] = on * (eps - rs / 3 * deps);
    }
}

template <typename F>
void
lda_correlation(F const& f__, double dthr__, double zthr__, int n__, double const* rho_up__, double const* rho_dn__,
                double* e__, double* vrho_up__, double* vrho_dn__)
{
    double const crs = std::cbrt(0.75 / pi);
    double const cf  = 1.0 / (2.0 * std::cbrt(2.0) - 2.0);
    F const f        = f__;

    #pragma omp simd
    for (int i = 0; i < n__; i++) {
        double r0   = std::max(rho_up__[i], dthr__);
        double r1   = std::max(rho_dn__[i], dthr__);
        double ntot = r0 + r1;
        /* the same treatment of the polarisation as in the correlation of PBE below */
        double in   = 1.0 / ntot;
        double opz  = 2.0 * r0 * in;
        double omz  = 2.0 * r1 * in;
        double z    = (r0 - r1) * in;
        double on_p = opz <= zthr__ ? 0.0 : 1.0;
        double on_m = omz <= zthr__ ? 0.0 : 1.0;
        double cp   = std::max(opz, zthr__);
        double cm   = std::max(omz, zthr__);
        double ip13 = vicbrt(cp);
        double im13 = vicbrt(cm);
        double p13  = cp * ip13 * ip13;
        double m13  = cm * im13 * im13;
        double fz   = cf * (p13 * cp + m13 * cm - 2.0);
        double dfz  = cf * (4.0 / 3) * (on_p * p13 - on_m * m13);
        double rs   = crs * vicbrt(ntot);
        double eps, deps, epsz;
        f.eval(rs, z, fz, dfz, eps, deps, epsz);
        double on    = rho_up__[i] + rho_dn__[i] < dthr__ ? 0.0 : 1.0;
        e__[i]       = on * eps;
        vrho_up__[i] = on * (eps - rs / 3 * deps + epsz * omz);
        vrho_dn__[i] = on * (eps - rs / 3 * deps - epsz * opz);
    }
}

/// Call function x__ for the exchange or c__(functional) for the correlation.
template <typename X, typename C>
bool
dispatch_lda(xc_func_type const& f__, X&& x__, C&& c__)
{
#if XC_MAJOR_VERSION >= 7
    switch (f__.info->number) {
        case XC_LDA_X: {
            x__();
            return true;
        }
        case XC_LDA_C_PZ: {
            c__(lda_c_pz_t{});
            return true;
        }
        case XC_LDA_C_PW: {
            auto p = pw_para;
            auto f = pw_ferro;
            auto a = pw_alpha;
            p.a    = 0.031091;
            f.a    = 0.015545;
            a.a    = 0.016887;
            c__(lda_c_pw_t{p, f, a, 1.709921});
            return true;
        }
        case XC_LDA_C_PW_MOD: {
            c__(lda_c_pw_t{pw_para, pw_ferro, pw_alpha, 1.709920934161365617563962776245});
            return true;
        }
    }
#endif
    /* another functional or a version of Libxc with other rules for small densities */
    return false;
}

} // namespace

bool
evaluate_lda(xc_func_type const& f__, int n__, double const* rho__, double* e__, double* vrho__)
{
    double const dthr = f__.dens_threshold;
    return dispatch_lda(
            f__, [&]() { lda_exchange(dthr, n__, rho__, e__, vrho__); },
            [&](auto const& c__) { lda_correlation(c__, dthr, n__, rho__, e__, vrho__); });
}

bool
evaluate_lda(xc_func_type const& f__, int n__, double const* rho_up__, double const* rho_dn__, double* e__,
             double* vrho_up__, double* vrho_dn__)
{
    double const dthr = f__.dens_threshold;
    return dispatch_lda(
            f__, [&]() { lda_exchange(dthr, n__, rho_up__, rho_dn__, e__, vrho_up__, vrho_dn__); },
            [&](auto const& c__) {
                lda_correlation(c__, dthr, f__.zeta_threshold, n__, rho_up__, rho_dn__, e__, vrho_up__, vrho_dn__);
            });
}

void
exchange(exchange_t const& p__, int n__, double const* rho__, double const* sigma__, double* e__, double* vrho__,
         double* vsigma__)
{
    double const cx = -0.75 * std::cbrt(3.0 / pi);
    /* s^2 = cs sigma / rho^{8/3} */
    double const cs     = 0.25 / std::pow(3.0 * pi * pi, 2.0 / 3);
    double const kappa  = p__.kappa;
    double const muk    = p__.mu / p__.kappa;
    double const mu     = p__.mu;
    double const dthr   = p__.dens_threshold;
    double const sigma0 = p__.sigma_threshold * p__.sigma_threshold;

    #pragma omp simd
    for (int i = 0; i < n__; i++) {
        double n    = std::max(rho__[i], dthr);
        double sig  = std::max(sigma__[i], sigma0);
        double y    = vicbrt(n);
        double y2   = y * y;
        double r13  = n * y2;
        double r83  = y2 * y2 * y2 * y2;
        double s2   = cs * sig * r83;
        double q    = 1.0 / (1.0 + muk * s2);
        double f    = 1.0 + kappa * (1.0 - q);
        double df   = mu * q * q;
        double on   = (rho__[i] < dthr || 0.5 * n <= dthr) ? 0.0 : 1.0;
        e__[i]      = on * cx * r13 * f;
        vrho__[i]   = on * cx * r13 * (4.0 / 3 * f - 8.0 / 3 * s2 * df);
        vsigma__[i] = on * cx * r13 * n * df * cs * r83;
    }
}

void
exchange(exchange_t const& p__, int n__, spin_arrays_t const& a__)
{
    double const cx = -0.75 * std::cbrt(3.0 / pi);
    /* s^2 = cs sigma_ss / n_s^{8/3}: exchange of one spin is that of the density 2 n_s */
    double const cs     = 1.0 / std::pow(24.0 * pi * pi, 2.0 / 3) / std::cbrt(4.0);
    double const kappa  = p__.kappa;
    double const muk    = p__.mu / p__.kappa;
    double const mu     = p__.mu;
    double const dthr   = p__.dens_threshold;
    double const c13    = std::cbrt(2.0);
    double const sigma0 = p__.sigma_threshold * p__.sigma_threshold;

    for (int i0 = 0; i0 < n__; i0 += block_size) {
        int n = std::min(block_size, n__ - i0);
        double e[2][block_size];
        double const* rho_up = a__.rho_up + i0;
        double const* rho_dn = a__.rho_dn + i0;
        for (int s : {0, 1}) {
            double const* rho   = (s == 0) ? rho_up : rho_dn;
            double const* sigma = (s == 0 ? a__.sigma_uu : a__.sigma_dd) + i0;
            double* vrho        = (s == 0 ? a__.vrho_up : a__.vrho_dn) + i0;
            double* vsigma      = (s == 0 ? a__.vsigma_uu : a__.vsigma_dd) + i0;
            #pragma omp simd
            for (int i = 0; i < n; i++) {
                double ntot = std::max(rho_up[i], dthr) + std::max(rho_dn[i], dthr);
                double ns   = std::max(rho[i], dthr);
                double sig  = std::max(sigma[i], sigma0);
                double y    = vicbrt(ns);
                double y2   = y * y;
                double r83  = y2 * y2 * y2 * y2;
                double r13  = c13 * ns * y2;
                double s2   = cs * sig * r83;
                double q    = 1.0 / (1.0 + muk * s2);
                double f    = 1.0 + kappa * (1.0 - q);
                double df   = mu * q * q;
                double on   = (rho_up[i] + rho_dn[i] < dthr || ns <= dthr) ? 0.0 : 1.0;
                /* energy per particle of both spins */
                e[s][i]   = on * cx * r13 * f * ns / ntot;
                vrho[i]   = on * cx * r13 * (4.0 / 3 * f - 8.0 / 3 * s2 * df);
                vsigma[i] = on * cx * r13 * ns * df * cs * r83;
            }
        }
        #pragma omp simd
        for (int i = 0; i < n; i++) {
            a__.e[i0 + i]         = e[0][i] + e[1][i];
            a__.vsigma_ud[i0 + i] = 0;
        }
    }
}

void
correlation(correlation_t const& p__, int n__, double const* rho__, double const* sigma__, double* e__, double* vrho__,
            double* vsigma__)
{
    double const crs    = std::cbrt(0.75 / pi);
    double const ct     = pi / (16.0 * std::cbrt(3.0 * pi * pi));
    double const beta   = p__.beta;
    double const dthr   = p__.dens_threshold;
    double const sigma0 = p__.sigma_threshold * p__.sigma_threshold;

    #pragma omp simd
    for (int i = 0; i < n__; i++) {
        double n   = std::max(rho__[i], dthr);
        double sig = std::max(sigma__[i], sigma0);
        double y   = vicbrt(n);
        double rs  = crs * y;
        double srs = std::sqrt(rs);
        double eps, deps;
        pw_para.eval(rs, srs, 1.0 / srs, eps, deps);
        /* n^{-7/3} */
        double dt2 = ct * y * (y * y * y) * (y * y * y);
        double t2  = dt2 * sig;
        double h, h_eps, h_phi, h_t2;
        eval_h(beta, eps, 1.0, t2, h, h_eps, h_phi, h_t2);
        double on   = rho__[i] < dthr ? 0.0 : 1.0;
        e__[i]      = on * (eps + h);
        vrho__[i]   = on * (eps + h - rs / 3 * deps * (1.0 + h_eps) - 7.0 / 3 * t2 * h_t2);
        vsigma__[i] = on * n * h_t2 * dt2;
    }
}

void
correlation(correlation_t const& p__, int n__, spin_arrays_t const& a__)
{
    double const crs    = std::cbrt(0.75 / pi);
    double const ct     = pi / (16.0 * std::cbrt(3.0 * pi * pi));
    double const beta   = p__.beta;
    double const dthr   = p__.dens_threshold;
    double const zthr   = p__.zeta_threshold;
    double const sigma0 = p__.sigma_threshold * p__.sigma_threshold;
    /* f(zeta) = ((1 + zeta)^{4/3} + (1 - zeta)^{4/3} - 2) / (2^{4/3} - 2) */
    double const cf   = 1.0 / (2.0 * std::cbrt(2.0) - 2.0);
    double const ddf0 = 1.709920934161365617563962776245;

    for (int i0 = 0; i0 < n__; i0 += block_size) {
        int n                  = std::min(block_size, n__ - i0);
        double const* rho_up   = a__.rho_up + i0;
        double const* rho_dn   = a__.rho_dn + i0;
        double const* sigma_uu = a__.sigma_uu + i0;
        double const* sigma_ud = a__.sigma_ud + i0;
        double const* sigma_dd = a__.sigma_dd + i0;
        double* e              = a__.e + i0;
        double* vrho_up        = a__.vrho_up + i0;
        double* vrho_dn        = a__.vrho_dn + i0;
        double* vsigma_uu      = a__.vsigma_uu + i0;
        double* vsigma_ud      = a__.vsigma_ud + i0;
        double* vsigma_dd      = a__.vsigma_dd + i0;
        #pragma omp simd
        for (int i = 0; i < n; i++) {
            double r0   = std::max(rho_up[i], dthr);
            double r1   = std::max(rho_dn[i], dthr);
            double ntot = r0 + r1;
            double suu  = std::max(sigma_uu[i], sigma0);
            double sdd  = std::max(sigma_dd[i], sigma0);
            double save = 0.5 * (suu + sdd);
            /* min and max of two computed numbers are not vectorised by the compiler here */
            double sud = sigma_ud[i];
            sud        = sud < -save ? -save : sud;
            sud        = sud > save ? save : sud;
            double sig = suu + 2.0 * sud + sdd;

            /* 1 + zeta and 1 - zeta without cancellation */
            double in  = 1.0 / ntot;
            double opz = 2.0 * r0 * in;
            double omz = 2.0 * r1 * in;
            double z   = (r0 - r1) * in;
            /* below the threshold powers of 1 +- zeta are constant and their derivatives are zero */
            double on_p = opz <= zthr ? 0.0 : 1.0;
            double on_m = omz <= zthr ? 0.0 : 1.0;
            double cp   = std::max(opz, zthr);
            double cm   = std::max(omz, zthr);
            double ip13 = vicbrt(cp);
            double im13 = vicbrt(cm);
            double p13  = cp * ip13 * ip13;
            double m13  = cm * im13 * im13;
            double fz   = cf * (p13 * cp + m13 * cm - 2.0);
            double dfz  = cf * (4.0 / 3) * (on_p * p13 - on_m * m13);
            double phi  = 0.5 * (p13 * p13 + m13 * m13);
            double dphi = (on_p * ip13 - on_m * im13) * (1.0 / 3);

            double y    = vicbrt(ntot);
            double rs   = crs * y;
            double srs  = std::sqrt(rs);
            double isrs = 1.0 / srs;
            double e0, de0, e1, de1, ma, dma;
            pw_para.eval(rs, srs, isrs, e0, de0);
            pw_ferro.eval(rs, srs, isrs, e1, de1);
            /* minus spin stiffness */
            pw_alpha.eval(rs, srs, isrs, ma, dma);
            double z3   = z * z * z;
            double z4   = z3 * z;
            double ca   = fz * (1.0 - z4) / ddf0;
            double c1   = fz * z4;
            double eps  = e0 - ma * ca + (e1 - e0) * c1;
            double deps = de0 - dma * ca + (de1 - de0) * c1;
            double epsz = -ma * (dfz * (1.0 - z4) - 4.0 * z3 * fz) / ddf0 + (e1 - e0) * (dfz * z4 + 4.0 * z3 * fz);

            double iphi = 1.0 / phi;
            /* n^{-7/3} / phi^2 */
            double dt2 = ct * y * in * in * iphi * iphi;
            double t2  = dt2 * sig;
            double h, h_eps, h_phi, h_t2;
            eval_h(beta, eps, phi, t2, h, h_eps, h_phi, h_t2);

            double on = (rho_up[i] + rho_dn[i] < dthr) ? 0.0 : 1.0;
            /* derivatives of the energy per particle, times the density */
            double dn = -rs / 3 * deps * (1.0 + h_eps) - 7.0 / 3 * t2 * h_t2;
            double dz = epsz * (1.0 + h_eps) + (h_phi - 2.0 * t2 * iphi * h_t2) * dphi;

            e[i]         = on * (eps + h);
            vrho_up[i]   = on * (eps + h + dn + dz * omz);
            vrho_dn[i]   = on * (eps + h + dn - dz * opz);
            vsigma_uu[i] = on * ntot * h_t2 * dt2;
            vsigma_dd[i] = vsigma_uu[i];
            vsigma_ud[i] = 2.0 * vsigma_uu[i];
        }
    }
}

namespace {

/// Call function g__ with the parameters of the functional.
template <typename G>
bool
dispatch(xc_func_type const& f__, G&& g__)
{
#if XC_MAJOR_VERSION >= 7
    double const thr[] = {f__.dens_threshold, f__.sigma_threshold, f__.zeta_threshold};
    switch (f__.info->number) {
        case XC_GGA_X_PBE: {
            g__(exchange_t{0.8040, 0.06672455060314922 * pi * pi / 3, thr[0], thr[1]});
            return true;
        }
        case XC_GGA_X_PBE_SOL: {
            g__(exchange_t{0.8040, 10.0 / 81, thr[0], thr[1]});
            return true;
        }
        case XC_GGA_C_PBE: {
            g__(correlation_t{0.06672455060314922, thr[0], thr[1], thr[2]});
            return true;
        }
        case XC_GGA_C_PBE_SOL: {
            g__(correlation_t{0.046, thr[0], thr[1], thr[2]});
            return true;
        }
    }
#endif
    /* another functional or a version of Libxc with other rules for small densities */
    return false;
}

} // namespace

bool
evaluate(xc_func_type const& f__, int n__, double const* rho__, double const* sigma__, double* e__, double* vrho__,
         double* vsigma__)
{
    return dispatch(f__, [&](auto const& p__) {
        if constexpr (std::is_same_v<std::decay_t<decltype(p__)>, exchange_t>) {
            exchange(p__, n__, rho__, sigma__, e__, vrho__, vsigma__);
        } else {
            correlation(p__, n__, rho__, sigma__, e__, vrho__, vsigma__);
        }
    });
}

bool
evaluate(xc_func_type const& f__, int n__, spin_arrays_t const& a__)
{
    return dispatch(f__, [&](auto const& p__) {
        if constexpr (std::is_same_v<std::decay_t<decltype(p__)>, exchange_t>) {
            exchange(p__, n__, a__);
        } else {
            correlation(p__, n__, a__);
        }
    });
}

} // namespace pbe

} // namespace sirius
