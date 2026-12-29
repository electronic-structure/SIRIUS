/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file lane_fft.hpp
 *
 *  \brief One-dimensional FFT of several bands at once, one band per SIMD lane.
 *
 *  Every arithmetic operation is done on a full SIMD vector, so there are no shuffles and the lanes never mix: the
 *  result of a band does not depend on what is in the other lanes. This is 2-3 times faster than one FFT per band.
 *  The length must be a product of 2, 3 and 5, which is what fft::Grid produces.
 */

#ifndef __STACKED_LANE_FFT_HPP__
#define __STACKED_LANE_FFT_HPP__

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__GNUC__) && !defined(__clang__)
/* all functions which take vectors by value are inlined, the calling convention does not matter */
#pragma GCC diagnostic ignored "-Wpsabi"
#endif

#define SIRIUS_LANE_INLINE inline __attribute__((always_inline))

namespace sirius::stacked {

/// VL complex numbers, real and imaginary parts are stored separately.
template <int VL>
struct Lane
{
    typedef double vector_t __attribute__((vector_size(VL * sizeof(double))));
    vector_t re;
    vector_t im;
};

template <int VL>
SIRIUS_LANE_INLINE Lane<VL>
operator+(Lane<VL> const& a__, Lane<VL> const& b__)
{
    return {a__.re + b__.re, a__.im + b__.im};
}

template <int VL>
SIRIUS_LANE_INLINE Lane<VL>
operator-(Lane<VL> const& a__, Lane<VL> const& b__)
{
    return {a__.re - b__.re, a__.im - b__.im};
}

template <int VL>
SIRIUS_LANE_INLINE Lane<VL>
operator*(double s__, Lane<VL> const& b__)
{
    return {b__.re * s__, b__.im * s__};
}

/// Plan of the transform of a given length.
class Lane_fft
{
  private:
    int n_{0};
    std::vector<int> radix_;
    /* cos and sin of the twiddle factors of each pass */
    std::vector<std::vector<double>> twiddle_;

    /// Multiply by i * sign.
    template <int sign, int VL>
    static SIRIUS_LANE_INLINE Lane<VL>
    rotate(Lane<VL> const& a__)
    {
        if constexpr (sign > 0) {
            return {-a__.im, a__.re};
        } else {
            return {a__.im, -a__.re};
        }
    }

    template <int sign, int VL>
    static SIRIUS_LANE_INLINE void
    butterfly4(Lane<VL>& a0__, Lane<VL>& a1__, Lane<VL>& a2__, Lane<VL>& a3__)
    {
        auto p = a0__ + a2__;
        auto q = a0__ - a2__;
        auto r = a1__ + a3__;
        auto s = rotate<sign>(a1__ - a3__);
        a0__   = p + r;
        a1__   = q + s;
        a2__   = p - r;
        a3__   = q - s;
    }

    template <int sign, int radix, int VL>
    static SIRIUS_LANE_INLINE void
    butterfly(Lane<VL>* a__)
    {
        if constexpr (radix == 2) {
            auto t = a__[0] - a__[1];
            a__[0] = a__[0] + a__[1];
            a__[1] = t;
        }
        if constexpr (radix == 3) {
            const double c{-0.5};
            const double s{0.86602540378443864676};
            auto t     = a__[1] + a__[2];
            auto d     = rotate<sign>(s * (a__[1] - a__[2]));
            Lane<VL> m = {a__[0].re + c * t.re, a__[0].im + c * t.im};
            a__[0]     = a__[0] + t;
            a__[1]     = m + d;
            a__[2]     = m - d;
        }
        if constexpr (radix == 4) {
            butterfly4<sign>(a__[0], a__[1], a__[2], a__[3]);
        }
        if constexpr (radix == 5) {
            const double c1{0.30901699437494742410};
            const double c2{-0.80901699437494742410};
            const double s1{0.95105651629515357212};
            const double s2{0.58778525229247312917};
            auto t1     = a__[1] + a__[4];
            auto t2     = a__[2] + a__[3];
            auto d1     = a__[1] - a__[4];
            auto d2     = a__[2] - a__[3];
            Lane<VL> m1 = {a__[0].re + c1 * t1.re + c2 * t2.re, a__[0].im + c1 * t1.im + c2 * t2.im};
            Lane<VL> m2 = {a__[0].re + c2 * t1.re + c1 * t2.re, a__[0].im + c2 * t1.im + c1 * t2.im};
            Lane<VL> n1 = {s1 * d1.re + s2 * d2.re, s1 * d1.im + s2 * d2.im};
            Lane<VL> n2 = {s2 * d1.re - s1 * d2.re, s2 * d1.im - s1 * d2.im};
            n1          = rotate<sign>(n1);
            n2          = rotate<sign>(n2);
            a__[0]      = a__[0] + t1 + t2;
            a__[1]      = m1 + n1;
            a__[2]      = m2 + n2;
            a__[3]      = m2 - n2;
            a__[4]      = m1 - n1;
        }
        if constexpr (radix == 8) {
            const double h{0.70710678118654752440};
            butterfly4<sign>(a__[0], a__[2], a__[4], a__[6]);
            butterfly4<sign>(a__[1], a__[3], a__[5], a__[7]);
            Lane<VL> e[] = {a__[0], a__[2], a__[4], a__[6]};
            Lane<VL> o[] = {a__[1], h * (a__[3] + rotate<sign>(a__[3])), rotate<sign>(a__[5]),
                            h * (rotate<sign>(a__[7]) - a__[7])};
            for (int i = 0; i < 4; i++) {
                a__[i]     = e[i] + o[i];
                a__[i + 4] = e[i] - o[i];
            }
        }
    }

    /// One pass of the self-sorting (Stockham) algorithm.
    template <int sign, int radix, int VL>
    static void
    pass(int m__, int stride__, double const* tw__, Lane<VL> const* __restrict in__, Lane<VL>* __restrict out__)
    {
        for (int p = 0; p < m__; p++) {
            auto w = tw__ + 2 * (radix - 1) * p;
            for (int q = 0; q < stride__; q++) {
                Lane<VL> a[radix];
                for (int j = 0; j < radix; j++) {
                    a[j] = in__[q + stride__ * (p + m__ * j)];
                }
                butterfly<sign, radix>(a);
                auto out = out__ + q + stride__ * radix * p;
                out[0]   = a[0];
                for (int k = 1; k < radix; k++) {
                    if (p == 0) {
                        out[stride__ * k] = a[k];
                    } else {
                        double c          = w[2 * k - 2];
                        double s          = sign * w[2 * k - 1];
                        out[stride__ * k] = {a[k].re * c - a[k].im * s, a[k].im * c + a[k].re * s};
                    }
                }
            }
        }
    }

  public:
    Lane_fft() = default;

    explicit Lane_fft(int n__)
        : n_{n__}
    {
        int m{n__};
        int num2{0};
        for (; m > 1 && m % 2 == 0; m /= 2) {
            num2++;
        }
        while (num2 > 4 || num2 == 3) {
            radix_.push_back(8);
            num2 -= 3;
        }
        for (; num2 >= 2; num2 -= 2) {
            radix_.push_back(4);
        }
        if (num2) {
            radix_.push_back(2);
        }
        for (int r : {3, 5}) {
            for (; m > 1 && m % r == 0; m /= r) {
                radix_.push_back(r);
            }
        }
        if (n__ < 1 || m != 1) {
            throw std::runtime_error("FFT length " + std::to_string(n__) + " is not a product of 2, 3 and 5");
        }

        const double twopi{6.28318530717958647693};
        int nc{n__};
        for (int r : radix_) {
            int m1 = nc / r;
            std::vector<double> t;
            for (int p = 0; p < m1; p++) {
                for (int j = 1; j < r; j++) {
                    auto phi = twopi * ((static_cast<long>(p) * j) % nc) / nc;
                    t.push_back(std::cos(phi));
                    t.push_back(std::sin(phi));
                }
            }
            twiddle_.push_back(std::move(t));
            nc = m1;
        }
    }

    int
    size() const
    {
        return n_;
    }

    /// Unscaled in-place transform with exp(sign * i * 2 * pi * j * k / n); buf has the same size as x.
    template <int sign, int VL>
    void
    execute(Lane<VL>* x__, Lane<VL>* buf__) const
    {
        auto in    = x__;
        auto out   = buf__;
        int stride = 1;
        int nc     = n_;
        for (int i = 0; i < static_cast<int>(radix_.size()); i++) {
            int r   = radix_[i];
            int m   = nc / r;
            auto tw = twiddle_[i].data();
            switch (r) {
                case 2: {
                    pass<sign, 2>(m, stride, tw, in, out);
                    break;
                }
                case 3: {
                    pass<sign, 3>(m, stride, tw, in, out);
                    break;
                }
                case 4: {
                    pass<sign, 4>(m, stride, tw, in, out);
                    break;
                }
                case 5: {
                    pass<sign, 5>(m, stride, tw, in, out);
                    break;
                }
                case 8: {
                    pass<sign, 8>(m, stride, tw, in, out);
                    break;
                }
            }
            std::swap(in, out);
            stride *= r;
            nc = m;
        }
        if (in != x__) {
            std::memcpy(static_cast<void*>(x__), in, sizeof(Lane<VL>) * n_);
        }
    }
};

} // namespace sirius::stacked

#undef SIRIUS_LANE_INLINE

#endif
