/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file fft.hpp
 *
 *  \brief Kernels for the local potential and the density.
 *
 *  Wave-functions fill only a sphere of half the box size. The native kernels never touch the empty part of the box:
 *
 *  - transform along z only the sticks (x,y) that carry plane waves (~20% of all);
 *  - transform along y only the planes x that carry sticks (~50% of all);
 *  - transform along x, multiply by the potential and transform back within one kernel.
 *
 *  Two compact buffers are used per transform: A[z, stick] and B[z, y, ix]. One application of the potential reads and
 *  writes about 3 box volumes of device memory; library transforms of the full box need about 14.
 *
 *  The one-dimensional transforms are done in place in shared memory, several lines per block. The way to real space
 *  is decimation in frequency (natural input, permuted output) and the way back is its exact adjoint, so the
 *  permutation never has to be undone; the potential is simply read at permuted positions. All blocks look up their
 *  job in a table, so one launch serves any mix of boxes.
 */

#ifndef __STACKED_GPU_FFT_HPP__
#define __STACKED_GPU_FFT_HPP__

#include "stacked/gpu/platform.hpp"

namespace sirius::stacked::gpu {

/// Number of points which a block holds in shared memory.
constexpr int fft_block_points = 2048;
/// Longest line for which tables are prepared.
constexpr int fft_max_size = 256;
/// Largest radix and number of stages.
constexpr int fft_max_radix  = 10;
constexpr int fft_max_stages = 8;

/// Tables of a one-dimensional transform.
struct Fft_line
{
    /* length, 0 if there is a prime factor larger than 5 */
    int n;
    int num_stages;
    int radix[fft_max_stages];
    /* device: exp(2 pi i k / n) */
    zc const* w;
    /* device: position after the last stage -> index of the output */
    int const* index;
};

/// Which part of the box is filled by the plane waves of a k-point.
struct Sphere
{
    int num_sticks;
    /* number of x-planes with at least one stick */
    int num_x;
    /* [z + n2 * stick] -> index of G+k or -1 */
    int const* zmap;
    /* [y + n1 * ix] -> stick or -1 */
    int const* ymap;
    /* [x] -> ix or -1 */
    int const* xmap;
};

/// A range of bands of one job.
struct Fft_piece
{
    int n0, n1, n2;
    int nspin;
    int nband;
    /* lines per block: sticks and z-planes */
    int stick_lines;
    int plane_lines;
    /* number of blocks per transform */
    int stick_blocks;
    int plane_blocks;
    int ngk;
    int64_t ld_psi;
    int64_t ld_hpsi;
    Fft_line const* line0;
    Fft_line const* line1;
    Fft_line const* line2;
    Sphere sphere;
    zc const* psi;
    zc* hpsi;
    double const* ekin;
    double const* v[4];
    /* weights of the bands and where to put their density */
    double const* weight;
    double* rho;
    zc* a;
    zc* b;
};

/* ---------------------------------------------------------------------------------------------------------------- */
/* short transforms */

/// cos(2 pi k / r) for the products of short transforms.
STACKED_CONSTEXPR double
dft_cos(int r, int k)
{
    if (r == 6) {
        return k == 1 ? 0.5 : (k == 2 ? -0.5 : 1.0);
    }
    if (r == 8) {
        return k == 1 ? 0.70710678118654752440 : (k == 2 ? 0.0 : (k == 3 ? -0.70710678118654752440 : 1.0));
    }
    if (r == 9) {
        return k == 1 ? 0.76604444311897803520
                      : (k == 2 ? 0.17364817766693034885 : (k == 4 ? -0.93969262078590838405 : 1.0));
    }
    if (r == 10) {
        return k == 1 ? 0.80901699437494742410
                      : (k == 2 ? 0.30901699437494742410
                                : (k == 3 ? -0.30901699437494742410 : (k == 4 ? -0.80901699437494742410 : 1.0)));
    }
    return 0;
}

/// sin(2 pi k / r) for the products of short transforms.
STACKED_CONSTEXPR double
dft_sin(int r, int k)
{
    if (r == 6) {
        return k == 0 ? 0.0 : 0.86602540378443864676;
    }
    if (r == 8) {
        return k == 0 ? 0.0 : (k == 2 ? 1.0 : 0.70710678118654752440);
    }
    if (r == 9) {
        return k == 1 ? 0.64278760968653932632
                      : (k == 2 ? 0.98480775301220805937 : (k == 4 ? 0.34202014332566873304 : 0.0));
    }
    if (r == 10) {
        return k == 0 ? 0.0 : ((k == 1 || k == 4) ? 0.58778525229247312917 : 0.95105651629515357212);
    }
    return 0;
}

/// Multiply by exp(S 2 pi i K / R).
template <int S, int R, int K>
STACKED_DEVICE zc
dft_twiddle(zc a)
{
    if constexpr (K == 0) {
        return a;
    } else {
        constexpr double c = dft_cos(R, K);
        constexpr double s = S * dft_sin(R, K);
        return zc{c * a.x - s * a.y, c * a.y + s * a.x};
    }
}

/// Multiply by S * i.
template <int S>
STACKED_DEVICE zc
dft_rot(zc a)
{
    return S > 0 ? zc{-a.y, a.x} : zc{a.y, -a.x};
}

/// In-place y_k = sum_j x_j exp(S 2 pi i j k / R); elements are STEP apart.
template <int S, int R, int STEP = 1>
struct Dft;

template <int S, int STEP>
struct Dft<S, 1, STEP>
{
    STACKED_DEVICE static void
    apply(zc*)
    {
    }
};

template <int S, int STEP>
struct Dft<S, 2, STEP>
{
    STACKED_DEVICE static void
    apply(zc* a)
    {
        zc t    = a[0] - a[STEP];
        a[0]    = a[0] + a[STEP];
        a[STEP] = t;
    }
};

template <int S, int STEP>
struct Dft<S, 3, STEP>
{
    STACKED_DEVICE static void
    apply(zc* a)
    {
        zc p        = a[STEP] + a[2 * STEP];
        zc m        = dft_rot<S>(0.86602540378443864676 * (a[STEP] - a[2 * STEP]));
        zc c        = a[0] - 0.5 * p;
        a[0]        = a[0] + p;
        a[STEP]     = c + m;
        a[2 * STEP] = c - m;
    }
};

template <int S, int STEP>
struct Dft<S, 4, STEP>
{
    STACKED_DEVICE static void
    apply(zc* a)
    {
        zc t0       = a[0] + a[2 * STEP];
        zc t1       = a[0] - a[2 * STEP];
        zc t2       = a[STEP] + a[3 * STEP];
        zc t3       = dft_rot<S>(a[STEP] - a[3 * STEP]);
        a[0]        = t0 + t2;
        a[STEP]     = t1 + t3;
        a[2 * STEP] = t0 - t2;
        a[3 * STEP] = t1 - t3;
    }
};

template <int S, int STEP>
struct Dft<S, 5, STEP>
{
    STACKED_DEVICE static void
    apply(zc* a)
    {
        constexpr double c1 = 0.30901699437494742410;
        constexpr double c2 = -0.80901699437494742410;
        constexpr double s1 = 0.95105651629515357212;
        constexpr double s2 = 0.58778525229247312917;
        zc p1               = a[STEP] + a[4 * STEP];
        zc p2               = a[2 * STEP] + a[3 * STEP];
        zc m1               = a[STEP] - a[4 * STEP];
        zc m2               = a[2 * STEP] - a[3 * STEP];
        zc r1               = a[0] + c1 * p1 + c2 * p2;
        zc r2               = a[0] + c2 * p1 + c1 * p2;
        zc i1               = dft_rot<S>(s1 * m1 + s2 * m2);
        zc i2               = dft_rot<S>(s2 * m1 - s1 * m2);
        a[0]                = a[0] + p1 + p2;
        a[STEP]             = r1 + i1;
        a[4 * STEP]         = r1 - i1;
        a[2 * STEP]         = r2 + i2;
        a[3 * STEP]         = r2 - i2;
    }
};

/// Product of two short transforms, R = R1 * R2.
template <int S, int R1, int R2>
struct Dft_product
{
    template <int I2, int K1>
    STACKED_DEVICE static void
    twiddle_row(zc* a)
    {
        if constexpr (K1 < R1) {
            a[I2 + R2 * K1] = dft_twiddle<S, R1 * R2, I2 * K1>(a[I2 + R2 * K1]);
            twiddle_row<I2, K1 + 1>(a);
        }
    }

    template <int I2>
    STACKED_DEVICE static void
    first(zc* a)
    {
        if constexpr (I2 < R2) {
            Dft<S, R1, R2>::apply(a + I2);
            twiddle_row<I2, 1>(a);
            first<I2 + 1>(a);
        }
    }

    STACKED_DEVICE static void
    apply(zc* a)
    {
        first<0>(a);
        STACKED_UNROLL
        for (int k1 = 0; k1 < R1; k1++) {
            Dft<S, R2, 1>::apply(a + R2 * k1);
        }
        /* now the element k1 + R1 * k2 of the result is found at k2 + R2 * k1 */
        zc t[R1 * R2];
        STACKED_UNROLL
        for (int k1 = 0; k1 < R1; k1++) {
            STACKED_UNROLL
            for (int k2 = 0; k2 < R2; k2++) {
                t[k1 + R1 * k2] = a[k2 + R2 * k1];
            }
        }
        STACKED_UNROLL
        for (int k = 0; k < R1 * R2; k++) {
            a[k] = t[k];
        }
    }
};

template <int S>
struct Dft<S, 6, 1> : public Dft_product<S, 3, 2>
{
};

template <int S>
struct Dft<S, 8, 1> : public Dft_product<S, 4, 2>
{
};

template <int S>
struct Dft<S, 9, 1> : public Dft_product<S, 3, 3>
{
};

template <int S>
struct Dft<S, 10, 1> : public Dft_product<S, 5, 2>
{
};

/// Call f with the radix as a compile-time constant.
template <typename F>
STACKED_DEVICE void
with_radix(int radix, F&& f)
{
    switch (radix) {
        case 1: {
            f(std::integral_constant<int, 1>{});
            break;
        }
        case 2: {
            f(std::integral_constant<int, 2>{});
            break;
        }
        case 3: {
            f(std::integral_constant<int, 3>{});
            break;
        }
        case 4: {
            f(std::integral_constant<int, 4>{});
            break;
        }
        case 5: {
            f(std::integral_constant<int, 5>{});
            break;
        }
        case 6: {
            f(std::integral_constant<int, 6>{});
            break;
        }
        case 8: {
            f(std::integral_constant<int, 8>{});
            break;
        }
        case 9: {
            f(std::integral_constant<int, 9>{});
            break;
        }
        case 10: {
            f(std::integral_constant<int, 10>{});
            break;
        }
        default: {
            break;
        }
    }
}

/// Length of the sub-transforms at the beginning of a stage.
STACKED_DEVICE int
stage_length(Fft_line const& f, int stage)
{
    int len = f.n;
    for (int i = 0; i < stage; i++) {
        len /= f.radix[i];
    }
    return len;
}

/// One stage of decimation in frequency.
/** The first stage takes its input from load(line, index), the last stage gives its output to store(line, index).
 *  LINE_FAST: neighbouring threads work on neighbouring lines (otherwise on neighbouring elements of one line).
 *  This decides if the accesses to the device memory are consecutive. */
template <int S, bool LINE_FAST, int T, typename Load, typename Store>
STACKED_DEVICE void
fft_stage(Fft_line const& f, int stage, int tid, int num_lines, zc* shm, Load&& load, Store&& store)
{
    int const n      = f.n;
    int const len    = stage_length(f, stage);
    bool const first = (stage == 0);
    bool const last  = (stage == f.num_stages - 1);

    with_radix(f.radix[stage], [&](auto r) {
        constexpr int R = decltype(r)::value;
        int const m     = len / R;
        int const nb    = n / R;
        int const count = nb * num_lines;
        for (int t = tid; t < count; t += T) {
            int const line = LINE_FAST ? t % num_lines : t / nb;
            int const k    = LINE_FAST ? t / num_lines : t % nb;
            int const j    = k % m;
            int const base = (k / m) * len + j;
            zc a[R];
            STACKED_UNROLL
            for (int q = 0; q < R; q++) {
                a[q] = first ? load(line, base + m * q) : shm[line + num_lines * (base + m * q)];
            }
            Dft<S, R>::apply(a);
            if (!last) {
                STACKED_UNROLL
                for (int q = 1; q < R; q++) {
                    zc w = f.w[j * q * (n / len)];
                    a[q] = a[q] * (S > 0 ? w : conj(w));
                }
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    shm[line + num_lines * (base + m * q)] = a[q];
                }
            } else {
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    store(line, f.index[base + q], a[q]);
                }
            }
        }
    });
}

/// Adjoint of fft_stage<+1>: decimation in time with the opposite sign.
template <int T, typename Store>
STACKED_DEVICE void
fft_stage_back(Fft_line const& f, int stage, int tid, int num_lines, zc* shm, Store&& store)
{
    int const n   = f.n;
    int const len = stage_length(f, stage);

    with_radix(f.radix[stage], [&](auto r) {
        constexpr int R = decltype(r)::value;
        int const m     = len / R;
        int const nb    = n / R;
        int const count = nb * num_lines;
        for (int t = tid; t < count; t += T) {
            int const line = t % num_lines;
            int const k    = t / num_lines;
            int const j    = k % m;
            int const base = (k / m) * len + j;
            zc a[R];
            a[0] = shm[line + num_lines * base];
            STACKED_UNROLL
            for (int q = 1; q < R; q++) {
                a[q] = shm[line + num_lines * (base + m * q)] * conj(f.w[j * q * (n / len)]);
            }
            Dft<-1, R>::apply(a);
            STACKED_UNROLL
            for (int q = 0; q < R; q++) {
                if (stage == 0) {
                    store(line, base + m * q, a[q]);
                } else {
                    shm[line + num_lines * (base + m * q)] = a[q];
                }
            }
        }
    });
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* native kernels */

enum class fft_step
{
    /* psi(G) -> A */
    z_to_real,
    /* A -> B */
    y_to_real,
    /* B -> A */
    y_to_recip,
    /* A -> hpsi(G) */
    z_to_recip
};

/// Transformations along y and z. A block works on several lines of one band.
template <fft_step STEP>
struct Fft_yz_kernel
{
    static constexpr int num_threads = 128;

    Fft_piece const* pieces;
    int const* prefix;
    int num_pieces;

    struct State
    {
        Fft_piece p;
        /* band and spin component */
        int ib;
        int is;
        /* first line, number of lines, x-plane */
        int first;
        int num;
        int ix;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i = find_job(prefix, num_pieces, block);
        s.p   = pieces[i];
        block -= prefix[i];
        constexpr bool z_step = (STEP == fft_step::z_to_real || STEP == fft_step::z_to_recip);
        int nb                = z_step ? s.p.stick_blocks : s.p.plane_blocks * s.p.sphere.num_x;
        int c                 = block / nb;
        block %= nb;
        s.ib = c / s.p.nspin;
        s.is = c % s.p.nspin;
        if (z_step) {
            s.ix    = 0;
            s.first = block * s.p.stick_lines;
            s.num   = s.p.sphere.num_sticks - s.first;
            s.num   = s.num < s.p.stick_lines ? s.num : s.p.stick_lines;
        } else {
            s.ix    = block / s.p.plane_blocks;
            s.first = (block % s.p.plane_blocks) * s.p.plane_lines;
            s.num   = s.p.n2 - s.first;
            s.num   = s.num < s.p.plane_lines ? s.num : s.p.plane_lines;
        }
        return z_step ? s.p.line2->num_stages : s.p.line1->num_stages;
    }

    STACKED_DEVICE void
    phase(int stage, int tid, State const& s, void* shm__) const
    {
        zc* shm              = static_cast<zc*>(shm__);
        Fft_piece const& p   = s.p;
        int64_t const n2     = p.n2;
        int64_t const n1     = p.n1;
        int const c          = s.is + p.nspin * s.ib;
        zc* a                = p.a + n2 * p.sphere.num_sticks * c;
        zc* b                = p.b + n2 * n1 * p.sphere.num_x * c;
        constexpr int T      = num_threads;

        if constexpr (STEP == fft_step::z_to_real) {
            zc const* psi = p.psi + p.ld_psi * s.ib + static_cast<int64_t>(p.ngk) * s.is;
            fft_stage<1, false, T>(
                    *p.line2, stage, tid, s.num, shm,
                    [&](int line, int z) {
                        int ig = p.sphere.zmap[z + n2 * (s.first + line)];
                        return ig < 0 ? zc{0, 0} : psi[ig];
                    },
                    [&](int line, int z, zc val) { a[z + n2 * (s.first + line)] = val; });
        }
        if constexpr (STEP == fft_step::y_to_real) {
            int const* ymap = p.sphere.ymap + n1 * s.ix;
            fft_stage<1, true, T>(
                    *p.line1, stage, tid, s.num, shm,
                    [&](int line, int y) {
                        int is = ymap[y];
                        return is < 0 ? zc{0, 0} : a[s.first + line + n2 * is];
                    },
                    [&](int line, int y, zc val) { b[s.first + line + n2 * (y + n1 * s.ix)] = val; });
        }
        if constexpr (STEP == fft_step::y_to_recip) {
            int const* ymap = p.sphere.ymap + n1 * s.ix;
            fft_stage<-1, true, T>(
                    *p.line1, stage, tid, s.num, shm,
                    [&](int line, int y) { return b[s.first + line + n2 * (y + n1 * s.ix)]; },
                    [&](int line, int y, zc val) {
                        int is = ymap[y];
                        if (is >= 0) {
                            a[s.first + line + n2 * is] = val;
                        }
                    });
        }
        if constexpr (STEP == fft_step::z_to_recip) {
            zc const* psi      = p.psi + p.ld_psi * s.ib + static_cast<int64_t>(p.ngk) * s.is;
            zc* hpsi           = p.hpsi + p.ld_hpsi * s.ib + static_cast<int64_t>(p.ngk) * s.is;
            double const scale = 1.0 / (static_cast<double>(p.n0) * p.n1 * p.n2);
            fft_stage<-1, false, T>(
                    *p.line2, stage, tid, s.num, shm, [&](int line, int z) { return a[z + n2 * (s.first + line)]; },
                    [&](int line, int z, zc val) {
                        int ig = p.sphere.zmap[z + n2 * (s.first + line)];
                        if (ig >= 0) {
                            hpsi[ig] = scale * val + p.ekin[ig] * psi[ig];
                        }
                    });
        }
    }
};

/// Transform along x, multiply by the potential, transform back. B is updated in place.
template <int NSPIN>
struct Fft_x_local_kernel
{
    static constexpr int num_threads = 128;

    Fft_piece const* pieces;
    int const* prefix;
    int num_pieces;

    struct State
    {
        Fft_piece p;
        int ib;
        int y;
        int first;
        int num;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i = find_job(prefix, num_pieces, block);
        s.p   = pieces[i];
        block -= prefix[i];
        int nb = s.p.plane_blocks * s.p.n1;
        s.ib   = block / nb;
        block %= nb;
        s.y     = block / s.p.plane_blocks;
        s.first = (block % s.p.plane_blocks) * s.p.plane_lines;
        s.num   = s.p.n2 - s.first;
        s.num   = s.num < s.p.plane_lines ? s.num : s.p.plane_lines;
        return 2 * s.p.line0->num_stages - 1;
    }

    STACKED_DEVICE void
    phase(int ph, int tid, State const& s, void* shm__) const
    {
        zc* shm            = static_cast<zc*>(shm__);
        Fft_piece const& p = s.p;
        Fft_line const& f  = *p.line0;
        int64_t const n2   = p.n2;
        int64_t const n1   = p.n1;
        int64_t const nbuf = n2 * n1 * p.sphere.num_x;
        /* element [0, ix = 0] of this set of lines */
        zc* b              = p.b + nbuf * NSPIN * s.ib + s.first + n2 * s.y;
        int const last     = f.num_stages - 1;
        constexpr int T    = num_threads;

        auto load = [&](int is, int line, int x) {
            int ix = p.sphere.xmap[x];
            return ix < 0 ? zc{0, 0} : b[line + n2 * n1 * ix + nbuf * is];
        };
        auto store = [&](int is, int line, int x, zc val) {
            int ix = p.sphere.xmap[x];
            if (ix >= 0) {
                b[line + n2 * n1 * ix + nbuf * is] = val;
            }
        };

        if (ph < last) {
            for (int is = 0; is < NSPIN; is++) {
                fft_stage<1, true, T>(
                        f, ph, tid, s.num, shm + fft_block_points * is,
                        [&](int line, int x) { return load(is, line, x); }, [](int, int, zc) {});
            }
        } else if (ph > last) {
            for (int is = 0; is < NSPIN; is++) {
                fft_stage_back<T>(f, 2 * last - ph, tid, s.num, shm + fft_block_points * is,
                                  [&](int line, int x, zc val) { store(is, line, x, val); });
            }
        } else {
            /* the last stage to real space and the first stage back have the same elements in hand */
            int const n   = f.n;
            int const num = s.num;
            with_radix(f.radix[last], [&](auto r) {
                constexpr int R = decltype(r)::value;
                int const nb    = n / R;
                int const count = nb * num;
                for (int t = tid; t < count; t += T) {
                    int const line = t / nb;
                    int const base = (t % nb) * R;
                    zc a[NSPIN][R];
                    STACKED_UNROLL
                    for (int is = 0; is < NSPIN; is++) {
                        STACKED_UNROLL
                        for (int q = 0; q < R; q++) {
                            a[is][q] = last == 0 ? load(is, line, base + q)
                                                 : shm[fft_block_points * is + line + num * (base + q)];
                        }
                        Dft<1, R>::apply(a[is]);
                    }
                    int64_t const r0 = p.n0 * (s.y + n1 * (s.first + line));
                    STACKED_UNROLL
                    for (int q = 0; q < R; q++) {
                        int64_t const ir = r0 + f.index[base + q];
                        if constexpr (NSPIN == 1) {
                            a[0][q] = p.v[0][ir] * a[0][q];
                        } else {
                            zc const up = a[0][q];
                            zc const dn = a[1][q];
                            double const vx = p.v[2][ir];
                            double const vy = p.v[3][ir];
                            a[0][q]         = p.v[0][ir] * up + zc{vx, -vy} * dn;
                            a[1][q]         = p.v[1][ir] * dn + zc{vx, vy} * up;
                        }
                    }
                    STACKED_UNROLL
                    for (int is = 0; is < NSPIN; is++) {
                        Dft<-1, R>::apply(a[is]);
                        STACKED_UNROLL
                        for (int q = 0; q < R; q++) {
                            if (last == 0) {
                                store(is, line, base + q, a[is][q]);
                            } else {
                                shm[fft_block_points * is + line + num * (base + q)] = a[is][q];
                            }
                        }
                    }
                }
            });
        }
    }
};

/// Transform along x and add up the density of all bands of a piece.
/** The sum goes to a separate array per piece. They are added to the final density in the order of jobs by
 *  Rho_sum_kernel: there are no races, no atomics and the result does not depend on what else is in the batch. */
template <int NSPIN>
struct Fft_x_density_kernel
{
    static constexpr int num_threads = 128;

    Fft_piece const* pieces;
    int const* prefix;
    int num_pieces;

    struct State
    {
        Fft_piece p;
        int y;
        int first;
        int num;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i = find_job(prefix, num_pieces, block);
        s.p   = pieces[i];
        block -= prefix[i];
        s.y     = block / s.p.plane_blocks;
        s.first = (block % s.p.plane_blocks) * s.p.plane_lines;
        s.num   = s.p.n2 - s.first;
        s.num   = s.num < s.p.plane_lines ? s.num : s.p.plane_lines;
        return s.p.line0->num_stages * s.p.nband;
    }

    STACKED_DEVICE void
    phase(int ph, int tid, State const& s, void* shm__) const
    {
        zc* shm            = static_cast<zc*>(shm__);
        Fft_piece const& p = s.p;
        Fft_line const& f  = *p.line0;
        int64_t const n2   = p.n2;
        int64_t const n1   = p.n1;
        int64_t const nbuf = n2 * n1 * p.sphere.num_x;
        int const last     = f.num_stages - 1;
        int const ib       = ph / f.num_stages;
        int const stage    = ph % f.num_stages;
        zc const* b        = p.b + nbuf * NSPIN * ib + s.first + n2 * s.y;
        /* running sum of the density */
        double* sum        = reinterpret_cast<double*>(shm + fft_block_points * NSPIN);
        constexpr int T    = num_threads;

        auto load = [&](int is, int line, int x) {
            int ix = p.sphere.xmap[x];
            return ix < 0 ? zc{0, 0} : b[line + n2 * n1 * ix + nbuf * is];
        };

        if (stage < last) {
            for (int is = 0; is < NSPIN; is++) {
                fft_stage<1, true, T>(
                        f, stage, tid, s.num, shm + fft_block_points * is,
                        [&](int line, int x) { return load(is, line, x); }, [](int, int, zc) {});
            }
            return;
        }
        double const w    = p.weight[ib];
        bool const save   = (ib == p.nband - 1);
        int64_t const nr  = static_cast<int64_t>(p.n0) * n1 * n2;
        int const num     = s.num;
        int const n       = f.n;
        with_radix(f.radix[last], [&](auto r) {
            constexpr int R = decltype(r)::value;
            int const nb    = n / R;
            int const count = nb * num;
            for (int t = tid; t < count; t += T) {
                int const line = t / nb;
                int const base = (t % nb) * R;
                zc a[NSPIN][R];
                STACKED_UNROLL
                for (int is = 0; is < NSPIN; is++) {
                    STACKED_UNROLL
                    for (int q = 0; q < R; q++) {
                        a[is][q] =
                                last == 0 ? load(is, line, base + q) : shm[fft_block_points * is + line + num * (base + q)];
                    }
                    Dft<1, R>::apply(a[is]);
                }
                int64_t const r0 = p.n0 * (s.y + n1 * (s.first + line));
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    int const pos    = line + num * (base + q);
                    int64_t const ir = r0 + f.index[base + q];
                    double d[NSPIN * NSPIN];
                    d[0] = w * norm2(a[0][q]);
                    if constexpr (NSPIN == 2) {
                        zc const c = a[0][q] * conj(a[1][q]);
                        d[1]       = w * norm2(a[1][q]);
                        d[2]       = 2 * w * c.x;
                        d[3]       = -2 * w * c.y;
                    }
                    STACKED_UNROLL
                    for (int i = 0; i < NSPIN * NSPIN; i++) {
                        if (ib > 0) {
                            d[i] += sum[pos + fft_block_points * i];
                        }
                        if (save) {
                            p.rho[ir + nr * i] = d[i];
                        } else {
                            sum[pos + fft_block_points * i] = d[i];
                        }
                    }
                }
            }
        });
    }
};

/// Shared memory of the density kernel in complex numbers: wave-functions and running sums.
template <int NSPIN>
constexpr int fft_density_shared = fft_block_points * NSPIN + fft_block_points * NSPIN * NSPIN / 2;

/* ---------------------------------------------------------------------------------------------------------------- */
/* sum of the densities of pieces */

struct Rho_task
{
    double* rho;
    int64_t size;
    /* range in the list of terms */
    int first;
    int count;
};

/// rho += terms, always in the order of the list.
struct Rho_sum_kernel
{
    static constexpr int num_threads  = 128;
    static constexpr int block_points = 4096;

    Rho_task const* tasks;
    int const* prefix;
    int num_tasks;
    double const* const* terms;

    struct State
    {
        Rho_task t;
        int64_t first;
        int num;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i           = find_job(prefix, num_tasks, block);
        s.t             = tasks[i];
        s.first         = static_cast<int64_t>(block - prefix[i]) * block_points;
        int64_t const m = s.t.size - s.first;
        s.num           = m < block_points ? static_cast<int>(m) : block_points;
        return 1;
    }

    STACKED_DEVICE void
    phase(int, int tid, State const& s, void*) const
    {
        for (int i = tid; i < s.num; i += num_threads) {
            double r = s.t.rho[s.first + i];
            for (int k = 0; k < s.t.count; k++) {
                r += terms[s.t.first + k][s.first + i];
            }
            s.t.rho[s.first + i] = r;
        }
    }
};

/* ---------------------------------------------------------------------------------------------------------------- */
/* kernels around the library transforms of full boxes */

/// A range of bands of one job for library transforms.
struct Box_piece
{
    int64_t nr;
    int nspin;
    int nband;
    int ngk;
    int64_t ld_psi;
    int64_t ld_hpsi;
    int const* box_index;
    zc const* psi;
    zc* hpsi;
    double const* ekin;
    double const* v[4];
    double const* weight;
    double* rho;
    /* [nr, nspin, nband] */
    zc* box;
};

enum class box_step
{
    /* box = psi (box is zero before) */
    scatter,
    /* box = v * box */
    multiply,
    /* hpsi = box / nr + ekin * psi */
    gather,
    /* rho = sum w |box|^2 */
    density
};

/// One block works on a segment of points of one band; in case of density of all bands.
template <box_step STEP>
struct Box_kernel
{
    static constexpr int num_threads  = 128;
    static constexpr int block_points = 4096;

    Box_piece const* pieces;
    int const* prefix;
    int num_pieces;

    struct State
    {
        Box_piece p;
        int ib;
        int64_t first;
        int64_t end;
    };

    STACKED_DEVICE static int64_t
    num_points(Box_piece const& p)
    {
        return (STEP == box_step::scatter || STEP == box_step::gather) ? p.ngk : p.nr;
    }

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i = find_job(prefix, num_pieces, block);
        s.p   = pieces[i];
        block -= prefix[i];
        int64_t n = num_points(s.p);
        int nb    = static_cast<int>((n + block_points - 1) / block_points);
        s.ib      = block / nb;
        s.first   = static_cast<int64_t>(block % nb) * block_points;
        s.end     = s.first + block_points < n ? s.first + block_points : n;
        return 1;
    }

    STACKED_DEVICE void
    phase(int, int tid, State const& s, void*) const
    {
        Box_piece const& p = s.p;
        zc* box            = p.box + p.nr * p.nspin * s.ib;
        for (int64_t i = s.first + tid; i < s.end; i += num_threads) {
            if constexpr (STEP == box_step::scatter) {
                for (int is = 0; is < p.nspin; is++) {
                    box[p.box_index[i] + p.nr * is] = p.psi[p.ld_psi * s.ib + static_cast<int64_t>(p.ngk) * is + i];
                }
            }
            if constexpr (STEP == box_step::multiply) {
                if (p.nspin == 1) {
                    box[i] = p.v[0][i] * box[i];
                } else {
                    zc const up     = box[i];
                    zc const dn     = box[i + p.nr];
                    double const vx = p.v[2][i];
                    double const vy = p.v[3][i];
                    box[i]          = p.v[0][i] * up + zc{vx, -vy} * dn;
                    box[i + p.nr]   = p.v[1][i] * dn + zc{vx, vy} * up;
                }
            }
            if constexpr (STEP == box_step::gather) {
                for (int is = 0; is < p.nspin; is++) {
                    int64_t const j = static_cast<int64_t>(p.ngk) * is + i;
                    p.hpsi[p.ld_hpsi * s.ib + j] =
                            (1.0 / p.nr) * box[p.box_index[i] + p.nr * is] + p.ekin[i] * p.psi[p.ld_psi * s.ib + j];
                }
            }
            if constexpr (STEP == box_step::density) {
                double d[4] = {0, 0, 0, 0};
                for (int ib = 0; ib < p.nband; ib++) {
                    double const w = p.weight[ib];
                    zc const up    = p.box[i + p.nr * p.nspin * ib];
                    d[0] += w * norm2(up);
                    if (p.nspin == 2) {
                        zc const dn = p.box[i + p.nr * (p.nspin * ib + 1)];
                        zc const c  = up * conj(dn);
                        d[1] += w * norm2(dn);
                        d[2] += 2 * w * c.x;
                        d[3] -= 2 * w * c.y;
                    }
                }
                for (int k = 0; k < p.nspin * p.nspin; k++) {
                    p.rho[i + p.nr * k] = d[k];
                }
            }
        }
    }
};

} // namespace sirius::stacked::gpu

#endif
