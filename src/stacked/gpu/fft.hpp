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
 *  There are two sets of kernels:
 *
 *  - planes: a block holds a whole plane (x,y) in shared memory and makes there the transforms along y and x, the
 *    product with the potential and the way back. Only the sticks A[stick, z] go through the device memory: about 0.8
 *    box volumes are read and written for one application of the potential;
 *  - lines: for large boxes, each direction is a kernel of its own. Two compact buffers are used per transform:
 *    A[z, stick] and B[z, y, ix], which makes about 3 box volumes. Library transforms of the full box need about 14.
 *
 *  Reading of the device memory takes hundreds of cycles, but many reads can be on their way. Therefore a thread first
 *  reads all indices which it needs, then all elements, and there is no branch in between.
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

/// One stage of a transform of length n.
struct Fft_stage
{
    int radix;
    /* length of the sub-transforms at the beginning of the stage, the same after it, n / length */
    int length;
    int m;
    int step;
    /* number of short transforms per line */
    int count;
    /* see divide() */
    unsigned int inv_m;
};

/// Tables of a one-dimensional transform.
struct Fft_line
{
    /* length, 0 if there is a prime factor larger than 5 */
    int n;
    int num_stages;
    Fft_stage stage[fft_max_stages];
    /* device: exp(2 pi i k / n) */
    zc const* w;
    /* device: position after the last stage -> index of the output */
    int const* index;
};

/// Sticks of a column x = const: y0, y0 + 1, ... (periodic) are the sticks stick, stick + 1, ...
struct alignas(16) Fft_column
{
    int stick;
    int y0;
    int num;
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
    /* [ix] -> x */
    int const* xlist;
    /* [x] -> x or -1 */
    int const* xself;
    /* the columns are x0, x0 + 1, ... in a periodic sense; false if there are holes in between or in a column */
    bool compact;
    int x0;
    /* [ix], ix counts from x0 */
    Fft_column const* columns;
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
    /* kernels for planes: distance between lines along x in shared memory, see divide(), an element which is zero */
    int width;
    unsigned int inv_num_x;
    unsigned int inv_n1;
    zc const* zero;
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

/// Number for divide(); zero stands for the division by one.
STACKED_CONSTEXPR unsigned int
reciprocal(int d)
{
    return 0xffffffffu / static_cast<unsigned int>(d) + 1u;
}

/// i / d without a division, exact if i * d < 2^32.
STACKED_DEVICE int
divide(int i, unsigned int inv)
{
    return inv == 0 ? i : static_cast<int>((static_cast<uint64_t>(static_cast<unsigned int>(i)) * inv) >> 32);
}

/// Read a[i] or take zero if i is negative. There is no branch: it would hold up the reads behind it.
STACKED_DEVICE zc
read_or_zero(zc const* a, int i)
{
    zc const z = a[i < 0 ? 0 : i];
    return zc{i < 0 ? 0.0 : z.x, i < 0 ? 0.0 : z.y};
}

/// Place of a set of lines in shared memory.
/** Distances which are odd numbers let 32 neighbouring threads reach different banks of the memory. */
struct Line_layout
{
    /* distance between elements of a line and between lines */
    int element;
    int line;
    /* if given: the position of the line is taken from this table */
    int const* map;

    STACKED_DEVICE int
    first(int i) const
    {
        return map ? map[i] : line * i;
    }
};

/// One stage of decimation in frequency.
/** The first stage takes its input from in, the last stage gives its output to out:
 *   - find(line, index) returns an integer, it may read tables;
 *   - get(i) and put(i, value) access the element with this integer.
 *  With KEEP the result of the last stage stays in shared memory in permuted order.
 *  LINE_FAST: neighbouring threads work on neighbouring lines (otherwise on neighbouring elements of one line).
 *  This decides if the accesses to the device memory are consecutive. */
template <int S, bool LINE_FAST, bool KEEP, int T, typename In, typename Out>
STACKED_DEVICE void
fft_stage(Fft_line const& f, int stage, int tid, int num_lines, zc* shm, Line_layout const& layout, In const& in,
          Out const& out)
{
    Fft_stage const g = f.stage[stage];
    bool const first  = (stage == 0);
    bool const last   = (stage == f.num_stages - 1);

    with_radix(g.radix, [&](auto r) {
        constexpr int R        = decltype(r)::value;
        int const count        = g.count * num_lines;
        int const fast         = LINE_FAST ? num_lines : g.count;
        unsigned int const inv = reciprocal(fast);
        for (int t = tid; t < count; t += T) {
            int const slow = divide(t, inv);
            int const line = LINE_FAST ? t - slow * fast : slow;
            int const k    = LINE_FAST ? slow : t - slow * fast;
            int const sub  = divide(k, g.inv_m);
            int const j    = k - sub * g.m;
            int const base = sub * g.length + j;
            zc* const p    = shm + layout.first(line);
            zc a[R];
            if (first) {
                int h[R];
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    h[q] = in.find(line, base + g.m * q);
                }
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    a[q] = in.get(h[q]);
                }
            } else {
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    a[q] = p[layout.element * (base + g.m * q)];
                }
            }
            Dft<S, R>::apply(a);
            if (!last) {
                zc w[R];
                STACKED_UNROLL
                for (int q = 1; q < R; q++) {
                    w[q] = f.w[j * q * g.step];
                }
                STACKED_UNROLL
                for (int q = 1; q < R; q++) {
                    a[q] = a[q] * (S > 0 ? w[q] : conj(w[q]));
                }
            }
            if (!last || KEEP) {
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    p[layout.element * (base + g.m * q)] = a[q];
                }
            } else {
                int h[R];
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    h[q] = f.index[base + q];
                }
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    h[q] = out.find(line, h[q]);
                }
                out.put(h, a);
            }
        }
    });
}

/// Adjoint of fft_stage<+1>: decimation in time with the opposite sign; the last step (stage 0) gives its output to out.
template <int T, typename Out>
STACKED_DEVICE void
fft_stage_back(Fft_line const& f, int stage, int tid, int num_lines, zc* shm, Line_layout const& layout, Out const& out)
{
    Fft_stage const g = f.stage[stage];

    with_radix(g.radix, [&](auto r) {
        constexpr int R        = decltype(r)::value;
        int const count        = g.count * num_lines;
        unsigned int const inv = reciprocal(num_lines);
        for (int t = tid; t < count; t += T) {
            int const k    = divide(t, inv);
            int const line = t - k * num_lines;
            int const sub  = divide(k, g.inv_m);
            int const j    = k - sub * g.m;
            int const base = sub * g.length + j;
            zc* const p    = shm + layout.first(line);
            zc a[R];
            zc w[R];
            STACKED_UNROLL
            for (int q = 1; q < R; q++) {
                w[q] = f.w[j * q * g.step];
            }
            STACKED_UNROLL
            for (int q = 0; q < R; q++) {
                a[q] = p[layout.element * (base + g.m * q)];
            }
            STACKED_UNROLL
            for (int q = 1; q < R; q++) {
                a[q] = a[q] * conj(w[q]);
            }
            Dft<-1, R>::apply(a);
            if (stage == 0) {
                int h[R];
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    h[q] = out.find(line, base + g.m * q);
                }
                out.put(h, a);
            } else {
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    p[layout.element * (base + g.m * q)] = a[q];
                }
            }
        }
    });
}

/// Nothing to read or write.
struct No_access
{
    STACKED_DEVICE int
    find(int, int) const
    {
        return -1;
    }
    STACKED_DEVICE zc
    get(int) const
    {
        return zc{0, 0};
    }
    template <int R>
    STACKED_DEVICE void
    put(int const (&)[R], zc const (&)[R]) const
    {
    }
};

/// Array with the element (line, index) at offset + line * i + index * j.
struct Regular_access
{
    zc* a;
    int offset;
    int line;
    int element;

    STACKED_DEVICE int
    find(int l, int i) const
    {
        return offset + line * l + element * i;
    }
    STACKED_DEVICE zc
    get(int i) const
    {
        return a[i];
    }
    template <int R>
    STACKED_DEVICE void
    put(int const (&h)[R], zc const (&v)[R]) const
    {
        STACKED_UNROLL
        for (int q = 0; q < R; q++) {
            a[h[q]] = v[q];
        }
    }
};

/// Array of which some lines along the direction of the transform do not exist.
/** The element is at offset + line * l + distance * map[map_line * l + index]. */
struct Sparse_access
{
    zc* a;
    int const* map;
    int map_line;
    int offset;
    int line;
    int distance;

    STACKED_DEVICE int
    find(int l, int i) const
    {
        int const k = map[map_line * l + i];
        return k < 0 ? -1 : offset + line * l + distance * k;
    }
    STACKED_DEVICE zc
    get(int i) const
    {
        return read_or_zero(a, i);
    }
    template <int R>
    STACKED_DEVICE void
    put(int const (&h)[R], zc const (&v)[R]) const
    {
        STACKED_UNROLL
        for (int q = 0; q < R; q++) {
            if (h[q] >= 0) {
                a[h[q]] = v[q];
            }
        }
    }
};

/// Result of H: kinetic energy is added.
struct Hpsi_access
{
    zc* hpsi;
    zc const* psi;
    double const* ekin;
    double scale;
    /* [z + n2 * line] -> index of G+k or -1 */
    int const* map;
    int n2;

    STACKED_DEVICE int
    find(int l, int i) const
    {
        return map[n2 * l + i];
    }
    template <int R>
    STACKED_DEVICE void
    put(int const (&h)[R], zc const (&v)[R]) const
    {
        zc p[R];
        double e[R];
        STACKED_UNROLL
        for (int q = 0; q < R; q++) {
            int const i = h[q] < 0 ? 0 : h[q];
            p[q]        = psi[i];
            e[q]        = ekin[i];
        }
        STACKED_UNROLL
        for (int q = 0; q < R; q++) {
            if (h[q] >= 0) {
                hpsi[h[q]] = scale * v[q] + e[q] * p[q];
            }
        }
    }
};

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
/** PLANES: the buffer A has the order [stick, z] instead of [z, stick]. */
template <fft_step STEP, bool PLANES = false>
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
        zc* shm            = static_cast<zc*>(shm__);
        Fft_piece const& p = s.p;
        int const n2       = p.n2;
        int const n1       = p.n1;
        int const c        = s.is + p.nspin * s.ib;
        int const ns       = p.sphere.num_sticks;
        zc* a              = p.a + static_cast<int64_t>(n2) * ns * c;
        zc* b              = p.b + static_cast<int64_t>(n2) * n1 * p.sphere.num_x * c;
        constexpr int T    = num_threads;
        /* neighbouring lines are neighbours in shared memory */
        Line_layout const layout{s.num | 1, 1, nullptr};

        if constexpr (STEP == fft_step::z_to_real || STEP == fft_step::z_to_recip) {
            int64_t const c0 = static_cast<int64_t>(p.ngk) * s.is;
            zc const* psi    = p.psi + p.ld_psi * s.ib + c0;
            int const* zmap  = p.sphere.zmap + static_cast<int64_t>(n2) * s.first;
            Regular_access const sticks =
                    PLANES ? Regular_access{a, s.first, 1, ns} : Regular_access{a, n2 * s.first, n2, 1};
            /* neighbouring threads should access neighbouring elements of the device memory */
            bool const first = (stage == 0);
            if constexpr (STEP == fft_step::z_to_real) {
                Sparse_access const in{const_cast<zc*>(psi), zmap, n2, 0, 0, 1};
                if (first || !PLANES) {
                    fft_stage<1, false, false, T>(*p.line2, stage, tid, s.num, shm, layout, in, sticks);
                } else {
                    fft_stage<1, true, false, T>(*p.line2, stage, tid, s.num, shm, layout, in, sticks);
                }
            } else {
                Hpsi_access const out{p.hpsi + p.ld_hpsi * s.ib + c0,
                                      psi,
                                      p.ekin,
                                      1.0 / (static_cast<double>(p.n0) * p.n1 * p.n2),
                                      zmap,
                                      n2};
                if (first && PLANES) {
                    fft_stage<-1, true, false, T>(*p.line2, stage, tid, s.num, shm, layout, sticks, out);
                } else {
                    fft_stage<-1, false, false, T>(*p.line2, stage, tid, s.num, shm, layout, sticks, out);
                }
            }
        } else {
            int const* ymap = p.sphere.ymap + n1 * s.ix;
            Sparse_access const sticks{a, ymap, 0, s.first, 1, n2};
            Regular_access const lines{b + static_cast<int64_t>(n2) * n1 * s.ix, s.first, 1, n2};
            if constexpr (STEP == fft_step::y_to_real) {
                fft_stage<1, true, false, T>(*p.line1, stage, tid, s.num, shm, layout, sticks, lines);
            } else {
                fft_stage<-1, true, false, T>(*p.line1, stage, tid, s.num, shm, layout, lines, sticks);
            }
        }
    }
};

/// Multiply a wave-function in R points by the potential.
template <int NSPIN, int R>
STACKED_DEVICE void
apply_potential(double const* const* v, int64_t const (&ir)[R], zc (&a)[NSPIN][R])
{
    double u[NSPIN * NSPIN][R];
    STACKED_UNROLL
    for (int i = 0; i < NSPIN * NSPIN; i++) {
        STACKED_UNROLL
        for (int q = 0; q < R; q++) {
            u[i][q] = v[i][ir[q]];
        }
    }
    STACKED_UNROLL
    for (int q = 0; q < R; q++) {
        if constexpr (NSPIN == 1) {
            a[0][q] = u[0][q] * a[0][q];
        } else {
            zc const up = a[0][q];
            zc const dn = a[1][q];
            a[0][q]     = u[0][q] * up + zc{u[2][q], -u[3][q]} * dn;
            a[1][q]     = u[1][q] * dn + zc{u[2][q], u[3][q]} * up;
        }
    }
}

/// Density of one band in R points: add what is in sum, put the result there or to the device memory.
template <int NSPIN, int R>
STACKED_DEVICE void
add_to_density(double w, zc const (&a)[NSPIN][R], bool first, bool save, double* const (&sum)[R], int sum_size,
               double* rho, int64_t nr, int64_t const (&ir)[R])
{
    STACKED_UNROLL
    for (int q = 0; q < R; q++) {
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
            if (!first) {
                d[i] += sum[q][sum_size * i];
            }
            if (save) {
                rho[ir[q] + nr * i] = d[i];
            } else {
                sum[q][sum_size * i] = d[i];
            }
        }
    }
}

/// Transform lines along x, multiply by the potential, transform back: phase ph of 2 * num_stages - 1.
/** Input and output are described by b; row(line) is the position of the line in the box. */
template <int NSPIN, bool LINE_FAST, int T, typename Row>
STACKED_DEVICE void
fft_x_local(Fft_piece const& p, int ph, int tid, int num_lines, zc* shm, int spin_size, Line_layout const& layout,
            Sparse_access const (&b)[NSPIN], Row const& row)
{
    Fft_line const& f = *p.line0;
    int const last    = f.num_stages - 1;

    if (ph < last) {
        STACKED_UNROLL
        for (int is = 0; is < NSPIN; is++) {
            fft_stage<1, true, false, T>(f, ph, tid, num_lines, shm + spin_size * is, layout, b[is], No_access{});
        }
        return;
    }
    if (ph > last) {
        STACKED_UNROLL
        for (int is = 0; is < NSPIN; is++) {
            fft_stage_back<T>(f, 2 * last - ph, tid, num_lines, shm + spin_size * is, layout, b[is]);
        }
        return;
    }
    /* the last stage to real space and the first stage back have the same elements in hand */
    with_radix(f.stage[last].radix, [&](auto r) {
        constexpr int R        = decltype(r)::value;
        int const nb           = f.stage[last].count;
        int const count        = nb * num_lines;
        int const fast         = LINE_FAST ? num_lines : nb;
        unsigned int const inv = reciprocal(fast);
        for (int t = tid; t < count; t += T) {
            int const slow = divide(t, inv);
            int const line = LINE_FAST ? t - slow * fast : slow;
            int const base = R * (LINE_FAST ? slow : t - slow * fast);
            zc* const s    = shm + layout.first(line);
            int64_t ir[R];
            int64_t const r0 = row(line);
            STACKED_UNROLL
            for (int q = 0; q < R; q++) {
                ir[q] = r0 + f.index[base + q];
            }
            zc a[NSPIN][R];
            STACKED_UNROLL
            for (int is = 0; is < NSPIN; is++) {
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    a[is][q] = last == 0 ? b[is].get(b[is].find(line, base + q))
                                         : s[spin_size * is + layout.element * (base + q)];
                }
                Dft<1, R>::apply(a[is]);
            }
            apply_potential<NSPIN>(p.v, ir, a);
            STACKED_UNROLL
            for (int is = 0; is < NSPIN; is++) {
                Dft<-1, R>::apply(a[is]);
                if (last == 0) {
                    int h[R];
                    STACKED_UNROLL
                    for (int q = 0; q < R; q++) {
                        h[q] = b[is].find(line, base + q);
                    }
                    b[is].put(h, a[is]);
                } else {
                    STACKED_UNROLL
                    for (int q = 0; q < R; q++) {
                        s[spin_size * is + layout.element * (base + q)] = a[is][q];
                    }
                }
            }
        }
    });
}

/// Transform lines of the band ib along x and add up the density.
/** The running sum is kept in shared memory; the last band puts it to the device memory. */
template <int NSPIN, bool LINE_FAST, int T, typename Row>
STACKED_DEVICE void
fft_x_density(Fft_piece const& p, int ib, int stage, int tid, int num_lines, zc* shm, int spin_size,
              Line_layout const& layout, Sparse_access const (&b)[NSPIN], Row const& row)
{
    Fft_line const& f = *p.line0;
    int const last    = f.num_stages - 1;

    if (stage < last) {
        STACKED_UNROLL
        for (int is = 0; is < NSPIN; is++) {
            fft_stage<1, true, false, T>(f, stage, tid, num_lines, shm + spin_size * is, layout, b[is], No_access{});
        }
        return;
    }
    double* const sum = reinterpret_cast<double*>(shm + spin_size * NSPIN);
    int64_t const nr  = static_cast<int64_t>(p.n0) * p.n1 * p.n2;
    double const w    = p.weight[ib];
    with_radix(f.stage[last].radix, [&](auto r) {
        constexpr int R        = decltype(r)::value;
        int const nb           = f.stage[last].count;
        int const count        = nb * num_lines;
        int const fast         = LINE_FAST ? num_lines : nb;
        unsigned int const inv = reciprocal(fast);
        for (int t = tid; t < count; t += T) {
            int const slow = divide(t, inv);
            int const line = LINE_FAST ? t - slow * fast : slow;
            int const base = R * (LINE_FAST ? slow : t - slow * fast);
            int const pos  = layout.first(line);
            int64_t ir[R];
            int64_t const r0 = row(line);
            STACKED_UNROLL
            for (int q = 0; q < R; q++) {
                ir[q] = r0 + f.index[base + q];
            }
            zc a[NSPIN][R];
            STACKED_UNROLL
            for (int is = 0; is < NSPIN; is++) {
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    a[is][q] = last == 0 ? b[is].get(b[is].find(line, base + q))
                                         : shm[pos + spin_size * is + layout.element * (base + q)];
                }
                Dft<1, R>::apply(a[is]);
            }
            double* d[R];
            STACKED_UNROLL
            for (int q = 0; q < R; q++) {
                d[q] = sum + pos + layout.element * (base + q);
            }
            add_to_density<NSPIN>(w, a, ib == 0, ib == p.nband - 1, d, spin_size, p.rho, nr, ir);
        }
    });
}

/// Lines along x of one band, which are neighbours along z: potential. B is updated in place.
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
        Fft_piece const& p = s.p;
        int const n01      = p.n2 * p.n1;
        Sparse_access b[NSPIN];
        STACKED_UNROLL
        for (int is = 0; is < NSPIN; is++) {
            b[is] = Sparse_access{p.b + static_cast<int64_t>(n01) * p.sphere.num_x * (NSPIN * s.ib + is),
                                  p.sphere.xmap,
                                  0,
                                  s.first + p.n2 * s.y,
                                  1,
                                  n01};
        }
        fft_x_local<NSPIN, false, num_threads>(
                p, ph, tid, s.num, static_cast<zc*>(shm__), fft_block_points, Line_layout{s.num | 1, 1, nullptr}, b,
                [&](int line) { return p.n0 * (s.y + static_cast<int64_t>(p.n1) * (s.first + line)); });
    }
};

/// Lines along x, which are neighbours along z: density of all bands of a piece.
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
        Fft_piece const& p = s.p;
        int const n01      = p.n2 * p.n1;
        int const ns       = p.line0->num_stages;
        int const ib       = ph / ns;
        Sparse_access b[NSPIN];
        STACKED_UNROLL
        for (int is = 0; is < NSPIN; is++) {
            b[is] = Sparse_access{p.b + static_cast<int64_t>(n01) * p.sphere.num_x * (NSPIN * ib + is),
                                  p.sphere.xmap,
                                  0,
                                  s.first + p.n2 * s.y,
                                  1,
                                  n01};
        }
        fft_x_density<NSPIN, false, num_threads>(
                p, ib, ph - ns * ib, tid, s.num, static_cast<zc*>(shm__), fft_block_points,
                Line_layout{s.num | 1, 1, nullptr}, b,
                [&](int line) { return p.n0 * (s.y + static_cast<int64_t>(p.n1) * (s.first + line)); });
    }
};

/// A plane z = const of one band: along y and x to real space, potential, and back.
/** A[stick, z] is updated in place. The plane has the size width * n1 in shared memory. After the transform along y
 *  the lines along x are in permuted order; they never have to be sorted because the way back is the exact adjoint. */
template <int NSPIN, int T>
struct Fft_plane_local_kernel
{
    static constexpr int num_threads = T;

    Fft_piece const* pieces;
    int const* prefix;
    int num_pieces;

    struct State
    {
        Fft_piece p;
        int ib;
        int z;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i = find_job(prefix, num_pieces, block);
        s.p   = pieces[i];
        block -= prefix[i];
        s.ib = block / s.p.n2;
        s.z  = block % s.p.n2;
        return 2 * (s.p.line1->num_stages + s.p.line0->num_stages) - 1;
    }

    STACKED_DEVICE void
    phase(int ph, int tid, State const& s, void* shm__) const
    {
        zc* shm            = static_cast<zc*>(shm__);
        Fft_piece const& p = s.p;
        int const size     = p.width * p.n1;
        int const ns       = p.sphere.num_sticks;
        int const s1       = p.line1->num_stages;
        int const s0       = p.line0->num_stages;
        zc* a              = p.a + static_cast<int64_t>(ns) * (s.z + p.n2 * (NSPIN * s.ib));

        if (ph < s1 || ph >= s1 + 2 * s0 - 1) {
            Line_layout const layout{p.width, 0, p.sphere.xlist};
            STACKED_UNROLL
            for (int is = 0; is < NSPIN; is++) {
                Sparse_access const sticks{a + static_cast<int64_t>(ns) * p.n2 * is, p.sphere.ymap, p.n1, 0, 0, 1};
                if (ph < s1) {
                    fft_stage<1, true, true, T>(*p.line1, ph, tid, p.sphere.num_x, shm + size * is, layout, sticks,
                                                No_access{});
                } else {
                    fft_stage_back<T>(*p.line1, 2 * (s1 + s0) - 2 - ph, tid, p.sphere.num_x, shm + size * is, layout,
                                      sticks);
                }
            }
        } else {
            Sparse_access b[NSPIN];
            STACKED_UNROLL
            for (int is = 0; is < NSPIN; is++) {
                b[is] = Sparse_access{shm + size * is, p.sphere.xself, 0, 0, p.width, 1};
            }
            fft_x_local<NSPIN, true, T>(
                    p, ph - s1, tid, p.n1, shm, size, Line_layout{1, p.width, nullptr}, b,
                    [&](int line) { return p.n0 * (p.line1->index[line] + static_cast<int64_t>(p.n1) * s.z); });
        }
    }
};

/// A plane z = const of all bands of a piece: along y and x to real space, density.
template <int NSPIN, int T>
struct Fft_plane_density_kernel
{
    static constexpr int num_threads = T;

    Fft_piece const* pieces;
    int const* prefix;
    int num_pieces;

    struct State
    {
        Fft_piece p;
        int z;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i = find_job(prefix, num_pieces, block);
        s.p   = pieces[i];
        s.z   = block - prefix[i];
        return s.p.nband * (s.p.line1->num_stages + s.p.line0->num_stages);
    }

    STACKED_DEVICE void
    phase(int ph, int tid, State const& s, void* shm__) const
    {
        zc* shm            = static_cast<zc*>(shm__);
        Fft_piece const& p = s.p;
        int const size     = p.width * p.n1;
        int const ns       = p.sphere.num_sticks;
        int const s1       = p.line1->num_stages;
        int const s0       = p.line0->num_stages;
        int const ib       = ph / (s1 + s0);
        int const stage    = ph - ib * (s1 + s0);

        if (stage < s1) {
            zc* a = p.a + static_cast<int64_t>(ns) * (s.z + p.n2 * (NSPIN * ib));
            STACKED_UNROLL
            for (int is = 0; is < NSPIN; is++) {
                Sparse_access const sticks{a + static_cast<int64_t>(ns) * p.n2 * is, p.sphere.ymap, p.n1, 0, 0, 1};
                fft_stage<1, true, true, T>(*p.line1, stage, tid, p.sphere.num_x, shm + size * is,
                                            Line_layout{p.width, 0, p.sphere.xlist}, sticks, No_access{});
            }
        } else {
            Sparse_access b[NSPIN];
            STACKED_UNROLL
            for (int is = 0; is < NSPIN; is++) {
                b[is] = Sparse_access{shm + size * is, p.sphere.xself, 0, 0, p.width, 1};
            }
            fft_x_density<NSPIN, true, T>(
                    p, ib, stage - s1, tid, p.n1, shm, size, Line_layout{1, p.width, nullptr}, b,
                    [&](int line) { return p.n0 * (p.line1->index[line] + static_cast<int64_t>(p.n1) * s.z); });
        }
    }
};

/// Shared memory of a kernel in complex numbers: wave-functions and running sums of the density.
STACKED_CONSTEXPR int
fft_shared_size(int points, int nspin, bool density)
{
    return points * nspin + (density ? (points * nspin * nspin + 1) / 2 : 0);
}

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
