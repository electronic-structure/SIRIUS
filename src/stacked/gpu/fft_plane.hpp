/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file fft_plane.hpp
 *
 *  \brief Short kernels for planes: the same work as Fft_plane_local_kernel and Fft_plane_density_kernel with fewer
 *         instructions.
 *
 *  The kernels in fft.hpp are limited neither by the memory of the device nor by its floating-point units, but by the
 *  number of instructions and the time for which the few threads wait for each other: more than half of the instructions
 *  are integer ones or belong to cases which never happen in this place. Here
 *
 *  - the first, the inner and the last stage of a transform are separate loops, nothing is decided inside of them;
 *  - which columns and sticks exist is computed from ranges and not read from tables. This needs a sphere where the
 *    columns are neighbours in a periodic sense, also the sticks of each column (Sphere::compact);
 *  - a column which does not exist is read from an element which is zero, there is nothing to select afterwards;
 *  - one index is read for all points of a short transform which follow each other at a constant distance;
 *  - pointers are read once and not in each turn of a loop.
 *
 *  The floating-point operations are the same and in the same order; the compiler may join other pairs of them to fused
 *  ones, then the last digits are different. Transforms along x and y must have at least two stages (more than 10
 *  points).
 */

#ifndef __STACKED_GPU_FFT_PLANE_HPP__
#define __STACKED_GPU_FFT_PLANE_HPP__

#include "stacked/gpu/fft.hpp"

namespace sirius::stacked::gpu {

/// i for 0 <= i < n and i + n for -n <= i < 0.
STACKED_DEVICE int
plane_wrap(int i, int n)
{
    unsigned int const a = static_cast<unsigned int>(i);
    unsigned int const b = static_cast<unsigned int>(i + n);
    return static_cast<int>(a < b ? a : b);
}

/// Lines in shared memory: the element i of a line is at first(line) + element * i.
struct Plane_columns
{
    int element;
    int x0;
    int n0;

    STACKED_DEVICE int
    first(int line) const
    {
        return plane_wrap(x0 + line - n0, n0);
    }
};

struct Plane_rows
{
    static constexpr int element = 1;
    int width;

    STACKED_DEVICE int
    first(int line) const
    {
        return width * line;
    }
};

/// Input of the first stage along y: sticks in the device memory.
struct Plane_from_sticks
{
    zc const* a;
    Fft_column const* columns;
    zc const* zero;
    int n1;

    template <int R>
    STACKED_DEVICE void
    get(int line, int, int base, int step, zc (&v)[R]) const
    {
        Fft_column const c = columns[line];
        zc const* const s  = a + c.stick;
        zc const* p[R];
        STACKED_UNROLL
        for (int q = 0; q < R; q++) {
            int const i = plane_wrap(base + step * q - c.y0, n1);
            p[q]        = i < c.num ? s + i : zero;
        }
        STACKED_UNROLL
        for (int q = 0; q < R; q++) {
            v[q] = *p[q];
        }
    }
};

/// Input of the first stage along x: some columns do not exist.
struct Plane_from_columns
{
    zc const* shm;
    int x0;
    int num_x;
    int n0;
    /* position of an element which is zero */
    int zero;

    template <int R>
    STACKED_DEVICE void
    get(int, int first, int base, int step, zc (&v)[R]) const
    {
        int p[R];
        STACKED_UNROLL
        for (int q = 0; q < R; q++) {
            int const x = base + step * q;
            p[q]        = plane_wrap(x - x0, n0) < num_x ? first + x : zero;
        }
        STACKED_UNROLL
        for (int q = 0; q < R; q++) {
            v[q] = shm[p[q]];
        }
    }
};

/// Output of the way back: sticks in the device memory.
struct Plane_to_sticks
{
    zc* a;
    Fft_column const* columns;
    int n1;

    template <int R>
    STACKED_DEVICE void
    put(int line, int base, int step, zc const (&v)[R]) const
    {
        Fft_column const c = columns[line];
        zc* const s        = a + c.stick;
        STACKED_UNROLL
        for (int q = 0; q < R; q++) {
            int const i = plane_wrap(base + step * q - c.y0, n1);
            if (i < c.num) {
                s[i] = v[q];
            }
        }
    }
};

/// Output of the way back along x: nobody reads the columns which do not exist, they are not written.
/** The kernels spend most of their time with accesses to the shared memory. */
struct Plane_to_columns
{
    zc* shm;
    int width;
    int x0;
    int num_x;
    int n0;

    template <int R>
    STACKED_DEVICE void
    put(int line, int base, int step, zc const (&v)[R]) const
    {
        zc* const s = shm + width * line;
        STACKED_UNROLL
        for (int q = 0; q < R; q++) {
            int const x = base + step * q;
            if (plane_wrap(x - x0, n0) < num_x) {
                s[x] = v[q];
            }
        }
    }
};

enum class plane_stage
{
    first,
    inner,
    last
};

/// Position of the butterfly k in a line: number of the twiddle factor and first element.
template <plane_stage P, int R>
STACKED_DEVICE void
plane_position(Fft_stage const& g, int k, int& j, int& base)
{
    if constexpr (P == plane_stage::first) {
        j    = k;
        base = k;
    } else if constexpr (P == plane_stage::last) {
        j    = 0;
        base = R * k;
    } else {
        int const sub = divide(k, g.inv_m);
        j             = k - sub * g.m;
        base          = sub * g.length + j;
    }
}

/// One stage to real space, decimation in frequency. The input is taken from shared memory if In is No_access.
template <plane_stage P, int T, typename Lines, typename In>
STACKED_DEVICE void
plane_forward(Fft_line const& f, int stage, int tid, int num_lines, unsigned int inv, zc* shm, Lines const& lines,
              In const& in)
{
    Fft_stage const g = f.stage[stage];
    zc const* const w = f.w;

    with_radix(g.radix, [&](auto r) {
        constexpr int R = decltype(r)::value;
        int const step  = P == plane_stage::last ? 1 : g.m;
        int const count = g.count * num_lines;
        for (int t = tid; t < count; t += T) {
            int const k    = divide(t, inv);
            int const line = t - k * num_lines;
            int j;
            int base;
            plane_position<P, R>(g, k, j, base);
            int const first = lines.first(line);
            int const pos   = first + lines.element * base;
            int const dist  = lines.element * step;
            zc a[R];
            if constexpr (std::is_same<In, No_access>::value) {
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    a[q] = shm[pos + dist * q];
                }
            } else {
                in.get(line, first, base, step, a);
            }
            Dft<1, R>::apply(a);
            if constexpr (P != plane_stage::last) {
                int const jw = j * g.step;
                zc u[R];
                STACKED_UNROLL
                for (int q = 1; q < R; q++) {
                    u[q] = w[jw * q];
                }
                STACKED_UNROLL
                for (int q = 1; q < R; q++) {
                    a[q] = a[q] * u[q];
                }
            }
            STACKED_UNROLL
            for (int q = 0; q < R; q++) {
                shm[pos + dist * q] = a[q];
            }
        }
    });
}

/// Adjoint of plane_forward. The output goes to shared memory if Out is No_access.
template <plane_stage P, int T, typename Lines, typename Out>
STACKED_DEVICE void
plane_backward(Fft_line const& f, int stage, int tid, int num_lines, unsigned int inv, zc* shm, Lines const& lines,
               Out const& out)
{
    Fft_stage const g = f.stage[stage];
    zc const* const w = f.w;

    with_radix(g.radix, [&](auto r) {
        constexpr int R = decltype(r)::value;
        int const step  = P == plane_stage::last ? 1 : g.m;
        int const count = g.count * num_lines;
        for (int t = tid; t < count; t += T) {
            int const k    = divide(t, inv);
            int const line = t - k * num_lines;
            int j;
            int base;
            plane_position<P, R>(g, k, j, base);
            int const pos  = lines.first(line) + lines.element * base;
            int const dist = lines.element * step;
            zc a[R];
            zc u[R];
            if constexpr (P != plane_stage::last) {
                int const jw = j * g.step;
                STACKED_UNROLL
                for (int q = 1; q < R; q++) {
                    u[q] = w[jw * q];
                }
            }
            STACKED_UNROLL
            for (int q = 0; q < R; q++) {
                a[q] = shm[pos + dist * q];
            }
            if constexpr (P != plane_stage::last) {
                STACKED_UNROLL
                for (int q = 1; q < R; q++) {
                    a[q] = a[q] * conj(u[q]);
                }
            }
            Dft<-1, R>::apply(a);
            if constexpr (std::is_same<Out, No_access>::value) {
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    shm[pos + dist * q] = a[q];
                }
            } else {
                out.put(line, base, step, a);
            }
        }
    });
}

/// The last stage along x to real space and, for the potential, the first one back.
/** Work gets the row, the numbers of the points in their row in space and in shared memory, and the values there. */
template <int NSPIN, int T, typename Work>
STACKED_DEVICE void
plane_center(Fft_line const& f, int tid, int num_lines, unsigned int inv, zc* shm, int size, int width,
             Work const& work)
{
    Fft_stage const g      = f.stage[f.num_stages - 1];
    int const* const index = f.index;

    with_radix(g.radix, [&](auto r) {
        constexpr int R = decltype(r)::value;
        int const count = g.count * num_lines;
        for (int t = tid; t < count; t += T) {
            int const k    = divide(t, inv);
            int const line = t - k * num_lines;
            int const pos  = width * line + R * k;
            zc a[NSPIN][R];
            STACKED_UNROLL
            for (int is = 0; is < NSPIN; is++) {
                STACKED_UNROLL
                for (int q = 0; q < R; q++) {
                    a[is][q] = shm[size * is + pos + q];
                }
            }
            /* the last digit of a position is the first one of the index in space: neighbours are n / R apart */
            work(line, index[R * k], g.count, pos, a);
        }
    });
}

/// Transform a plane of one band to real space, all stages but the last one along x.
template <int NSPIN, int T>
STACKED_DEVICE void
plane_to_real(Fft_piece const& p, zc* a, int ph, int tid, zc* shm, int size, int zero)
{
    int const s1         = p.line1->num_stages;
    int64_t const dist_a = static_cast<int64_t>(p.sphere.num_sticks) * p.n2;

    STACKED_UNROLL
    for (int is = 0; is < NSPIN; is++) {
        zc* const s = shm + size * is;
        if (ph < s1) {
            Plane_columns const lines{p.width, p.sphere.x0, p.n0};
            if (ph == 0) {
                if (tid == 0 && is == 0) {
                    shm[zero] = zc{0, 0};
                }
                Plane_from_sticks const in{a + dist_a * is, p.sphere.columns, p.zero, p.n1};
                plane_forward<plane_stage::first, T>(*p.line1, ph, tid, p.sphere.num_x, p.inv_num_x, s, lines, in);
            } else if (ph == s1 - 1) {
                plane_forward<plane_stage::last, T>(*p.line1, ph, tid, p.sphere.num_x, p.inv_num_x, s, lines,
                                                    No_access{});
            } else {
                plane_forward<plane_stage::inner, T>(*p.line1, ph, tid, p.sphere.num_x, p.inv_num_x, s, lines,
                                                     No_access{});
            }
        } else {
            Plane_rows const lines{p.width};
            if (ph == s1) {
                Plane_from_columns const in{s, p.sphere.x0, p.sphere.num_x, p.n0, zero - size * is};
                plane_forward<plane_stage::first, T>(*p.line0, 0, tid, p.n1, p.inv_n1, s, lines, in);
            } else {
                plane_forward<plane_stage::inner, T>(*p.line0, ph - s1, tid, p.n1, p.inv_n1, s, lines, No_access{});
            }
        }
    }
}

/// Number of threads for a plane which needs so much shared memory (in complex numbers).
/** A processor of the device has 228 KB of shared memory, 64k registers and room for 64 groups of 32 threads. While
 *  groups wait, others can work, therefore 16 to 24 of them should be there: 6 blocks of 128 threads, 3 of 256 or one
 *  of 512. */
STACKED_CONSTEXPR int
plane_num_threads(int nspin, int num_shared)
{
    constexpr int most = 228 * 1024 / 16;
    if (num_shared > most / 2) {
        return 512;
    }
    return num_shared > most / 6 || nspin == 2 ? 256 : 128;
}

/// Two spin components need more registers for each thread.
STACKED_CONSTEXPR int
plane_min_blocks(int nspin, int num_threads)
{
    return (nspin == 2 ? 512 : 768) / num_threads;
}

/// See Fft_plane_local_kernel.
template <int NSPIN, int T>
struct Plane_local_kernel
{
    static constexpr int num_threads = T;
    static constexpr int min_blocks  = plane_min_blocks(NSPIN, T);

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
        zc* const shm        = static_cast<zc*>(shm__);
        Fft_piece const& p   = s.p;
        int const size       = p.width * p.n1;
        int const s1         = p.line1->num_stages;
        int const s0         = p.line0->num_stages;
        int const center     = s1 + s0 - 1;
        int64_t const dist_a = static_cast<int64_t>(p.sphere.num_sticks) * p.n2;
        zc* const a          = p.a + static_cast<int64_t>(p.sphere.num_sticks) * s.z + dist_a * (NSPIN * s.ib);

        if (ph < center) {
            plane_to_real<NSPIN, T>(p, a, ph, tid, shm, size, fft_shared_size(size, NSPIN, false));
        } else if (ph == center) {
            /* rows are in permuted order */
            int const* const row = p.line1->index;
            int const n0         = p.n0;
            int64_t const offset = static_cast<int64_t>(n0) * p.n1 * s.z;
            double const* v[NSPIN * NSPIN];
            STACKED_UNROLL
            for (int i = 0; i < NSPIN * NSPIN; i++) {
                v[i] = p.v[i] + offset;
            }
            plane_center<NSPIN, T>(*p.line0, tid, p.n1, p.inv_n1, shm, size, p.width,
                                   [&](int line, int x, int dist, int pos, auto& b) {
                                       constexpr int R = std::extent<std::remove_reference_t<decltype(b)>, 1>::value;
                                       int const first = n0 * row[line] + x;
                                       STACKED_UNROLL
                                       for (int is = 0; is < NSPIN; is++) {
                                           Dft<1, R>::apply(b[is]);
                                       }
                                       int64_t ir[R];
                                       STACKED_UNROLL
                                       for (int q = 0; q < R; q++) {
                                           ir[q] = first + dist * q;
                                       }
                                       apply_potential<NSPIN>(v, ir, b);
                                       STACKED_UNROLL
                                       for (int is = 0; is < NSPIN; is++) {
                                           Dft<-1, R>::apply(b[is]);
                                           STACKED_UNROLL
                                           for (int q = 0; q < R; q++) {
                                               shm[size * is + pos + q] = b[is][q];
                                           }
                                       }
                                   });
        } else {
            STACKED_UNROLL
            for (int is = 0; is < NSPIN; is++) {
                zc* const b     = shm + size * is;
                int const stage = s1 + 2 * s0 - 2 - ph;
                if (stage >= 0) {
                    Plane_rows const lines{p.width};
                    if (stage == 0) {
                        Plane_to_columns const out{b, p.width, p.sphere.x0, p.sphere.num_x, p.n0};
                        plane_backward<plane_stage::first, T>(*p.line0, 0, tid, p.n1, p.inv_n1, b, lines, out);
                    } else {
                        plane_backward<plane_stage::inner, T>(*p.line0, stage, tid, p.n1, p.inv_n1, b, lines,
                                                              No_access{});
                    }
                } else {
                    int const stage1 = stage + s1;
                    Plane_columns const lines{p.width, p.sphere.x0, p.n0};
                    if (stage1 == 0) {
                        Plane_to_sticks const out{a + dist_a * is, p.sphere.columns, p.n1};
                        plane_backward<plane_stage::first, T>(*p.line1, 0, tid, p.sphere.num_x, p.inv_num_x, b, lines,
                                                              out);
                    } else if (stage1 == s1 - 1) {
                        plane_backward<plane_stage::last, T>(*p.line1, stage1, tid, p.sphere.num_x, p.inv_num_x, b,
                                                             lines, No_access{});
                    } else {
                        plane_backward<plane_stage::inner, T>(*p.line1, stage1, tid, p.sphere.num_x, p.inv_num_x, b,
                                                              lines, No_access{});
                    }
                }
            }
        }
    }
};

/// See Fft_plane_density_kernel.
template <int NSPIN, int T>
struct Plane_density_kernel
{
    static constexpr int num_threads = T;
    static constexpr int min_blocks  = plane_min_blocks(NSPIN, T);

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
        zc* const shm      = static_cast<zc*>(shm__);
        Fft_piece const& p = s.p;
        int const size     = p.width * p.n1;
        int const ns       = p.line1->num_stages + p.line0->num_stages;
        int const ib       = ph / ns;
        int const stage    = ph - ib * ns;

        if (stage < ns - 1) {
            zc* const a = p.a + static_cast<int64_t>(p.sphere.num_sticks) * (s.z + p.n2 * (NSPIN * ib));
            plane_to_real<NSPIN, T>(p, a, stage, tid, shm, size, fft_shared_size(size, NSPIN, true));
            return;
        }
        double* const sum    = reinterpret_cast<double*>(shm + size * NSPIN);
        int const* const row = p.line1->index;
        int const n0         = p.n0;
        int64_t const nr     = static_cast<int64_t>(n0) * p.n1 * p.n2;
        double* const rho    = p.rho + static_cast<int64_t>(n0) * p.n1 * s.z;
        double const w       = p.weight[ib];
        plane_center<NSPIN, T>(*p.line0, tid, p.n1, p.inv_n1, shm, size, p.width,
                               [&](int line, int x, int dist, int pos, auto& b) {
                                   constexpr int R = std::extent<std::remove_reference_t<decltype(b)>, 1>::value;
                                   int const first = n0 * row[line] + x;
                                   STACKED_UNROLL
                                   for (int is = 0; is < NSPIN; is++) {
                                       Dft<1, R>::apply(b[is]);
                                   }
                                   int64_t ir[R];
                                   double* d[R];
                                   STACKED_UNROLL
                                   for (int q = 0; q < R; q++) {
                                       ir[q] = first + dist * q;
                                       d[q]  = sum + pos + q;
                                   }
                                   add_to_density<NSPIN>(w, b, ib == 0, ib == p.nband - 1, d, size, rho, nr, ir);
                               });
    }
};

} // namespace sirius::stacked::gpu

#endif
