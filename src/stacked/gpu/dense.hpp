/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file dense.hpp
 *
 *  \brief Kernels for many small dense matrices of different sizes in one launch.
 *
 *  Shapes of the jobs differ almost always (number of plane waves, number of unconverged bands), while library calls
 *  for batches want equal shapes. Here a block works on one 32 x 32 tile of the result and looks up its job in a table.
 *  Multiplication, Cholesky factorization and triangular solve share the same inner loop: 64 threads, each keeping
 *  4 x 4 elements of the result in registers. The multiplication can also be made with other tiles.
 *
 *  What limits this loop is the shared memory. It has 32 banks of 4 bytes, so eight complex numbers can be moved at once
 *  if their places modulo eight are different; otherwise the 32 threads which execute an instruction together have to
 *  wait for each other. Therefore
 *
 *  - the distance between the columns of a tile is an odd number (tile_ld), also neighbours in a row are in different
 *    banks then;
 *  - neighbouring threads have neighbouring rows of the result: of the 32 rows thread t has t, t + 8, t + 16 and t + 24
 *    and not 4 t ... 4 t + 3 (tile_place).
 */

#ifndef __STACKED_GPU_DENSE_HPP__
#define __STACKED_GPU_DENSE_HPP__

#include <algorithm>
#include "stacked/gpu/platform.hpp"

namespace sirius::stacked::gpu {

constexpr int tile_size    = 32;
constexpr int tile_threads = 64;

/// Distance between the columns of a tile with so many rows in shared memory.
STACKED_CONSTEXPR int
tile_ld(int rows, bool spread = true)
{
    return spread ? rows | 1 : rows;
}

/// The row (or column) number i of a thread, t is the position of the thread among N, which have R rows each.
template <int N, int R, bool SPREAD = true>
STACKED_DEVICE int
tile_place(int t, int i)
{
    return SPREAD ? t + N * i : R * t + i;
}

/// Shared memory in complex numbers: tiles of A and B.
constexpr int tile_shared = 2 * tile_ld(tile_size) * tile_size;
/** The shared memory of a processor (228 KB) is enough for 6 such blocks. They should also find room in its 64k registers,
 *  otherwise the compiler takes more for each thread than it needs. */
constexpr int tile_min_blocks = 6;

STACKED_CONSTEXPR int
num_tiles(int n, int size = tile_size)
{
    return (n + size - 1) / size;
}

/// RM x RN elements of a thread.
template <int RM = 4, int RN = 4>
struct Tile_sum
{
    zc c[RM][RN];
};

template <int RM, int RN>
STACKED_DEVICE void
tile_zero(Tile_sum<RM, RN>& s)
{
    STACKED_UNROLL
    for (int i = 0; i < RM; i++) {
        STACKED_UNROLL
        for (int j = 0; j < RN; j++) {
            s.c[i][j] = zc{0, 0};
        }
    }
}

/// Load a tile of a matrix: shm[r + LD * l] = M(r, l), r < num_r <= R, l < num_l <= L.
/** If the index r runs along the columns in memory then M(r, l) = a[r + ld * l], otherwise a[l + ld * r].
 *  A thread first asks for several elements and then stores them: one element at a time would mean to wait for the
 *  device memory (hundreds of cycles) before each of them, which costs more than the multiplication itself. */
template <int R = tile_size, int L = tile_size, int T = tile_threads, int LD = tile_ld(R)>
STACKED_DEVICE void
tile_load(int tid, bool r_first, bool conj__, zc const* a, int64_t ld, int num_r, int num_l, zc* shm)
{
    constexpr int num_loads = 8;

    if (r_first) {
        for (int e0 = tid; e0 < R * num_l; e0 += num_loads * T) {
            zc z[num_loads];
            STACKED_UNROLL
            for (int q = 0; q < num_loads; q++) {
                int const e = e0 + q * T;
                if (e < R * num_l && e % R < num_r) {
                    z[q] = a[e % R + ld * (e / R)];
                }
            }
            STACKED_UNROLL
            for (int q = 0; q < num_loads; q++) {
                int const e = e0 + q * T;
                if (e < R * num_l && e % R < num_r) {
                    shm[e % R + LD * (e / R)] = conj__ ? conj(z[q]) : z[q];
                }
            }
        }
    } else {
        for (int e0 = tid; e0 < L * num_r; e0 += num_loads * T) {
            zc z[num_loads];
            STACKED_UNROLL
            for (int q = 0; q < num_loads; q++) {
                int const e = e0 + q * T;
                if (e < L * num_r && e % L < num_l) {
                    z[q] = a[e % L + ld * (e / L)];
                }
            }
            STACKED_UNROLL
            for (int q = 0; q < num_loads; q++) {
                int const e = e0 + q * T;
                if (e < L * num_r && e % L < num_l) {
                    shm[e / L + LD * (e % L)] = conj__ ? conj(z[q]) : z[q];
                }
            }
        }
    }
}

/// s += A * B^T for the loaded tiles, the first NM and NN rows of the RM and RN which a thread has.
template <int TM, int TN, int NM, int NN, bool SPREAD, int RM, int RN>
STACKED_DEVICE void
tile_multiply_part(int tid, int num_l, zc const* a, zc const* b, Tile_sum<RM, RN>& s)
{
    constexpr int threads_m = TM / RM;
    constexpr int threads_n = TN / RN;
    int const tm            = tid % threads_m;
    int const tn            = tid / threads_m;
    for (int l = 0; l < num_l; l++) {
        zc x[NM];
        zc y[NN];
        STACKED_UNROLL
        for (int i = 0; i < NM; i++) {
            x[i] = a[tile_place<threads_m, RM, SPREAD>(tm, i) + tile_ld(TM, SPREAD) * l];
        }
        STACKED_UNROLL
        for (int j = 0; j < NN; j++) {
            y[j] = b[tile_place<threads_n, RN, SPREAD>(tn, j) + tile_ld(TN, SPREAD) * l];
        }
        STACKED_UNROLL
        for (int i = 0; i < NM; i++) {
            STACKED_UNROLL
            for (int j = 0; j < NN; j++) {
                add_mul(s.c[i][j], x[i], y[j]);
            }
        }
    }
}

/// s += A * B^T for the loaded tiles of num_m <= TM and num_n <= TN rows.
/** All threads have elements of a small result, but not in all of their rows: these are left out. */
template <int TM = tile_size, int TN = tile_size, bool SPREAD = true, int RM, int RN>
STACKED_DEVICE void
tile_multiply(int tid, int num_m, int num_n, int num_l, zc const* a, zc const* b, Tile_sum<RM, RN>& s)
{
    /* a quarter, a half or all of the rows */
    int const pm = !SPREAD || 2 * num_m > TM ? 0 : (4 * num_m > TM ? 1 : 2);
    int const pn = !SPREAD || 2 * num_n > TN ? 0 : (4 * num_n > TN ? 1 : 2);
    auto for_n   = [&](auto m) {
        constexpr int NM = decltype(m)::value;
        if (pn == 0) {
            tile_multiply_part<TM, TN, NM, RN, SPREAD>(tid, num_l, a, b, s);
        } else if (pn == 1) {
            tile_multiply_part<TM, TN, NM, RN / 2, SPREAD>(tid, num_l, a, b, s);
        } else {
            tile_multiply_part<TM, TN, NM, RN / 4, SPREAD>(tid, num_l, a, b, s);
        }
    };
    if (pm == 0) {
        for_n(std::integral_constant<int, RM>{});
    } else if (pm == 1) {
        for_n(std::integral_constant<int, RM / 2>{});
    } else {
        for_n(std::integral_constant<int, RM / 4>{});
    }
}

/* ---------------------------------------------------------------------------------------------------------------- */

struct Gemm_item
{
    int m, n, k;
    /* transposed and conjugated */
    int conj_a;
    int conj_b;
    /* beta is zero and C is not read */
    int overwrite;
    int64_t lda, ldb, ldc;
    zc alpha, beta;
    zc const* a;
    zc const* b;
    zc* c;
};

/// C = alpha op(A) op(B) + beta C
/** A block makes a tile of TM x TN elements of C, each thread RM x RN of them; L terms of the sum are loaded at once.
 *  Every element is summed in the natural order of the index k, thus the result does not depend on these numbers.
 *  SPREAD = false is the place of the elements in shared memory which is simple, but has conflicts of the banks. */
template <int TM = tile_size, int TN = tile_size, int L = tile_size, int RM = 4, int RN = 4, bool SPREAD = true>
struct Gemm_kernel
{
    static constexpr int num_threads = (TM / RM) * (TN / RN);
    static constexpr int num_shared  = (tile_ld(TM, SPREAD) + tile_ld(TN, SPREAD)) * L;
    /* as many threads as in 6 blocks of the usual tile, but the sums alone need 4 registers for each element */
    static constexpr int min_blocks = RM * RN > 16 ? 1 : std::max(1, tile_min_blocks* tile_threads / num_threads);

    Gemm_item const* items;
    int const* prefix;
    int num_items;

    static int64_t
    num_blocks(int m, int n)
    {
        return static_cast<int64_t>(num_tiles(m, TM)) * num_tiles(n, TN);
    }

    struct State
    {
        Gemm_item g;
        int i0, j0, num_i, num_j;
        Tile_sum<RM, RN> sum;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i = find_job(prefix, num_items, block);
        s.g   = items[i];
        block -= prefix[i];
        int const mt = num_tiles(s.g.m, TM);
        s.i0         = TM * (block % mt);
        s.j0         = TN * (block / mt);
        s.num_i      = s.g.m - s.i0 < TM ? s.g.m - s.i0 : TM;
        s.num_j      = s.g.n - s.j0 < TN ? s.g.n - s.j0 : TN;
        tile_zero(s.sum);
        return s.g.k == 0 ? 1 : 2 * num_tiles(s.g.k, L);
    }

    STACKED_DEVICE void
    phase(int ph, int tid, State& s, void* shm__) const
    {
        zc* sa             = static_cast<zc*>(shm__);
        zc* sb             = sa + tile_ld(TM, SPREAD) * L;
        Gemm_item const& g = s.g;
        int64_t const l0   = static_cast<int64_t>(ph / 2) * L;
        int const num_l    = g.k - l0 < L ? static_cast<int>(g.k - l0) : L;

        if (ph % 2 == 0 && g.k > 0) {
            constexpr int T  = num_threads;
            constexpr int LM = tile_ld(TM, SPREAD);
            constexpr int LN = tile_ld(TN, SPREAD);
            if (g.conj_a) {
                tile_load<TM, L, T, LM>(tid, false, true, g.a + l0 + g.lda * s.i0, g.lda, s.num_i, num_l, sa);
            } else {
                tile_load<TM, L, T, LM>(tid, true, false, g.a + s.i0 + g.lda * l0, g.lda, s.num_i, num_l, sa);
            }
            if (g.conj_b) {
                tile_load<TN, L, T, LN>(tid, true, true, g.b + s.j0 + g.ldb * l0, g.ldb, s.num_j, num_l, sb);
            } else {
                tile_load<TN, L, T, LN>(tid, false, false, g.b + l0 + g.ldb * s.j0, g.ldb, s.num_j, num_l, sb);
            }
            return;
        }
        constexpr int threads_m = TM / RM;
        constexpr int threads_n = TN / RN;
        int const tm            = tid % threads_m;
        int const tn            = tid / threads_m;
        /* the first element of a thread is the one with the smallest indices */
        if (tile_place<threads_m, RM, SPREAD>(tm, 0) >= s.num_i ||
            tile_place<threads_n, RN, SPREAD>(tn, 0) >= s.num_j) {
            return;
        }
        if (g.k > 0) {
            tile_multiply<TM, TN, SPREAD>(tid, s.num_i, s.num_j, num_l, sa, sb, s.sum);
            if (l0 + L < g.k) {
                return;
            }
        }
        STACKED_UNROLL
        for (int j = 0; j < RN; j++) {
            int const j1 = tile_place<threads_n, RN, SPREAD>(tn, j);
            zc* c        = g.c + s.i0 + g.ldc * (s.j0 + j1);
            zc old[RM];
            STACKED_UNROLL
            for (int i = 0; i < RM; i++) {
                int const i1 = tile_place<threads_m, RM, SPREAD>(tm, i);
                if (!g.overwrite && i1 < s.num_i && j1 < s.num_j) {
                    old[i] = c[i1];
                }
            }
            STACKED_UNROLL
            for (int i = 0; i < RM; i++) {
                int const i1 = tile_place<threads_m, RM, SPREAD>(tm, i);
                if (i1 < s.num_i && j1 < s.num_j) {
                    zc const r = g.alpha * s.sum.c[i][j];
                    c[i1]      = g.overwrite ? r : r + g.beta * old[i];
                }
            }
        }
    }
};

/* ---------------------------------------------------------------------------------------------------------------- */

struct Trsm_item
{
    int m, n;
    int64_t ldu, ldb;
    zc const* u;
    zc* b;
};

/// Solve X U = B. A block takes 32 rows of B through all columns: rows do not depend on each other.
/** Panels of 32 columns are processed from left to right. Phases of panel p: twice p for the subtraction of what is
 *  known already, one to form the right-hand side, one to solve. */
struct Trsm_kernel
{
    static constexpr int num_threads = tile_threads;
    static constexpr int min_blocks  = tile_min_blocks;
    static constexpr int ld          = tile_ld(tile_size);

    Trsm_item const* items;
    int const* prefix;
    int num_items;

    struct State
    {
        Trsm_item t;
        int i0, num_i;
        /* current panel and phase of the panel */
        int panel;
        int step;
        Tile_sum<> sum;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i       = find_job(prefix, num_items, block);
        s.t         = items[i];
        s.i0        = tile_size * (block - prefix[i]);
        s.num_i     = s.t.m - s.i0 < tile_size ? s.t.m - s.i0 : tile_size;
        s.panel     = 0;
        s.step      = 0;
        int const p = num_tiles(s.t.n);
        tile_zero(s.sum);
        return p * (p + 1);
    }

    STACKED_DEVICE void
    phase(int, int tid, State& s, void* shm__) const
    {
        zc* sa             = static_cast<zc*>(shm__);
        zc* sb             = sa + ld * tile_size;
        Trsm_item const& t = s.t;
        int const j0       = tile_size * s.panel;
        int const num_j    = t.n - j0 < tile_size ? t.n - j0 : tile_size;
        zc* b              = t.b + s.i0;
        int const step     = s.step++;

        if (step < 2 * s.panel) {
            int64_t const l0 = tile_size * (step / 2);
            if (step % 2 == 0) {
                tile_load(tid, true, false, b + t.ldb * l0, t.ldb, s.num_i, tile_size, sa);
                tile_load(tid, false, false, t.u + l0 + t.ldu * j0, t.ldu, num_j, tile_size, sb);
            } else {
                tile_multiply(tid, s.num_i, num_j, tile_size, sa, sb, s.sum);
            }
        } else if (step == 2 * s.panel) {
            /* right-hand side */
            STACKED_UNROLL
            for (int j = 0; j < 4; j++) {
                STACKED_UNROLL
                for (int i = 0; i < 4; i++) {
                    int const i1 = tid % 8 + 8 * i;
                    int const j1 = tid / 8 + 8 * j;
                    if (i1 < s.num_i && j1 < num_j) {
                        sa[i1 + ld * j1] = b[i1 + t.ldb * (j0 + j1)] - s.sum.c[i][j];
                    }
                }
            }
            /* diagonal block of U with inverted diagonal */
            zc const* u = t.u + j0 + t.ldu * j0;
            for (int e = tid; e < tile_size * num_j; e += num_threads) {
                int const i = e % tile_size;
                int const j = e / tile_size;
                if (i <= j) {
                    zc const z     = u[i + t.ldu * j];
                    sb[i + ld * j] = i == j ? inverse(z) : z;
                }
            }
        } else {
            /* Each row is solved by one thread, 16 columns after the other 16, and these stay in registers: mostly U is
             * read, and it is the same element for all threads. All 32 columns at once would need so many registers that
             * fewer blocks fit on a processor. */
            constexpr int half = tile_size / 2;
            if (tid < s.num_i) {
                STACKED_UNROLL
                for (int h = 0; h < 2; h++) {
                    int const first = half * h;
                    zc x[half];
                    STACKED_UNROLL
                    for (int j = 0; j < half; j++) {
                        if (first + j < num_j) {
                            zc const* const u = sb + ld * (first + j);
                            x[j]              = sa[tid + ld * (first + j)];
                            STACKED_UNROLL
                            for (int l = 0; l < half * h; l++) {
                                x[j] = x[j] - sa[tid + ld * l] * u[l];
                            }
                            STACKED_UNROLL
                            for (int l = 0; l < j; l++) {
                                x[j] = x[j] - x[l] * u[first + l];
                            }
                            x[j] = x[j] * u[first + j];
                        }
                    }
                    STACKED_UNROLL
                    for (int j = 0; j < half; j++) {
                        if (first + j < num_j) {
                            b[tid + t.ldb * (j0 + first + j)] = x[j];
                            if (h == 0) {
                                sa[tid + ld * j] = x[j];
                            }
                        }
                    }
                }
            }
            tile_zero(s.sum);
            s.panel++;
            s.step = 0;
        }
    }
};

/* ---------------------------------------------------------------------------------------------------------------- */

struct Potrf_item
{
    int n;
    int64_t lda;
    zc* a;
    /* device: zero before the first panel */
    int* info;
};

/// Diagonal block of one panel of A = U^H U: subtract the panels above and factorize.
struct Potrf_diag_kernel
{
    static constexpr int num_threads = tile_threads;
    static constexpr int min_blocks  = tile_min_blocks;
    static constexpr int ld          = tile_ld(tile_size);

    /* sorted by size; the first blocks are those which still have this panel */
    Potrf_item const* items;
    int panel;

    struct State
    {
        Potrf_item t;
        int num;
        /* order of the leading minor which is not positive definite */
        int bad;
        Tile_sum<> sum;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        s.t   = items[block];
        s.bad = 0;
        s.num = s.t.n - tile_size * panel < tile_size ? s.t.n - tile_size * panel : tile_size;
        tile_zero(s.sum);
        return *s.t.info != 0 ? 0 : 2 * panel + 2 + 2 * s.num;
    }

    STACKED_DEVICE void
    phase(int ph, int tid, State& s, void* shm__) const
    {
        zc* sa = static_cast<zc*>(shm__);
        zc* sb = sa + ld * tile_size;
        /* separate copy of the diagonal */
        double* diag        = reinterpret_cast<double*>(sb);
        Potrf_item const& t = s.t;
        int64_t const p0    = static_cast<int64_t>(tile_size) * panel;

        if (ph < 2 * panel) {
            if (ph % 2 == 0) {
                zc const* u = t.a + tile_size * (ph / 2) + t.lda * p0;
                tile_load(tid, false, true, u, t.lda, s.num, tile_size, sa);
                tile_load(tid, false, false, u, t.lda, s.num, tile_size, sb);
            } else {
                tile_multiply(tid, s.num, s.num, tile_size, sa, sb, s.sum);
            }
            return;
        }
        ph -= 2 * panel;
        if (ph == 0) {
            STACKED_UNROLL
            for (int j = 0; j < 4; j++) {
                STACKED_UNROLL
                for (int i = 0; i < 4; i++) {
                    int const i1 = tid % 8 + 8 * i;
                    int const j1 = tid / 8 + 8 * j;
                    if (i1 <= j1 && j1 < s.num) {
                        sa[i1 + ld * j1] = t.a[p0 + i1 + t.lda * (p0 + j1)] - s.sum.c[i][j];
                    }
                }
            }
            return;
        }
        if (ph == 2 * s.num + 1) {
            if (s.bad == 0) {
                for (int e = tid; e < tile_size * s.num; e += num_threads) {
                    int const i = e % tile_size;
                    int const j = e / tile_size;
                    if (i <= j) {
                        t.a[p0 + i + t.lda * (p0 + j)] = i == j ? zc{diag[j], 0} : sa[i + ld * j];
                    }
                }
            } else if (tid == 0) {
                *t.info = static_cast<int>(p0) + s.bad;
            }
            return;
        }
        if (s.bad != 0) {
            return;
        }
        int const j = (ph - 1) / 2;
        if ((ph - 1) % 2 == 0) {
            /* scale row j; the diagonal in shared memory is not changed, all threads must see the same value */
            double const d = sa[j + ld * j].x;
            if (!(d > 0 && is_finite(d))) {
                s.bad = j + 1;
                return;
            }
            double const r = sqrt(d);
            if (tid == 0) {
                diag[j] = r;
            }
            for (int i = j + 1 + tid; i < s.num; i += num_threads) {
                sa[j + ld * i] = (1.0 / r) * sa[j + ld * i];
            }
        } else {
            int const num = s.num - j - 1;
            for (int e = tid; e < num * num; e += num_threads) {
                int const i = j + 1 + e % num;
                int const k = j + 1 + e / num;
                if (i <= k) {
                    zc& c = sa[i + ld * k];
                    c     = c - conj(sa[j + ld * i]) * sa[j + ld * k];
                }
            }
        }
    }
};

/// The rest of the block row to the right of the diagonal block.
struct Potrf_row_kernel
{
    static constexpr int num_threads = tile_threads;
    static constexpr int min_blocks  = tile_min_blocks;
    static constexpr int ld          = tile_ld(tile_size);

    Potrf_item const* items;
    int const* prefix;
    int num_items;
    int panel;

    struct State
    {
        Potrf_item t;
        int j0;
        int num;
        Tile_sum<> sum;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i = find_job(prefix, num_items, block);
        s.t   = items[i];
        s.j0  = tile_size * (panel + 1 + block - prefix[i]);
        s.num = s.t.n - s.j0 < tile_size ? s.t.n - s.j0 : tile_size;
        tile_zero(s.sum);
        return *s.t.info != 0 ? 0 : 2 * panel + 2;
    }

    STACKED_DEVICE void
    phase(int ph, int tid, State& s, void* shm__) const
    {
        zc* sa              = static_cast<zc*>(shm__);
        zc* sb              = sa + ld * tile_size;
        Potrf_item const& t = s.t;
        int64_t const p0    = static_cast<int64_t>(tile_size) * panel;

        if (ph < 2 * panel) {
            if (ph % 2 == 0) {
                int const l0 = tile_size * (ph / 2);
                tile_load(tid, false, true, t.a + l0 + t.lda * p0, t.lda, tile_size, tile_size, sa);
                tile_load(tid, false, false, t.a + l0 + t.lda * s.j0, t.lda, s.num, tile_size, sb);
            } else {
                tile_multiply(tid, tile_size, s.num, tile_size, sa, sb, s.sum);
            }
        } else if (ph == 2 * panel) {
            STACKED_UNROLL
            for (int j = 0; j < 4; j++) {
                STACKED_UNROLL
                for (int i = 0; i < 4; i++) {
                    int const i1 = tid % 8 + 8 * i;
                    int const j1 = tid / 8 + 8 * j;
                    if (j1 < s.num) {
                        sa[i1 + ld * j1] = t.a[p0 + i1 + t.lda * (s.j0 + j1)] - s.sum.c[i][j];
                    }
                }
            }
            for (int e = tid; e < tile_size * tile_size; e += num_threads) {
                int const i = e % tile_size;
                int const j = e / tile_size;
                if (i <= j) {
                    zc const z     = t.a[p0 + i + t.lda * (p0 + j)];
                    sb[i + ld * j] = i == j ? zc{1.0 / z.x, 0} : z;
                }
            }
        } else if (tid < s.num) {
            /* solve U^H X = S, each column by one thread */
            for (int i = 0; i < tile_size; i++) {
                zc x = sa[i + ld * tid];
                for (int l = 0; l < i; l++) {
                    x = x - conj(sb[l + ld * i]) * sa[l + ld * tid];
                }
                x                                  = sb[i + ld * i].x * x;
                sa[i + ld * tid]                   = x;
                t.a[p0 + i + t.lda * (s.j0 + tid)] = x;
            }
        }
    }
};

/* ---------------------------------------------------------------------------------------------------------------- */

struct Residual_item
{
    int m, n;
    int64_t ld_hpsi, ld_spsi, ld_res;
    zc const* hpsi;
    zc const* spsi;
    zc* res;
    double const* h_diag;
    double const* o_diag;
    /* device [n]: energies and resulting norms */
    double const* eval;
    double* norm;
};

/// Residual of one band: compute with preconditioner, sum up, normalize.
struct Residual_kernel
{
    static constexpr int num_threads = 128;
    static constexpr int num_shared  = num_threads;

    Residual_item const* items;
    int const* prefix;
    int num_items;

    struct State
    {
        Residual_item r;
        int j;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i = find_job(prefix, num_items, block);
        s.r   = items[i];
        s.j   = block - prefix[i];
        return 3;
    }

    STACKED_DEVICE void
    phase(int ph, int tid, State& s, void* shm__) const
    {
        /* x: norm of the residual, y: norm after preconditioning */
        zc* sum                = static_cast<zc*>(shm__);
        Residual_item const& r = s.r;
        zc* res                = r.res + r.ld_res * s.j;
        if (ph == 0) {
            zc const* hpsi = r.hpsi + r.ld_hpsi * s.j;
            zc const* spsi = r.spsi + r.ld_spsi * s.j;
            double const e = r.eval[s.j];
            double raw{0};
            double pre{0};
            for (int i = tid; i < r.m; i += num_threads) {
                zc z           = hpsi[i] - e * spsi[i];
                double const x = r.h_diag[i] - r.o_diag[i] * e;
                double const p = 0.5 * (1 + x + sqrt(1 + (x - 1) * (x - 1)));
                raw += norm2(z);
                z = (1.0 / p) * z;
                pre += norm2(z);
                res[i] = z;
            }
            sum[tid] = zc{raw, pre};
        } else if (ph == 1) {
            if (tid == 0) {
                zc t = sum[0];
                for (int i = 1; i < num_threads; i++) {
                    t = t + sum[i];
                }
                r.norm[s.j] = sqrt(t.x);
                sum[0]      = zc{t.x, t.y > 0 ? 1.0 / sqrt(t.y) : 1.0};
            }
        } else {
            double const a = sum[0].y;
            for (int i = tid; i < r.m; i += num_threads) {
                res[i] = a * res[i];
            }
        }
    }
};

/* ---------------------------------------------------------------------------------------------------------------- */

struct Copy_item
{
    int m;
    int64_t ld_src, ld_dst;
    zc const* src;
    zc* dst;
    /* device: source of each column */
    int const* col;
};

/// One block copies one column.
struct Copy_kernel
{
    static constexpr int num_threads = 128;

    Copy_item const* items;
    int const* prefix;
    int num_items;

    struct State
    {
        Copy_item c;
        int j;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i = find_job(prefix, num_items, block);
        s.c   = items[i];
        s.j   = block - prefix[i];
        return 1;
    }

    STACKED_DEVICE void
    phase(int, int tid, State const& s, void*) const
    {
        zc const* src = s.c.src + s.c.ld_src * s.c.col[s.j];
        zc* dst       = s.c.dst + s.c.ld_dst * s.j;
        for (int i = tid; i < s.c.m; i += num_threads) {
            dst[i] = src[i];
        }
    }
};

/* ---------------------------------------------------------------------------------------------------------------- */

struct Projector_item
{
    int m;
    zc const* src;
    zc const* phase;
    zc* dst;
    /* device: for each column the source and the phase */
    int const* col;
};

/// One block makes one projector.
struct Projector_kernel
{
    static constexpr int num_threads = 128;

    Projector_item const* items;
    int const* prefix;
    int num_items;

    struct State
    {
        Projector_item c;
        int j;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i = find_job(prefix, num_items, block);
        s.c   = items[i];
        s.j   = block - prefix[i];
        return 1;
    }

    STACKED_DEVICE void
    phase(int, int tid, State const& s, void*) const
    {
        int64_t const m = s.c.m;
        zc const* src   = s.c.src + m * s.c.col[2 * s.j];
        zc const* f     = s.c.phase + m * s.c.col[2 * s.j + 1];
        zc* dst         = s.c.dst + m * s.j;
        for (int i = tid; i < s.c.m; i += num_threads) {
            dst[i] = src[i] * f[i];
        }
    }
};

/* ---------------------------------------------------------------------------------------------------------------- */
/* eigen-value problems: the matrices are copied into boxes of equal size N, extended by a diagonal block whose
   eigen-values lie above the spectrum */

struct Eig_item
{
    int n;
    /* size with padding */
    int size;
    /* the solver gets the matrix with rows and columns in reversed order */
    int reversed;
    int64_t lda;
    zc* a;
    /* device: padded matrix and its eigen-values */
    zc* z;
    double* w;
    /* device: written by the solver */
    int const* solver_info;
    /* device: see eig_status */
    int* status;
    /* device: Frobenius norm and trace */
    double* norm;
};

enum eig_status : int
{
    eig_ok        = 0,
    eig_bad_input = 1,
    eig_failed    = 2
};

/// Norm and trace of a matrix; look for numbers which are not finite.
struct Eig_scan_kernel
{
    static constexpr int num_threads = 128;
    static constexpr int num_shared  = num_threads;

    Eig_item const* items;

    struct State
    {
        Eig_item e;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        s.e = items[block];
        return 2;
    }

    STACKED_DEVICE void
    phase(int ph, int tid, State const& s, void* shm__) const
    {
        zc* sum = static_cast<zc*>(shm__);
        if (ph == 0) {
            double norm{0};
            double trace{0};
            int64_t const n = s.e.n;
            for (int64_t i = tid; i < n * n; i += num_threads) {
                int64_t const row = i % n;
                int64_t const col = i / n;
                if (row < col) {
                    norm += 2 * norm2(s.e.a[row + s.e.lda * col]);
                } else if (row == col) {
                    double const d = s.e.a[row + s.e.lda * col].x;
                    norm += d * d;
                    trace += d;
                }
            }
            sum[tid] = zc{norm, trace};
        } else if (tid == 0) {
            zc t = sum[0];
            for (int i = 1; i < num_threads; i++) {
                t = t + sum[i];
            }
            s.e.norm[0] = sqrt(t.x);
            s.e.norm[1] = t.y;
            *s.e.status = is_finite(t.x) && is_finite(t.y) ? eig_ok : eig_bad_input;
        }
    }
};

/// Make the padded matrix. Bad matrices are replaced by unity, so that they can not disturb the solver.
struct Eig_pack_kernel
{
    static constexpr int num_threads = 64;

    Eig_item const* items;
    /* all items have the same padded size; a block fills one column */
    int size;

    struct State
    {
        Eig_item e;
        int j;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        s.e = items[block / size];
        s.j = block % size;
        return 1;
    }

    STACKED_DEVICE void
    phase(int, int tid, State const& s, void*) const
    {
        Eig_item const& e = s.e;
        bool const bad    = *e.status != eig_ok;
        /* the solver keeps the padding apart from the matrix if there is a gap of the order of the norm */
        double const pad = e.norm[0] > 0 ? 2 * e.norm[0] : 1.0;
        int const j      = s.j;
        for (int i = tid; i < size; i += num_threads) {
            zc z{0, 0};
            if (bad) {
                z.x = i == j ? 1.0 : 0.0;
            } else if (i < e.n && j < e.n) {
                int const r = e.reversed ? e.n - 1 - i : i;
                int const c = e.reversed ? e.n - 1 - j : j;
                if (r < c) {
                    z = e.a[r + e.lda * c];
                } else if (r > c) {
                    z = conj(e.a[c + e.lda * r]);
                } else {
                    z.x = e.a[r + e.lda * c].x;
                }
            } else if (i == j) {
                z.x = pad;
            }
            e.z[i + static_cast<int64_t>(size) * j] = z;
        }
    }
};

/// Do not trust a solver blindly: eigen-values must be finite, ascending and add up to the trace.
/** cuSOLVER returns degenerate eigen-values in the wrong order by a rounding error (seen: up to 5e-18 * n * norm), with
 *  info = 0 and good eigen-vectors. This is not an error; only a larger disorder is one. */
STACKED_CONSTEXPR bool
good_eigen_values(double const* w, int n, double norm, double trace)
{
    if (!(norm > 0)) {
        norm = 1.0;
    }
    /* size of the errors which a backward stable solver may have */
    double const rounding = 1e-15 * n * norm;
    double sum{0};
    for (int i = 0; i < n; i++) {
        sum += w[i];
        if (i > 0 && !(w[i] >= w[i - 1] - rounding)) {
            return false;
        }
    }
    double const d = sum - trace;
    return (d < 0 ? -d : d) <= 1e-11 * n * norm;
}

/// Check the answers of the solver, see good_eigen_values().
struct Eig_check_kernel
{
    static constexpr int num_threads = 1;

    Eig_item const* items;

    struct State
    {
        Eig_item e;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        s.e = items[block];
        return 1;
    }

    STACKED_DEVICE void
    phase(int, int, State const& s, void*) const
    {
        Eig_item const& e = s.e;
        if (*e.status != eig_ok) {
            return;
        }
        bool const ok = *e.solver_info == 0 && good_eigen_values(e.w, e.n, e.norm[0], e.norm[1]);
        *e.status     = ok ? eig_ok : eig_failed;
    }
};

/// Copy the eigen-vectors back; the matrix of a failed job is not touched.
struct Eig_unpack_kernel
{
    static constexpr int num_threads = 64;

    Eig_item const* items;
    int const* prefix;
    int num_items;

    struct State
    {
        Eig_item e;
        int j;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int i = find_job(prefix, num_items, block);
        s.e   = items[i];
        s.j   = block - prefix[i];
        return *s.e.status == eig_ok ? 1 : 0;
    }

    STACKED_DEVICE void
    phase(int, int tid, State const& s, void*) const
    {
        for (int i = tid; i < s.e.n; i += num_threads) {
            int const r              = s.e.reversed ? s.e.n - 1 - i : i;
            s.e.a[r + s.e.lda * s.j] = s.e.z[i + static_cast<int64_t>(s.e.size) * s.j];
        }
    }
};

} // namespace sirius::stacked::gpu

#endif
