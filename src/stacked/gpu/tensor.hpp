/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file tensor.hpp
 *
 *  \brief Products of many matrices of different sizes with the tensor cores for double precision.
 *
 *  Since compute capability 8.0 the tensor cores multiply real 8 x 4 and 4 x 8 matrices of double precision, on H100
 *  twice as fast as the ordinary units: 67 instead of 34 TFlop/s. This is the documented interface nvcuda::wmma of
 *  CUDA, in which the 32 threads of a warp work together. A complex product is made of four real ones, therefore the
 *  real and imaginary parts have separate places in shared memory.
 *
 *  A small product of few bands and many plane waves is limited by the device memory and not by the arithmetic. What
 *  counts is that every element is read once: the tile of the result has up to 64 x 64 elements, which is the whole
 *  result in most cases.
 *
 *  With one block per product there would be too few blocks for the device, and each of them would take long. Long sums
 *  are cut into pieces of about 512 terms, which a second launch adds (Gemm_sum_kernel).
 *
 *  The pieces and the 8 x 8 blocks depend only on the size of the product: the result has always the same bits, whatever
 *  else is in the launch. They differ from those of Gemm_kernel by rounding.
 */

#ifndef __STACKED_GPU_TENSOR_HPP__
#define __STACKED_GPU_TENSOR_HPP__

#include "stacked/gpu/dense.hpp"
#if defined(__CUDACC__)
#include <mma.h>
#endif

namespace sirius::stacked::gpu {

/* older devices have no such units, the backend refuses to use this kernel there */
#if defined(__CUDACC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STACKED_HAVE_TENSOR
#endif

#if defined(STACKED_HAVE_TENSOR)
/// Part of a thread in an 8 x 8 block of the result.
using Tensor_sum = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 8, 8, 4, double>;
/// Part of a thread in 8 rows and 4 terms of the first matrix; the same of the second one.
using Tensor_a = nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 8, 8, 4, double, nvcuda::wmma::row_major>;
using Tensor_b = nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 8, 8, 4, double, nvcuda::wmma::col_major>;

STACKED_DEVICE void
tensor_zero(Tensor_sum& s)
{
    nvcuda::wmma::fill_fragment(s, 0.0);
}

/// Load p[l + 4 * row], l < 4, row < 8.
STACKED_DEVICE void
tensor_load(Tensor_a& f, double const* p)
{
    nvcuda::wmma::load_matrix_sync(f, p, 4);
}

STACKED_DEVICE void
tensor_load(Tensor_b& f, double const* p)
{
    nvcuda::wmma::load_matrix_sync(f, p, 4);
}

STACKED_DEVICE Tensor_a
tensor_negative(Tensor_a const& f)
{
    Tensor_a r;
    STACKED_UNROLL
    for (int i = 0; i < Tensor_a::num_elements; i++) {
        r.x[i] = -f.x[i];
    }
    return r;
}

/// s += A * B
STACKED_DEVICE void
tensor_multiply(int, Tensor_sum& s, Tensor_a const& a, Tensor_b const& b)
{
    nvcuda::wmma::mma_sync(s, a, b, s);
}

/// p[row + ld * column] = s
STACKED_DEVICE void
tensor_store(int, double* p, int ld, Tensor_sum const& s)
{
    nvcuda::wmma::store_matrix_sync(p, s, ld, nvcuda::wmma::mem_col_major);
}
#else
/* The same for a single thread: it makes its two elements alone from the whole blocks in shared memory. */
struct Tensor_sum
{
    double x[2];
};

struct Tensor_a
{
    double const* p;
    double sign;
};

struct Tensor_b
{
    double const* p;
};

STACKED_DEVICE void
tensor_zero(Tensor_sum& s)
{
    s.x[0] = s.x[1] = 0;
}

STACKED_DEVICE void
tensor_load(Tensor_a& f, double const* p)
{
    f = Tensor_a{p, 1.0};
}

STACKED_DEVICE void
tensor_load(Tensor_b& f, double const* p)
{
    f = Tensor_b{p};
}

STACKED_DEVICE Tensor_a
tensor_negative(Tensor_a const& f)
{
    return Tensor_a{f.p, -f.sign};
}

STACKED_DEVICE void
tensor_multiply(int tid, Tensor_sum& s, Tensor_a const& a, Tensor_b const& b)
{
    int const row = tid % 32 / 4;
    for (int i = 0; i < 2; i++) {
        int const col = 2 * (tid % 4) + i;
        for (int l = 0; l < 4; l++) {
            s.x[i] += a.sign * a.p[l + 4 * row] * b.p[l + 4 * col];
        }
    }
}

STACKED_DEVICE void
tensor_store(int tid, double* p, int ld, Tensor_sum const& s)
{
    int const row = tid % 32 / 4;
    for (int i = 0; i < 2; i++) {
        p[row + ld * (2 * (tid % 4) + i)] = s.x[i];
    }
}
#endif

/// Load rows of a complex matrix into two real ones in shared memory.
/** Element (r, l) gets the place l % 4 + 4 * r + (4 * rows + 4) * (l / 4): four terms of eight rows are contiguous as the
 *  tensor cores want them. The 4 extra elements put the next group of terms into other banks of the shared memory.
 *  A thread moves two neighbouring terms at a time. The numbers of rows and terms are filled up with zeros to multiples
 *  of 8 and 4.
 *
 *  \param [in] T         Number of threads.
 *  \param [in] r_first   M(r, l) = a[r + ld * l], otherwise a[l + ld * r].
 *  \param [in] rows      Number of rows in shared memory.
 *  \param [in] log_rows  2^log_rows >= rows
 *  \param [in] log_pairs 2^log_pairs is half of the number of terms for which there is room.
 */
template <int T>
STACKED_DEVICE void
tensor_load_tile(int tid, bool r_first, bool conj__, zc const* a, int64_t ld, int num_r, int num_l, int rows, int log_rows,
                 int log_pairs, double* re, double* im)
{
    constexpr int num_loads = 4;

    int const num_units = 1 << (log_rows + log_pairs);
    /* threads next to each other read neighbours in the device memory and write to different banks */
    auto place = [&](int e, int& r, int& l) {
        if (r_first) {
            r = (e >> 1) & ((1 << log_rows) - 1);
            l = 4 * (e >> (1 + log_rows)) + 2 * (e & 1);
        } else {
            r = e >> log_pairs;
            l = 2 * (e & ((1 << log_pairs) - 1));
        }
    };
    for (int e0 = tid; e0 < num_units; e0 += num_loads * T) {
        zc z[num_loads][2];
        STACKED_UNROLL
        for (int q = 0; q < num_loads; q++) {
            int r, l;
            place(e0 + q * T, r, l);
            z[q][0] = z[q][1] = zc{0, 0};
            if (e0 + q * T < num_units && r < num_r && l < num_l) {
                zc const* p = r_first ? a + r + ld * l : a + l + ld * r;
                z[q][0]     = p[0];
                if (l + 1 < num_l) {
                    z[q][1] = p[r_first ? ld : 1];
                }
            }
        }
        STACKED_UNROLL
        for (int q = 0; q < num_loads; q++) {
            int r, l;
            place(e0 + q * T, r, l);
            if (e0 + q * T < num_units && r < rows && l < num_l + 3) {
                int const i                      = l % 4 + 4 * r + (4 * rows + 4) * (l / 4);
                double const sign                = conj__ ? -1.0 : 1.0;
                *reinterpret_cast<zc*>(re + i) = zc{z[q][0].x, z[q][1].x};
                *reinterpret_cast<zc*>(im + i) = zc{sign * z[q][0].y, sign * z[q][1].y};
            }
        }
    }
}

struct Gemm_tensor_item
{
    Gemm_item g;
    /* the sum over k is made of so many pieces with so many terms each */
    int num_parts;
    int part;
    /* sums of the pieces, if there are more than one: m * n elements for each */
    zc* sums;
};

/// The number of pieces of a sum. It must not depend on anything else than the size of the product.
/** Many tiles are enough work for the device without that. */
inline int
gemm_num_parts(int m, int n, int k)
{
    int64_t const tiles = static_cast<int64_t>(num_tiles(m, 64)) * num_tiles(n, 64);
    int64_t const most  = std::max<int64_t>(1, 64 / tiles);
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(most, (k + 256) / 512)));
}

/// C = alpha op(A) op(B) + beta C
/** A block makes a tile of at most TM x TN elements for one piece of the sum, a warp 16 x 32 of them. */
template <int TM = 64, int TN = 64>
struct Gemm_tensor_kernel
{
    static constexpr int warps_m     = TM / 16;
    static constexpr int num_threads = 32 * warps_m * (TN / 32);
    static constexpr int num_shared  = 32 * (TM + TN + 2);
    /* 128 registers for a thread, of which the sums need 64 */
    static constexpr int min_blocks = 512 / num_threads;

    Gemm_tensor_item const* items;
    int const* prefix;
    int num_items;

    /// Rows of a tile. All tiles are about equal: 136 rows are 3 x 48 and not 64 + 64 + 8.
    STACKED_CONSTEXPR static int
    tile_rows(int n, int size)
    {
        int const num = num_tiles(n, size);
        return num_tiles(num_tiles(n, num), 8) * 8;
    }

    static int64_t
    num_blocks(int m, int n, int num_parts)
    {
        return static_cast<int64_t>(num_tiles(m, TM)) * num_tiles(n, TN) * num_parts;
    }

    struct State
    {
        zc const* a;
        zc const* b;
        int64_t lda, ldb;
        int conj_a, conj_b;
        /* What only the last phase needs is read again there: the sums leave few registers. These are the number of the
           job, the piece of its sum and the first element of the tile. */
        int job, part, i0, j0;
        /* number of terms, rows and columns of the tile; room for them in shared memory */
        int k, num_i, num_j;
        int rows_a, rows_b, log_a, log_b, log_pairs;
        Tensor_sum re[2][4];
        Tensor_sum im[2][4];
    };

    STACKED_DEVICE static int
    log2_up(int n)
    {
        int r = 0;
        while ((1 << r) < n) {
            r++;
        }
        return r;
    }

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int const i               = find_job(prefix, num_items, block);
        Gemm_tensor_item const& t = items[i];
        Gemm_item const& g        = t.g;
        block -= prefix[i];
        int const mt   = num_tiles(g.m, TM);
        int const nt   = num_tiles(g.n, TN);
        int const part = block / (mt * nt);
        block -= part * (mt * nt);
        s.job            = i;
        s.part           = part;
        s.rows_a         = tile_rows(g.m, TM);
        s.rows_b         = tile_rows(g.n, TN);
        s.i0             = s.rows_a * (block % mt);
        s.j0             = s.rows_b * (block / mt);
        int64_t const k0 = static_cast<int64_t>(t.part) * part;
        s.num_i          = g.m - s.i0 < s.rows_a ? g.m - s.i0 : s.rows_a;
        s.num_j          = g.n - s.j0 < s.rows_b ? g.n - s.j0 : s.rows_b;
        s.k              = g.k - k0 < t.part ? static_cast<int>(g.k - k0) : t.part;
        s.lda            = g.lda;
        s.ldb            = g.ldb;
        s.conj_a         = g.conj_a;
        s.conj_b         = g.conj_b;
        s.a              = g.a + (g.conj_a ? k0 + g.lda * s.i0 : s.i0 + g.lda * k0);
        s.b              = g.b + (g.conj_b ? s.j0 + g.ldb * k0 : k0 + g.ldb * s.j0);
        s.log_a = log2_up(s.rows_a);
        s.log_b = log2_up(s.rows_b);
        /* 32, 64 or 128 terms at once: a small tile leaves room for more of them */
        s.log_pairs = 4;
        while (s.log_pairs < 6 && (4 << s.log_pairs) * (s.rows_a + s.rows_b + 2) <= num_shared) {
            s.log_pairs++;
        }
        STACKED_UNROLL
        for (int x = 0; x < 2; x++) {
            STACKED_UNROLL
            for (int y = 0; y < 4; y++) {
                tensor_zero(s.re[x][y]);
                tensor_zero(s.im[x][y]);
            }
        }
        return 2 * num_tiles(s.k, 2 << s.log_pairs) + 2;
    }

    /// Add the loaded terms to NM x NN blocks of 8 x 8 elements.
    template <int NM, int NN>
    STACKED_DEVICE static void
    multiply(int tid, State& s, int i0, int j0, int num_l, double const* sa, double const* sb, int plane_a, int plane_b)
    {
        for (int l = 0; l < num_l; l += 4) {
            double const* pa = sa + (s.rows_a + 1) * l + 4 * i0;
            double const* pb = sb + (s.rows_b + 1) * l + 4 * j0;
            Tensor_a ar[NM], ai[NM], an[NM];
            Tensor_b br[NN], bi[NN];
            STACKED_UNROLL
            for (int x = 0; x < NM; x++) {
                tensor_load(ar[x], pa + 32 * x);
                tensor_load(ai[x], pa + 32 * x + plane_a);
                an[x] = tensor_negative(ai[x]);
            }
            STACKED_UNROLL
            for (int y = 0; y < NN; y++) {
                tensor_load(br[y], pb + 32 * y);
                tensor_load(bi[y], pb + 32 * y + plane_b);
            }
            STACKED_UNROLL
            for (int x = 0; x < NM; x++) {
                STACKED_UNROLL
                for (int y = 0; y < NN; y++) {
                    tensor_multiply(tid, s.re[x][y], ar[x], br[y]);
                    tensor_multiply(tid, s.im[x][y], ar[x], bi[y]);
                }
            }
            STACKED_UNROLL
            for (int x = 0; x < NM; x++) {
                STACKED_UNROLL
                for (int y = 0; y < NN; y++) {
                    tensor_multiply(tid, s.re[x][y], an[x], bi[y]);
                    tensor_multiply(tid, s.im[x][y], ai[x], br[y]);
                }
            }
        }
    }

    STACKED_DEVICE void
    phase(int ph, int tid, State& s, void* shm__) const
    {
        double* shm       = static_cast<double*>(shm__);
        int const terms   = 2 << s.log_pairs;
        int const steps   = num_tiles(s.k, terms);
        int const plane_a = terms * (s.rows_a + 1);
        int const plane_b = terms * (s.rows_b + 1);
        double* sb        = shm + 2 * plane_a;
        int const warp    = tid / 32;
        /* first elements of the warp in the tile */
        int const i0 = 16 * (warp % warps_m);
        int const j0 = 32 * (warp / warps_m);

        if (ph < 2 * steps) {
            int64_t const l0 = static_cast<int64_t>(ph / 2) * terms;
            int const num_l  = s.k - l0 < terms ? static_cast<int>(s.k - l0) : terms;
            if (ph % 2 == 0) {
                tensor_load_tile<num_threads>(tid, !s.conj_a, s.conj_a, s.a + (s.conj_a ? l0 : s.lda * l0), s.lda, s.num_i,
                                              num_l, s.rows_a, s.log_a, s.log_pairs, shm, shm + plane_a);
                tensor_load_tile<num_threads>(tid, s.conj_b, s.conj_b, s.b + (s.conj_b ? s.ldb * l0 : l0), s.ldb, s.num_j,
                                              num_l, s.rows_b, s.log_b, s.log_pairs, sb, sb + plane_b);
                return;
            }
            if (i0 >= s.num_i || j0 >= s.num_j) {
                return;
            }
            int const ny = num_tiles(s.num_j - j0, 8);
            auto for_n   = [&](auto m) {
                constexpr int NM = decltype(m)::value;
                if (ny >= 4) {
                    multiply<NM, 4>(tid, s, i0, j0, num_l, shm, sb, plane_a, plane_b);
                } else if (ny == 3) {
                    multiply<NM, 3>(tid, s, i0, j0, num_l, shm, sb, plane_a, plane_b);
                } else if (ny == 2) {
                    multiply<NM, 2>(tid, s, i0, j0, num_l, shm, sb, plane_a, plane_b);
                } else {
                    multiply<NM, 1>(tid, s, i0, j0, num_l, shm, sb, plane_a, plane_b);
                }
            };
            if (s.num_i - i0 > 8) {
                for_n(std::integral_constant<int, 2>{});
            } else {
                for_n(std::integral_constant<int, 1>{});
            }
            return;
        }

        /* which elements a thread has is not documented for all sizes of the blocks: the warps put them into shared
           memory, then the threads take what they like */
        int const size = s.rows_a * s.rows_b;
        if (ph == 2 * steps) {
            STACKED_UNROLL
            for (int y = 0; y < 4; y++) {
                STACKED_UNROLL
                for (int x = 0; x < 2; x++) {
                    int const i = i0 + 8 * x;
                    int const j = j0 + 8 * y;
                    if (i < s.num_i && j < s.num_j) {
                        tensor_store(tid, shm + i + s.rows_a * j, s.rows_a, s.re[x][y]);
                        tensor_store(tid, shm + size + i + s.rows_a * j, s.rows_a, s.im[x][y]);
                    }
                }
            }
            return;
        }
        Gemm_tensor_item const& t = items[s.job];
        Gemm_item const& g        = t.g;
        /* the pieces are only stored, alpha and beta are for their sum */
        bool const whole     = t.num_parts == 1;
        bool const overwrite = !whole || g.overwrite;
        int64_t const ldc    = whole ? g.ldc : g.m;
        zc const alpha       = whole ? g.alpha : zc{1, 0};
        zc const beta        = g.beta;
        zc* c = (whole ? g.c : t.sums + static_cast<int64_t>(g.m) * g.n * s.part) + s.i0 + ldc * s.j0;

        constexpr int num_loads = 4;
        for (int e0 = tid; e0 < (s.num_j << s.log_a); e0 += num_loads * num_threads) {
            zc old[num_loads];
            STACKED_UNROLL
            for (int q = 0; q < num_loads; q++) {
                int const e = e0 + q * num_threads;
                int const i = e & ((1 << s.log_a) - 1);
                int const j = e >> s.log_a;
                if (!overwrite && i < s.num_i && j < s.num_j) {
                    old[q] = c[i + ldc * j];
                }
            }
            STACKED_UNROLL
            for (int q = 0; q < num_loads; q++) {
                int const e = e0 + q * num_threads;
                int const i = e & ((1 << s.log_a) - 1);
                int const j = e >> s.log_a;
                if (i < s.num_i && j < s.num_j) {
                    int const p    = i + s.rows_a * j;
                    zc const r     = alpha * zc{shm[p], shm[size + p]};
                    c[i + ldc * j] = overwrite ? r : r + beta * old[q];
                }
            }
        }
    }
};

/// Add the pieces of the sums: C = alpha (S_1 + S_2 + ...) + beta C. A block makes 1024 elements.
struct Gemm_sum_kernel
{
    static constexpr int num_threads    = 128;
    static constexpr int block_elements = 1024;

    Gemm_tensor_item const* items;
    int const* prefix;
    int num_items;

    static int64_t
    num_blocks(int m, int n)
    {
        return (static_cast<int64_t>(m) * n + block_elements - 1) / block_elements;
    }

    struct State
    {
        Gemm_tensor_item t;
        int64_t first;
    };

    STACKED_DEVICE int
    begin(int block, State& s) const
    {
        int const i = find_job(prefix, num_items, block);
        s.t         = items[i];
        s.first     = static_cast<int64_t>(block - prefix[i]) * block_elements;
        return 1;
    }

    STACKED_DEVICE void
    phase(int, int tid, State& s, void*) const
    {
        constexpr int num_loads = 8;
        Gemm_item const& g      = s.t.g;
        int64_t const size      = static_cast<int64_t>(g.m) * g.n;
        for (int64_t e = s.first + tid; e < s.first + block_elements && e < size; e += num_threads) {
            zc sum{0, 0};
            for (int p = 0; p < s.t.num_parts; p += num_loads) {
                zc z[num_loads];
                STACKED_UNROLL
                for (int q = 0; q < num_loads; q++) {
                    if (p + q < s.t.num_parts) {
                        z[q] = s.t.sums[e + size * (p + q)];
                    }
                }
                STACKED_UNROLL
                for (int q = 0; q < num_loads; q++) {
                    if (p + q < s.t.num_parts) {
                        sum = sum + z[q];
                    }
                }
            }
            zc* c      = g.c + e % g.m + g.ldc * (e / g.m);
            zc const r = g.alpha * sum;
            *c         = g.overwrite ? r : r + g.beta * *c;
        }
    }
};

} // namespace sirius::stacked::gpu

#endif
