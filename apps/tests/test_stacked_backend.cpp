/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file test_stacked_backend.cpp
 *
 *  \brief Compare the batched kernels of the stacked engine with naive loops.
 *
 *  Every kernel receives a list of jobs of random sizes (zero included). It is also checked that a job gives the same
 *  result alone and in a list, and that broken jobs do not disturb the others.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <numeric>
#include <thread>
#if defined(STACKED_STANDALONE)
/* only the CUDA backend and this file, no other part of SIRIUS; see src/stacked/README.md */
#include "core/cmd_args.hpp"
#include "stacked/backend_cuda.hpp"
#include "stacked/failed_matrix.hpp"
namespace sirius {
static void
initialize(bool)
{
}
static void
finalize(bool)
{
}
const double twopi = 6.2831853071795864769;
namespace stacked {
std::unique_ptr<Backend>
make_backend(std::string const&, double share__)
{
    return make_backend_cuda(share__);
}
} // namespace stacked
} // namespace sirius
#else
#include "sirius.hpp"
#include "stacked/backend.hpp"
#include "stacked/failed_matrix.hpp"
#endif

using namespace sirius;
using namespace sirius::stacked;

/// True if all library functions behind the backend repeat their results to the last bit.
static bool
is_reproducible(Backend const& b__)
{
#if defined(SIRIUS_STACKED_CUDA_STANDIN)
    /* a failure is planted by position in the batch: such jobs are done by another solver; merged batches have another
       padding if the other jobs are different */
    char const* merge = std::getenv("SIRIUS_STACKED_EIG_MERGE");
    return b__.name() == "cpu" || (!std::getenv("CUDA_STANDIN_SYEV_FAIL") && merge && std::string(merge) == "0");
#else
    return b__.name() == "cpu";
#endif
}

static std::mt19937 rng(42);

static double
rnd(double a__ = -1, double b__ = 1)
{
    return std::uniform_real_distribution<double>(a__, b__)(rng);
}

static int
irnd(int a__, int b__)
{
    return std::uniform_int_distribution<int>(a__, b__)(rng);
}

template <typename T>
static std::vector<T>
random_vector(size_t n__)
{
    std::vector<T> v(n__);
    for (auto& e : v) {
        if constexpr (std::is_same_v<T, complex_t>) {
            e = complex_t(rnd(), rnd());
        } else {
            e = rnd();
        }
    }
    return v;
}

/// Host vector and its copy on the device.
template <typename T>
struct Pair
{
    std::vector<T> h;
    Device_array<T> d;
    Pair(Backend& b__, std::vector<T> v__)
        : h(std::move(v__))
        , d(b__, h.size())
    {
        d.upload(h.data());
    }
    std::vector<T>
    get() const
    {
        std::vector<T> v(h.size());
        d.download(v.data());
        return v;
    }
};

template <typename T>
static double
max_diff(std::vector<T> const& a__, std::vector<T> const& b__)
{
    double d{0};
    for (size_t i = 0; i < a__.size(); i++) {
        double x = std::abs(a__[i] - b__[i]);
        d        = std::isfinite(x) ? std::max(d, x) : 1e100;
    }
    return d;
}

static int num_failed{0};

static void
report(std::string label__, double diff__, double tol__)
{
    bool ok = diff__ <= tol__;
    num_failed += !ok;
    std::printf("%-46s %10.2e  %s\n", label__.c_str(), diff__, ok ? "OK" : "FAILED");
}

/// G-vectors of a shifted sphere in the box.
struct Sphere_data
{
    std::array<int, 3> box;
    std::vector<std::array<int, 3>> g;
    std::vector<int> index;
    /* the radius is given in units of the box; the order is random or that of SIRIUS, one z-column after the other */
    Sphere_data(std::array<int, 3> box__, double radius__ = 0.25, bool columns__ = false)
        : box(box__)
    {
        std::array<double, 3> k{rnd(-0.5, 0.5), rnd(-0.5, 0.5), rnd(-0.5, 0.5)};
        for (int i = -box[0] / 4; i <= box[0] / 4; i++) {
            for (int j = -box[1] / 4; j <= box[1] / 4; j++) {
                for (int l = -box[2] / 4; l <= box[2] / 4; l++) {
                    double r = std::pow((i + k[0]) / box[0], 2) + std::pow((j + k[1]) / box[1], 2) +
                               std::pow((l + k[2]) / box[2], 2);
                    if (r < radius__ * radius__) {
                        g.push_back({i, j, l});
                    }
                }
            }
        }
        if (!columns__) {
            std::shuffle(g.begin(), g.end(), rng);
        }
        for (auto& v : g) {
            int x[3];
            for (int i : {0, 1, 2}) {
                x[i] = (v[i] + box[i]) % box[i];
            }
            index.push_back(x[0] + box[0] * (x[1] + box[1] * x[2]));
        }
    }
};

static std::vector<complex_t>
naive_to_real(Sphere_data const& s__, complex_t const* psi__)
{
    auto& b = s__.box;
    std::vector<complex_t> f(b[0] * b[1] * b[2], 0.0);
    for (size_t ig = 0; ig < s__.g.size(); ig++) {
        int ir{0};
        for (int z = 0; z < b[2]; z++) {
            for (int y = 0; y < b[1]; y++) {
                for (int x = 0; x < b[0]; x++, ir++) {
                    double phi = twopi * (double(s__.g[ig][0] * x) / b[0] + double(s__.g[ig][1] * y) / b[1] +
                                          double(s__.g[ig][2] * z) / b[2]);
                    f[ir] += psi__[ig] * std::exp(complex_t(0, phi));
                }
            }
        }
    }
    return f;
}

static std::vector<complex_t>
naive_to_reciprocal(Sphere_data const& s__, std::vector<complex_t> const& f__)
{
    auto& b = s__.box;
    std::vector<complex_t> r(s__.g.size(), 0.0);
    for (size_t ig = 0; ig < s__.g.size(); ig++) {
        int ir{0};
        for (int z = 0; z < b[2]; z++) {
            for (int y = 0; y < b[1]; y++) {
                for (int x = 0; x < b[0]; x++, ir++) {
                    double phi = twopi * (double(s__.g[ig][0] * x) / b[0] + double(s__.g[ig][1] * y) / b[1] +
                                          double(s__.g[ig][2] * z) / b[2]);
                    r[ig] += f__[ir] * std::exp(complex_t(0, -phi));
                }
            }
        }
        r[ig] /= f__.size();
    }
    return r;
}

static void
test_fft(Backend& b__)
{
    std::vector<std::array<int, 3>> boxes({{8, 9, 10}, {12, 15, 8}, {16, 10, 18}, {5, 6, 4}});

    std::vector<std::unique_ptr<Sphere_data>> spheres;
    std::vector<std::unique_ptr<Pair<int>>> index;
    std::vector<std::unique_ptr<Pair<complex_t>>> psi, hpsi;
    std::vector<std::unique_ptr<Pair<double>>> v, ekin, rho;
    /* potentials are shared by several jobs */
    std::vector<std::array<int, 4>> vidx;
    for (auto& b : boxes) {
        std::array<int, 4> idx;
        for (int i = 0; i < 4; i++) {
            idx[i] = v.size();
            v.push_back(std::make_unique<Pair<double>>(b__, random_vector<double>(b[0] * b[1] * b[2])));
            rho.push_back(std::make_unique<Pair<double>>(b__, random_vector<double>(b[0] * b[1] * b[2])));
        }
        vidx.push_back(idx);
    }

    std::vector<Local_job> jobs;
    std::vector<Density_job> djobs;
    std::vector<int> nvec({3, 0, 1, 9, 2, 17, 5, 1, 1, 2});
    for (int i = 0; i < 10; i++) {
        int ib = i % 4;
        /* for the same potential the number of spins must be the same */
        int nspin = (ib == 1) ? 2 : 1;
        spheres.push_back(std::make_unique<Sphere_data>(boxes[ib]));
        auto& s = *spheres.back();
        int ngk = s.g.size();
        int ld  = ngk * nspin + irnd(0, 3);
        index.push_back(std::make_unique<Pair<int>>(b__, s.index));
        psi.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(ld * nvec[i])));
        hpsi.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(ld * nvec[i])));
        ekin.push_back(std::make_unique<Pair<double>>(b__, random_vector<double>(ngk)));
        Local_job j;
        j.box       = boxes[ib];
        j.ngk       = ngk;
        j.nvec      = nvec[i];
        j.nspin     = nspin;
        j.box_index = index.back()->d.data();
        j.ekin      = ekin.back()->d.data();
        j.psi       = psi.back()->d.data();
        j.ld_psi    = ld;
        j.hpsi      = hpsi.back()->d.data();
        j.ld_hpsi   = ld;
        Density_job d;
        d.box       = j.box;
        d.ngk       = j.ngk;
        d.nvec      = j.nvec;
        d.nspin     = nspin;
        d.box_index = j.box_index;
        d.psi       = j.psi;
        d.ld_psi    = ld;
        for (int l = 0; l < nvec[i]; l++) {
            d.weight.push_back(rnd(0, 1));
        }
        for (int c = 0; c < nspin * nspin; c++) {
            j.v[c]   = v[vidx[ib][c]]->d.data();
            d.rho[c] = rho[vidx[ib][c]]->d.data();
        }
        jobs.push_back(j);
        djobs.push_back(d);
    }
    b__.apply_local(jobs);
    std::vector<std::vector<complex_t>> batch;
    for (auto& e : hpsi) {
        batch.push_back(e->get());
    }
    double diff{0};
    std::vector<std::vector<double>> rho_ref;
    for (auto& e : rho) {
        rho_ref.push_back(e->h);
    }
    for (int i = 0; i < 10; i++) {
        int ib  = i % 4;
        auto& s = *spheres[i];
        auto& j = jobs[i];
        auto rs = hpsi[i]->h;
        for (int l = 0; l < j.nvec; l++) {
            std::array<std::vector<complex_t>, 2> f, g;
            for (int is = 0; is < j.nspin; is++) {
                f[is] = naive_to_real(s, &psi[i]->h[j.ld_psi * l + j.ngk * is]);
            }
            int nr = f[0].size();
            g[0].resize(nr);
            g[1].resize(nr);
            for (int ir = 0; ir < nr; ir++) {
                auto pv  = [&](int c) { return v[vidx[ib][c]]->h[ir]; };
                auto prh = [&](int c) -> double& { return rho_ref[vidx[ib][c]][ir]; };
                double w = djobs[i].weight[l];
                if (j.nspin == 1) {
                    g[0][ir] = pv(0) * f[0][ir];
                    prh(0) += w * std::norm(f[0][ir]);
                } else {
                    g[0][ir] = pv(0) * f[0][ir] + complex_t(pv(2), -pv(3)) * f[1][ir];
                    g[1][ir] = pv(1) * f[1][ir] + complex_t(pv(2), pv(3)) * f[0][ir];
                    prh(0) += w * std::norm(f[0][ir]);
                    prh(1) += w * std::norm(f[1][ir]);
                    auto z = f[0][ir] * std::conj(f[1][ir]);
                    prh(2) += 2 * w * z.real();
                    prh(3) -= 2 * w * z.imag();
                }
            }
            for (int is = 0; is < j.nspin; is++) {
                auto h = naive_to_reciprocal(s, g[is]);
                for (int ig = 0; ig < j.ngk; ig++) {
                    rs[j.ld_hpsi * l + j.ngk * is + ig] =
                            h[ig] + ekin[i]->h[ig] * psi[i]->h[j.ld_psi * l + j.ngk * is + ig];
                }
            }
        }
        diff = std::max(diff, max_diff(rs, batch[i]));
    }
    report("apply_local", diff, 1e-13);

    b__.add_density(djobs);
    diff = 0;
    std::vector<std::vector<double>> rho_batch;
    for (size_t i = 0; i < rho.size(); i++) {
        rho_batch.push_back(rho[i]->get());
        diff = std::max(diff, max_diff(rho_batch.back(), rho_ref[i]));
    }
    report("add_density", diff, 1e-10);

    /* alone */
    diff = 0;
    for (int i = 0; i < 10; i++) {
        b__.apply_local({jobs[i]});
        diff = std::max(diff, max_diff(hpsi[i]->get(), batch[i]));
    }
    report("apply_local, alone vs batch", diff, b__.name() == "cpu" ? 0 : 1e-14);
    diff = 0;
    for (auto& e : rho) {
        e->d.upload(e->h.data());
    }
    for (int ib = 3; ib >= 0; ib--) {
        std::vector<Density_job> dj;
        for (int i = ib; i < 10; i += 4) {
            dj.push_back(djobs[i]);
        }
        b__.add_density(dj);
    }
    for (size_t i = 0; i < rho.size(); i++) {
        diff = std::max(diff, max_diff(rho[i]->get(), rho_batch[i]));
    }
    report("add_density, alone vs batch", diff, b__.name() == "cpu" ? 0 : 1e-12);
}

static void
test_gemm(Backend& b__)
{
    std::vector<Gemm_job> jobs;
    std::vector<std::unique_ptr<Pair<complex_t>>> a, b, c;
    std::vector<std::array<int, 3>> sizes({{0, 3, 4},
                                           {5, 0, 2},
                                           {6, 4, 0},
                                           {1, 1, 1},
                                           {300, 40, 80},
                                           {2000, 60, 120},
                                           /* long sums are made in pieces */
                                           {9, 17, 1500},
                                           {70, 45, 3000},
                                           {5, 130, 1003}});
    for (int i = 0; i < 40; i++) {
        sizes.push_back({irnd(1, 90), irnd(1, 40), irnd(1, 90)});
    }
    std::vector<std::vector<complex_t>> ref;
    int i{0};
    for (auto s : sizes) {
        Gemm_job j;
        j.op_a  = (i % 2) ? 'C' : 'N';
        j.op_b  = (i % 3) ? 'N' : 'C';
        j.m     = s[0];
        j.n     = s[1];
        j.k     = s[2];
        j.alpha = (i % 4 == 0) ? complex_t(1, 0) : complex_t(rnd(), rnd());
        j.beta  = (i % 5 < 2) ? complex_t(0, 0) : complex_t(rnd(), (i % 5 == 3) ? 0 : rnd());
        j.lda   = (j.op_a == 'N' ? j.m : j.k) + irnd(1, 3);
        j.ldb   = (j.op_b == 'N' ? j.k : j.n) + irnd(1, 3);
        j.ldc   = j.m + irnd(1, 3);
        a.push_back(
                std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(j.lda * (j.op_a == 'N' ? j.k : j.m))));
        b.push_back(
                std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(j.ldb * (j.op_b == 'N' ? j.n : j.k))));
        auto cv = random_vector<complex_t>(j.ldc * j.n);
        auto r  = cv;
        for (int m = 0; m < j.m; m++) {
            for (int n = 0; n < j.n; n++) {
                complex_t z{0, 0};
                for (int k = 0; k < j.k; k++) {
                    auto za = (j.op_a == 'N') ? a.back()->h[m + j.lda * k] : std::conj(a.back()->h[k + j.lda * m]);
                    auto zb = (j.op_b == 'N') ? b.back()->h[k + j.ldb * n] : std::conj(b.back()->h[n + j.ldb * k]);
                    z += za * zb;
                }
                r[m + j.ldc * n] = j.alpha * z + j.beta * cv[m + j.ldc * n];
                if (j.beta == complex_t(0, 0)) {
                    /* the input must not be read */
                    cv[m + j.ldc * n] = std::numeric_limits<double>::quiet_NaN();
                }
            }
        }
        ref.push_back(r);
        c.push_back(std::make_unique<Pair<complex_t>>(b__, cv));
        j.a = a.back()->d.data();
        j.b = b.back()->d.data();
        j.c = c.back()->d.data();
        jobs.push_back(j);
        i++;
    }
    b__.gemm(jobs);
    double diff{0};
    for (size_t i = 0; i < jobs.size(); i++) {
        diff = std::max(diff, max_diff(c[i]->get(), ref[i]));
    }
    report("gemm", diff, 1e-11);
}

/// Random positive definite matrix.
static std::vector<complex_t>
random_hpd(int n__, int ld__, double shift__)
{
    auto x = random_vector<complex_t>(n__ * n__);
    std::vector<complex_t> a(ld__ * n__, complex_t(7, 7));
    for (int i = 0; i < n__; i++) {
        for (int j = 0; j < n__; j++) {
            complex_t z{i == j ? shift__ : 0.0, 0};
            for (int k = 0; k < n__; k++) {
                z += std::conj(x[k + n__ * i]) * x[k + n__ * j];
            }
            a[i + ld__ * j] = z;
        }
    }
    return a;
}

static void
test_lapack(Backend& b__)
{
    std::vector<int> sizes({5, 0, 1, 40, 17, 8, 90, 33, 2, 64, 31, 32, 97, 130, 250});
    /* jobs 3 and 5 are broken: not positive definite and NaN */
    std::vector<Potrf_job> pjobs;
    std::vector<Trsm_job> tjobs;
    std::vector<Heevd_job> hjobs;
    std::vector<std::unique_ptr<Pair<complex_t>>> a, b, h;
    for (size_t i = 0; i < sizes.size(); i++) {
        int n   = sizes[i];
        int ld  = n + irnd(0, 3);
        auto av = random_hpd(n, ld, 1);
        auto hv = random_hpd(n, ld, -0.3 * n);
        if (i == 3) {
            av[20 + ld * 20] = -5;
        }
        if (i == 5) {
            av[2 + ld * 3] = std::numeric_limits<double>::quiet_NaN();
            hv[2 + ld * 3] = std::numeric_limits<double>::quiet_NaN();
        }
        a.push_back(std::make_unique<Pair<complex_t>>(b__, av));
        h.push_back(std::make_unique<Pair<complex_t>>(b__, hv));
        Potrf_job p;
        p.n   = n;
        p.lda = ld;
        p.a   = a.back()->d.data();
        pjobs.push_back(p);
        Heevd_job e;
        e.n   = n;
        e.lda = ld;
        e.a   = h.back()->d.data();
        hjobs.push_back(e);
    }
    b__.potrf(pjobs);
    double diff{0};
    bool info_ok{true};
    for (size_t i = 0; i < sizes.size(); i++) {
        if (i == 3 || i == 5) {
            info_ok = info_ok && (pjobs[i].info > 0);
            continue;
        }
        info_ok = info_ok && (pjobs[i].info == 0);
        int n   = sizes[i];
        int ld  = pjobs[i].lda;
        auto u  = a[i]->get();
        for (int r = 0; r < n; r++) {
            for (int c = r; c < n; c++) {
                complex_t z{0, 0};
                for (int k = 0; k <= r; k++) {
                    z += std::conj(u[k + ld * r]) * u[k + ld * c];
                }
                diff = std::max(diff, std::abs(z - a[i]->h[r + ld * c]));
            }
        }
        Trsm_job t;
        t.m   = irnd(0, 700);
        t.n   = n;
        t.ldu = ld;
        t.ldb = t.m + 1;
        t.u   = a[i]->d.data();
        b.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(t.ldb * n)));
        t.b = b.back()->d.data();
        tjobs.push_back(t);
    }
    report("potrf", diff, 1e-11);
    report("potrf, broken jobs are found", info_ok ? 0 : 1, 0);

    b__.trsm(tjobs);
    diff = 0;
    size_t ij{0};
    for (size_t i = 0; i < sizes.size(); i++) {
        if (i == 3 || i == 5) {
            continue;
        }
        auto& t = tjobs[ij];
        auto x  = b[ij]->get();
        auto u  = a[i]->get();
        for (int m = 0; m < t.m; m++) {
            for (int n = 0; n < t.n; n++) {
                complex_t z{0, 0};
                for (int k = 0; k <= n; k++) {
                    z += x[m + t.ldb * k] * u[k + t.ldu * n];
                }
                diff = std::max(diff, std::abs(z - b[ij]->h[m + t.ldb * n]));
            }
        }
        ij++;
    }
    report("trsm", diff, 1e-11);

    b__.heevd(hjobs);
    diff    = 0;
    info_ok = true;
    for (size_t i = 0; i < sizes.size(); i++) {
        if (i == 5) {
            info_ok = info_ok && (hjobs[i].info != 0);
            continue;
        }
        info_ok = info_ok && (hjobs[i].info == 0);
        int n   = sizes[i];
        int ld  = hjobs[i].lda;
        auto z  = h[i]->get();
        for (int j = 0; j < n; j++) {
            if (j && hjobs[i].eval[j] < hjobs[i].eval[j - 1]) {
                info_ok = false;
            }
            for (int r = 0; r < n; r++) {
                complex_t s = -hjobs[i].eval[j] * z[r + ld * j];
                for (int k = 0; k < n; k++) {
                    s += h[i]->h[r + ld * k] * z[k + ld * j];
                }
                diff = std::max(diff, std::abs(s));
            }
            for (int k = 0; k <= j; k++) {
                complex_t s = (k == j) ? -1.0 : 0.0;
                for (int r = 0; r < n; r++) {
                    s += std::conj(z[r + ld * k]) * z[r + ld * j];
                }
                diff = std::max(diff, std::abs(s));
            }
        }
    }
    report("heevd", diff, 1e-10);
    report("heevd, info and order of eigen-values", info_ok ? 0 : 1, 0);
}

/// Matrices with degenerate levels, as crystals with symmetry have them.
/** cuSOLVER returns some of these levels in the wrong order by a rounding error. Sizes 48 and 64 are not extended for the
 *  batched solver, so that the second attempt with the standard solver gets the same matrix. Large crystals have sizes up
 *  to about 1200. Residuals are computed for each step__-th vector. */
static void
test_heevd_degenerate(Backend& b__, std::string label__, std::array<int, 3> sizes__, int num__, int step__)
{
    std::vector<Heevd_job> jobs;
    std::vector<std::unique_ptr<Pair<complex_t>>> h;
    for (int i = 0; i < num__; i++) {
        int const n = sizes__[i % 3];
        std::vector<double> level;
        while (static_cast<int>(level.size()) < n) {
            double const e = 0.001 * irnd(-1500, 3000);
            level.insert(level.end(), irnd(1, 3), e);
        }
        std::vector<complex_t> a(n * n);
        for (int j = 0; j < n; j++) {
            a[j + n * j] = level[j];
        }
        /* a = P a P with reflections P = 1 - 2 |v><v| */
        for (int k = 0; k < 8; k++) {
            auto v = random_vector<complex_t>(n);
            double s{0};
            for (auto& x : v) {
                s += std::norm(x);
            }
            std::vector<complex_t> w(n);
            complex_t vw{0};
            for (int c = 0; c < n; c++) {
                v[c] /= std::sqrt(s);
                for (int r = 0; r < n; r++) {
                    w[r] += a[r + n * c] * v[c];
                }
            }
            for (int r = 0; r < n; r++) {
                vw += std::conj(v[r]) * w[r];
            }
            for (int c = 0; c < n; c++) {
                for (int r = 0; r < n; r++) {
                    a[r + n * c] += -2.0 * (v[r] * std::conj(w[c]) + w[r] * std::conj(v[c])) +
                                    4.0 * vw.real() * v[r] * std::conj(v[c]);
                }
            }
        }
        h.push_back(std::make_unique<Pair<complex_t>>(b__, a));
        Heevd_job e;
        e.n   = n;
        e.lda = n;
        e.a   = h.back()->d.data();
        jobs.push_back(e);
    }
    b__.heevd(jobs);
    double diff{0};
    int num_bad{0};
    for (int i = 0; i < num__; i++) {
        auto const& e = jobs[i];
        if (e.info != 0 || !std::is_sorted(e.eval.begin(), e.eval.end())) {
            num_bad++;
            continue;
        }
        auto z = h[i]->get();
        for (int j = 0; j < e.n; j += step__) {
            for (int r = 0; r < e.n; r++) {
                complex_t s = -e.eval[j] * z[r + e.n * j];
                for (int k = 0; k < e.n; k++) {
                    /* the solver reads the upper triangle */
                    s += (r <= k ? h[i]->h[r + e.n * k] : std::conj(h[i]->h[k + e.n * r])) * z[k + e.n * j];
                }
                diff = std::max(diff, std::abs(s));
            }
        }
    }
    double const tol = std::max(1e-12, 2e-14 * jobs.back().n);
    report("heevd, " + label__, diff, tol);
    report("heevd, " + label__ + ", number of failures", num_bad, 0);

    /* the last one alone */
    auto const& last = *h.back();
    Pair<complex_t> single(b__, last.h);
    std::vector<Heevd_job> job(1);
    job[0].n   = jobs.back().n;
    job[0].lda = jobs.back().n;
    job[0].a   = single.d.data();
    b__.heevd(job);
    diff = job[0].info;
    for (int j = 0; j < job[0].n && job[0].info == 0; j++) {
        diff = std::max(diff, std::abs(job[0].eval[j] - jobs.back().eval[j]));
    }
    if (is_reproducible(b__)) {
        auto x = single.get();
        auto y = h.back()->get();
        diff += x == y ? 0 : 1;
    }
    report("heevd, " + label__ + ", one of them alone", diff, is_reproducible(b__) ? 0 : tol);
}

/// A step of the band solver: many matrices, but only few of them have the same size.
/** The device pads neighbours to one size. The result is compared with the solver of the CPU, and there must be fewer
 *  calls of the library than sizes. */
static void
test_heevd_mixed(Backend& b__)
{
    std::vector<int> sizes;
    for (int i = 0; i < 40; i++) {
        sizes.push_back(irnd(1, 230));
    }
    sizes.insert(sizes.end(), {31, 32, 33, 128, 129, 300});
    std::vector<Heevd_job> jobs, ref;
    std::vector<std::unique_ptr<Pair<complex_t>>> h;
    std::vector<std::vector<complex_t>> r;
    for (int n : sizes) {
        h.push_back(std::make_unique<Pair<complex_t>>(b__, random_hpd(n, n, -0.5 * n)));
        Heevd_job e;
        e.n = e.lda = n;
        e.a         = h.back()->d.data();
        jobs.push_back(e);
        r.push_back(h.back()->h);
        e.a = r.back().data();
        ref.push_back(e);
    }
    auto count = [&]() {
        int64_t c{0};
        for (auto const& e : b__.stats().eig) {
            c += e.num_calls;
        }
        return c;
    };
    auto const before   = count();
    auto const repeated = b__.stats().num_eig_repeated;
    b__.heevd(jobs);
    auto const num_calls = count() - before;
    double diff_eval{0};
    double diff{0};
    int num_bad{0};
    for (size_t i = 0; i < jobs.size(); i++) {
        int const n = sizes[i];
        heevd_host(ref[i]);
        if (jobs[i].info) {
            num_bad++;
            continue;
        }
        diff_eval    = std::max(diff_eval, max_diff(jobs[i].eval, ref[i].eval) / n);
        auto const z = h[i]->get();
        for (int j = 0; j < n; j += 1 + n / 16) {
            for (int k = 0; k < n; k++) {
                complex_t s = -jobs[i].eval[j] * z[k + n * j];
                complex_t o = k == j ? -1 : 0;
                for (int l = 0; l < n; l++) {
                    s += h[i]->h[k + n * l] * z[l + n * j];
                    o += std::conj(z[l + n * k]) * z[l + n * j];
                }
                diff = std::max({diff, std::abs(s) / n, std::abs(o)});
            }
        }
    }
    report("heevd, mixed sizes, eigen-values / n", diff_eval, 1e-13);
    report("heevd, mixed sizes, eigen-vectors", diff, 1e-12);
    report("heevd, mixed sizes, number of failures", num_bad, 0);
    char const* merge  = std::getenv("SIRIUS_STACKED_EIG_MERGE");
    char const* method = std::getenv("SIRIUS_STACKED_EIG");
    /* matrices which are repeated one by one count, too */
    if (b__.name() != "cpu" && b__.stats().num_eig_repeated == repeated && !method &&
        !(merge && std::string(merge) == "0")) {
        /* sizes after padding: 4 up to 32, 6 up to 128, 4 up to 256, 1 */
        std::printf("%i matrices in %lld calls of the library\n", static_cast<int>(jobs.size()),
                    static_cast<long long>(num_calls));
        report("heevd, mixed sizes, batches are merged", num_calls <= 8 ? 0 : 1, 0);
    }
}

static void
test_projectors(Backend& b__)
{
    std::vector<Projector_job> jobs;
    std::vector<std::unique_ptr<Pair<complex_t>>> f, z, p;
    /* plane waves, functions of atom types, atoms, projectors */
    std::vector<std::array<int, 4>> sizes({{50, 3, 2, 5}, {0, 2, 1, 2}, {7, 4, 1, 0}, {1001, 21, 5, 90}, {1, 1, 1, 1}});
    for (auto& sz : sizes) {
        size_t m = sz[0];
        f.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(m * sz[1])));
        z.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(m * sz[2])));
        p.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(m * sz[3] + 3)));
        Projector_job j;
        j.m     = sz[0];
        j.src   = f.back()->d.data();
        j.phase = z.back()->d.data();
        j.dst   = p.back()->d.data();
        for (int i = 0; i < sz[3]; i++) {
            j.col.push_back((5 * i + 1) % sz[1]);
            j.phase_col.push_back((3 * i) % sz[2]);
        }
        jobs.push_back(j);
    }
    b__.make_projectors(jobs);
    double diff{0};
    for (size_t i = 0; i < jobs.size(); i++) {
        auto& j = jobs[i];
        /* what is behind the last projector must not change */
        auto x = p[i]->h;
        for (size_t l = 0; l < j.col.size(); l++) {
            for (int ig = 0; ig < j.m; ig++) {
                x[ig + j.m * l] = f[i]->h[ig + j.m * j.col[l]] * z[i]->h[ig + j.m * j.phase_col[l]];
            }
        }
        diff = std::max(diff, max_diff(x, p[i]->get()));
    }
    report("projectors", diff, 1e-15);
}

static void
test_residuals(Backend& b__)
{
    std::vector<Residual_job> jobs;
    std::vector<Copy_job> cjobs;
    std::vector<std::unique_ptr<Pair<complex_t>>> h, s, r, c;
    std::vector<std::unique_ptr<Pair<double>>> hd, od;
    std::vector<std::array<int, 2>> sizes({{50, 3}, {0, 2}, {7, 0}, {1001, 21}, {333, 1}});
    for (auto& sz : sizes) {
        int m  = sz[0];
        int n  = sz[1];
        int ld = m + 2;
        h.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(ld * n)));
        s.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(ld * n)));
        r.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(ld * n)));
        c.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(ld * n)));
        hd.push_back(std::make_unique<Pair<double>>(b__, random_vector<double>(m)));
        od.push_back(std::make_unique<Pair<double>>(b__, random_vector<double>(m)));
        Residual_job j;
        j.m       = m;
        j.n       = n;
        j.ld_hpsi = j.ld_spsi = j.ld_res = ld;
        j.hpsi                           = h.back()->d.data();
        j.spsi                           = s.back()->d.data();
        j.res                            = r.back()->d.data();
        j.h_diag                         = hd.back()->d.data();
        j.o_diag                         = od.back()->d.data();
        j.eval                           = random_vector<double>(n);
        jobs.push_back(j);
        Copy_job k;
        k.m      = m;
        k.src    = j.hpsi;
        k.ld_src = ld;
        for (int i = n - 1; i >= 0; i -= 2) {
            k.col.push_back(i);
        }
        k.dst    = c.back()->d.data();
        k.ld_dst = ld;
        cjobs.push_back(k);
    }
    /* zero residual */
    std::vector<complex_t> zero(jobs[0].ld_hpsi, 0.0);
    std::copy(zero.begin(), zero.end(), h[0]->h.begin() + jobs[0].ld_hpsi);
    std::copy(zero.begin(), zero.end(), s[0]->h.begin() + jobs[0].ld_hpsi);
    h[0]->d.upload(h[0]->h.data());
    s[0]->d.upload(s[0]->h.data());

    b__.residuals(jobs);
    b__.copy(cjobs);
    double diff{0};
    double diff_c{0};
    for (size_t i = 0; i < jobs.size(); i++) {
        auto& j = jobs[i];
        auto x  = r[i]->h;
        for (int l = 0; l < j.n; l++) {
            double n0{0}, n1{0};
            for (int m = 0; m < j.m; m++) {
                auto& z = x[m + j.ld_res * l];
                z       = h[i]->h[m + j.ld_hpsi * l] - j.eval[l] * s[i]->h[m + j.ld_spsi * l];
                n0 += std::norm(z);
                double p = hd[i]->h[m] - j.eval[l] * od[i]->h[m];
                z /= 0.5 * (1 + p + std::sqrt(1 + (p - 1) * (p - 1)));
                n1 += std::norm(z);
            }
            for (int m = 0; m < j.m && n1 > 0; m++) {
                x[m + j.ld_res * l] /= std::sqrt(n1);
            }
            diff = std::max(diff, std::abs(j.norm[l] - std::sqrt(n0)));
        }
        diff   = std::max(diff, max_diff(x, r[i]->get()));
        auto y = c[i]->h;
        for (size_t l = 0; l < cjobs[i].col.size(); l++) {
            for (int m = 0; m < j.m; m++) {
                y[m + j.ld_hpsi * l] = h[i]->h[m + j.ld_hpsi * cjobs[i].col[l]];
            }
        }
        diff_c = std::max(diff_c, max_diff(y, c[i]->get()));
    }
    report("residuals", diff, 1e-12);
    report("copy", diff_c, 0);
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* transforms of all lengths and of realistic size, compared with a slow transform along the three directions */

static void
slow_fft(std::vector<complex_t>& f__, std::array<int, 3> const& box__, int sign__)
{
    int stride{1};
    for (int d = 0; d < 3; d++) {
        int n = box__[d];
        std::vector<complex_t> w(n);
        for (int i = 0; i < n; i++) {
            w[i] = std::polar(1.0, sign__ * twopi * i / n);
        }
        std::vector<complex_t> line(n);
        for (size_t i = 0; i < f__.size(); i++) {
            if ((i / stride) % n) {
                continue;
            }
            for (int k = 0; k < n; k++) {
                complex_t z{0, 0};
                for (int j = 0, jk = 0; j < n; j++) {
                    z += f__[i + size_t(stride) * j] * w[jk];
                    jk += k;
                    jk -= jk >= n ? n : 0;
                }
                line[k] = z;
            }
            for (int k = 0; k < n; k++) {
                f__[i + size_t(stride) * k] = line[k];
            }
        }
        stride *= n;
    }
}

/// Compare apply_local and add_density for one job with any set of plane waves.
static double
compare_local(Backend& b__, std::array<int, 3> box__, std::vector<int> index__, int nvec__, int nspin__)
{
    int nr  = box__[0] * box__[1] * box__[2];
    int ngk = index__.size();
    int ld  = ngk * nspin__ + 1;
    Pair<int> index(b__, index__);
    Pair<double> v(b__, random_vector<double>(size_t(nr) * 4));
    Pair<double> rho(b__, random_vector<double>(size_t(nr) * 4));
    Pair<double> ekin(b__, random_vector<double>(ngk));
    Pair<complex_t> psi(b__, random_vector<complex_t>(size_t(ld) * nvec__));
    Pair<complex_t> hpsi(b__, random_vector<complex_t>(size_t(ld) * nvec__));

    Local_job j;
    Density_job d;
    j.box = d.box = box__;
    j.ngk = d.ngk = ngk;
    j.nvec = d.nvec = nvec__;
    j.nspin = d.nspin = nspin__;
    j.box_index = d.box_index = index.d.data();
    j.psi = d.psi = psi.d.data();
    j.ld_psi = d.ld_psi = ld;
    j.ekin              = ekin.d.data();
    j.hpsi              = hpsi.d.data();
    j.ld_hpsi           = ld;
    for (int i = 0; i < nspin__ * nspin__; i++) {
        j.v[i]   = v.d.data() + size_t(nr) * i;
        d.rho[i] = rho.d.data() + size_t(nr) * i;
    }
    d.weight = random_vector<double>(nvec__);
    b__.apply_local({j});
    b__.add_density({d});

    auto h = hpsi.h;
    auto r = rho.h;
    for (int l = 0; l < nvec__; l++) {
        std::array<std::vector<complex_t>, 2> f;
        for (int is = 0; is < nspin__; is++) {
            f[is].assign(nr, 0.0);
            for (int ig = 0; ig < ngk; ig++) {
                f[is][index__[ig]] = psi.h[ig + ngk * is + size_t(ld) * l];
            }
            slow_fft(f[is], box__, 1);
        }
        for (int ir = 0; ir < nr; ir++) {
            auto V   = [&](int i) { return v.h[ir + size_t(nr) * i]; };
            auto R   = [&](int i) -> double& { return r[ir + size_t(nr) * i]; };
            double w = d.weight[l];
            auto up  = f[0][ir];
            R(0) += w * std::norm(up);
            if (nspin__ == 1) {
                f[0][ir] = V(0) * up;
            } else {
                auto dn = f[1][ir];
                auto z  = up * std::conj(dn);
                R(1) += w * std::norm(dn);
                R(2) += 2 * w * z.real();
                R(3) -= 2 * w * z.imag();
                f[0][ir] = V(0) * up + complex_t(V(2), -V(3)) * dn;
                f[1][ir] = V(1) * dn + complex_t(V(2), V(3)) * up;
            }
        }
        for (int is = 0; is < nspin__; is++) {
            slow_fft(f[is], box__, -1);
            for (int ig = 0; ig < ngk; ig++) {
                size_t i = ig + ngk * is + size_t(ld) * l;
                h[i]     = f[is][index__[ig]] / double(nr) + ekin.h[ig] * psi.h[i];
            }
        }
    }
    /* density relative to its size */
    double rmax{1};
    for (auto e : r) {
        rmax = std::max(rmax, std::abs(e));
    }
    return std::max(max_diff(hpsi.get(), h), max_diff(rho.get(), r) / rmax);
}

static void
test_fft_sizes(Backend& b__)
{
    double diff{0};
    int num{0};
    for (int n = 1; n <= 128; n++) {
        int m = n;
        for (int k : {2, 3, 5}) {
            while (m % k == 0) {
                m /= k;
            }
        }
        /* SIRIUS makes only boxes of 2, 3 and 5; the CUDA backend takes other lengths by means of the library */
        if (m != 1 && (n > 22 || b__.name() == "cpu")) {
            continue;
        }
        for (int d = 0; d < 3; d++) {
            std::array<int, 3> box{4, 3, 5};
            box[d] = n;
            /* any set of points, not only a sphere */
            std::vector<int> index(box[0] * box[1] * box[2]);
            std::iota(index.begin(), index.end(), 0);
            std::shuffle(index.begin(), index.end(), rng);
            index.resize(irnd(1, index.size()));
            diff = std::max(diff, compare_local(b__, box, index, 2, 1 + num % 2));
            num++;
        }
    }
    report("transforms of all lengths up to 128", diff, 1e-13);

    diff = 0;
    for (auto box : std::vector<std::array<int, 3>>({{24, 25, 27}, {45, 48, 40}, {80, 72, 60}})) {
        Sphere_data s(box);
        diff = std::max(diff, compare_local(b__, box, s.index, box[0] == 24 ? 35 : 1, box[0] == 45 ? 2 : 1));
    }
    report("transforms of realistic boxes", diff, 1e-13);
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* a job does not depend on its neighbours: order, number, NaN in one of them */

/// Results of all jobs for a given order; one job (if it is not -1) gets NaN in its input.
using batch_function = std::function<std::vector<std::vector<double>>(std::vector<int> const& order__, int poison__)>;

static void
check_independence(std::string label__, int num_jobs__, double tol__, batch_function run__)
{
    std::vector<int> order(num_jobs__);
    std::iota(order.begin(), order.end(), 0);
    auto ref = run__(order, -1);
    double diff{0};
    for (int t = 0; t < 3; t++) {
        std::shuffle(order.begin(), order.end(), rng);
        /* jobs with even number do some work for sure */
        int poison = 2 * irnd(0, num_jobs__ / 2 - 1);
        auto list  = order;
        if (t == 2) {
            /* a small part of the jobs */
            list.resize(3);
            poison = -1;
        }
        auto r = run__(list, poison);
        for (size_t i = 0; i < list.size(); i++) {
            if (list[i] != poison) {
                diff = std::max(diff, r[i].size() == ref[list[i]].size() ? max_diff(r[i], ref[list[i]]) : 1e100);
            }
        }
    }
    report("independent jobs: " + label__, diff, tol__);
}

static std::vector<double>
flatten(std::vector<complex_t> const& v__)
{
    auto p = reinterpret_cast<double const*>(v__.data());
    return std::vector<double>(p, p + 2 * v__.size());
}

static void
test_independence(Backend& b__)
{
    double const nan = std::numeric_limits<double>::quiet_NaN();
    int const num    = 24;
    using Cvec       = std::unique_ptr<Pair<complex_t>>;

    /* put NaN into the middle of a matrix */
    auto input = [&](std::vector<complex_t> v, bool poison) {
        if (poison) {
            v[v.size() / 2] = nan;
        }
        return std::make_unique<Pair<complex_t>>(b__, std::move(v));
    };

    /* local potential and density: 4 jobs share potential and density like k-points of a crystal */
    std::vector<std::array<int, 3>> boxes(
            {{10, 12, 9}, {15, 16, 12}, {8, 8, 8}, {12, 10, 18}, {20, 15, 16}, {9, 9, 6}});
    std::vector<Sphere_data> spheres;
    std::vector<std::vector<complex_t>> psi;
    std::vector<int> nvec;
    std::vector<std::vector<double>> weight, pot;
    for (int i = 0; i < num; i++) {
        spheres.emplace_back(boxes[i / 4]);
        nvec.push_back(i % 2 ? irnd(0, 5) : irnd(30, 40));
        psi.push_back(random_vector<complex_t>(spheres[i].g.size() * nvec[i]));
        weight.push_back(random_vector<double>(nvec[i]));
    }
    for (auto& b : boxes) {
        pot.push_back(random_vector<double>(b[0] * b[1] * b[2]));
    }
    check_independence("apply_local", num, 0, [&](std::vector<int> const& order, int poison) {
        std::vector<Local_job> jobs;
        std::vector<Cvec> x, y;
        std::vector<std::unique_ptr<Pair<int>>> idx;
        std::vector<std::unique_ptr<Pair<double>>> v, e;
        for (auto& p : pot) {
            v.push_back(std::make_unique<Pair<double>>(b__, p));
        }
        for (int i : order) {
            int ngk = spheres[i].g.size();
            x.push_back(input(psi[i], i == poison));
            y.push_back(std::make_unique<Pair<complex_t>>(b__, psi[i]));
            idx.push_back(std::make_unique<Pair<int>>(b__, spheres[i].index));
            e.push_back(std::make_unique<Pair<double>>(b__, std::vector<double>(ngk, 0.5)));
            Local_job j;
            j.box       = boxes[i / 4];
            j.ngk       = ngk;
            j.nvec      = nvec[i];
            j.box_index = idx.back()->d.data();
            j.ekin      = e.back()->d.data();
            j.v[0]      = v[i / 4]->d.data();
            j.psi       = x.back()->d.data();
            j.hpsi      = y.back()->d.data();
            j.ld_psi = j.ld_hpsi = ngk;
            jobs.push_back(j);
        }
        b__.apply_local(jobs);
        std::vector<std::vector<double>> r;
        for (auto& p : y) {
            r.push_back(flatten(p->get()));
        }
        return r;
    });
    /* here a "job" is a crystal: 4 k-points in the same order, one density */
    check_independence("add_density", 6, 0, [&](std::vector<int> const& order, int poison) {
        std::vector<Density_job> jobs;
        std::vector<Cvec> x;
        std::vector<std::unique_ptr<Pair<int>>> idx;
        std::vector<std::unique_ptr<Pair<double>>> rho;
        for (int c : order) {
            rho.push_back(std::make_unique<Pair<double>>(b__, pot[c]));
        }
        /* k-points of different crystals are mixed */
        for (int k = 0; k < 4; k++) {
            for (size_t c = 0; c < order.size(); c++) {
                int i   = 4 * order[c] + k;
                int ngk = spheres[i].g.size();
                x.push_back(input(psi[i], order[c] == poison && k == 0));
                idx.push_back(std::make_unique<Pair<int>>(b__, spheres[i].index));
                Density_job j;
                j.box       = boxes[order[c]];
                j.ngk       = ngk;
                j.nvec      = nvec[i];
                j.box_index = idx.back()->d.data();
                j.psi       = x.back()->d.data();
                j.ld_psi    = ngk;
                j.weight    = weight[i];
                j.rho[0]    = rho[c]->d.data();
                jobs.push_back(j);
            }
        }
        b__.add_density(jobs);
        std::vector<std::vector<double>> r;
        for (auto& p : rho) {
            r.push_back(p->get());
        }
        return r;
    });

    /* dense matrices */
    std::vector<int> size_n;
    std::vector<int> size_m;
    std::vector<std::vector<complex_t>> a, h, x;
    std::vector<std::vector<double>> diag, eval;
    for (int i = 0; i < num; i++) {
        size_n.push_back(i % 2 ? irnd(0, 40) : irnd(10, 110));
        size_m.push_back(irnd(1, 300));
        a.push_back(random_hpd(size_n[i], size_n[i], 1));
        h.push_back(random_hpd(size_n[i], size_n[i], -0.3 * size_n[i]));
        x.push_back(random_vector<complex_t>(size_n[i] * size_m[i]));
        diag.push_back(random_vector<double>(size_m[i]));
        eval.push_back(random_vector<double>(size_n[i]));
    }
    check_independence("gemm", num, 0, [&](std::vector<int> const& order, int poison) {
        std::vector<Gemm_job> jobs;
        std::vector<Cvec> v;
        for (int i : order) {
            v.push_back(input(x[i], i == poison));
            v.push_back(input(a[i], false));
            v.push_back(input(x[i], false));
            Gemm_job j;
            j.m = size_m[i];
            j.n = j.k = size_n[i];
            j.a       = v[v.size() - 3]->d.data();
            j.b       = v[v.size() - 2]->d.data();
            j.c       = v[v.size() - 1]->d.data();
            j.lda = j.ldc = size_m[i];
            j.ldb         = size_n[i];
            j.beta        = 1;
            if (j.n) {
                jobs.push_back(j);
            }
        }
        b__.gemm(jobs);
        std::vector<std::vector<double>> r;
        for (size_t i = 0; i < order.size(); i++) {
            r.push_back(flatten(v[3 * i + 2]->get()));
        }
        return r;
    });
    check_independence("potrf and trsm", num, 0, [&](std::vector<int> const& order, int poison) {
        std::vector<Potrf_job> jobs;
        std::vector<Trsm_job> tjobs;
        std::vector<Cvec> u, b;
        for (int i : order) {
            u.push_back(input(a[i], i == poison));
            b.push_back(input(x[i], false));
            Potrf_job j;
            j.n = j.lda = size_n[i];
            j.a         = u.back()->d.data();
            jobs.push_back(j);
            Trsm_job t;
            t.m = t.ldb = size_m[i];
            t.n = t.ldu = size_n[i];
            t.u         = u.back()->d.data();
            t.b         = b.back()->d.data();
            tjobs.push_back(t);
        }
        b__.potrf(jobs);
        b__.trsm(tjobs);
        std::vector<std::vector<double>> r;
        for (size_t i = 0; i < order.size(); i++) {
            r.push_back(flatten(u[i]->get()));
            auto t = flatten(b[i]->get());
            r.back().insert(r.back().end(), t.begin(), t.end());
            /* the poisoned job must be found and no other one */
            r.back().push_back(jobs[i].info);
            if (order[i] == poison && jobs[i].info == 0) {
                num_failed++;
                std::printf("potrf did not report NaN\n");
            }
        }
        return r;
    });
    /* libraries may choose another algorithm for another batch: then only energies can be compared */
    bool const same = is_reproducible(b__);
    check_independence("heevd", num, same ? 0 : 1e-10, [&](std::vector<int> const& order, int poison) {
        std::vector<Heevd_job> jobs;
        std::vector<Cvec> z;
        for (int i : order) {
            auto t = h[i];
            for (int c = 0; c < size_n[i]; c++) {
                for (int l = c + 1; l < size_n[i]; l++) {
                    /* the lower triangle is not referenced */
                    t[l + size_n[i] * c] = nan;
                }
            }
            if (i == poison) {
                t[size_n[i]] = nan;
            }
            z.push_back(input(t, false));
            Heevd_job j;
            j.n = j.lda = size_n[i];
            j.a         = z.back()->d.data();
            jobs.push_back(j);
        }
        b__.heevd(jobs);
        std::vector<std::vector<double>> r;
        for (size_t i = 0; i < order.size(); i++) {
            r.push_back(jobs[i].eval);
            r.back().push_back(jobs[i].info);
            if (same) {
                auto t = flatten(z[i]->get());
                r.back().insert(r.back().end(), t.begin(), t.end());
            }
            if (order[i] == poison && jobs[i].info == 0) {
                num_failed++;
                std::printf("heevd did not report NaN\n");
            }
        }
        return r;
    });
    check_independence("residuals", num, 0, [&](std::vector<int> const& order, int poison) {
        std::vector<Residual_job> jobs;
        std::vector<Cvec> v;
        std::vector<std::unique_ptr<Pair<double>>> d;
        for (int i : order) {
            v.push_back(input(x[i], i == poison));
            v.push_back(input(x[i], false));
            v.push_back(input(x[i], false));
            d.push_back(std::make_unique<Pair<double>>(b__, diag[i]));
            Residual_job j;
            j.m       = size_m[i];
            j.n       = size_n[i];
            j.hpsi    = v[v.size() - 3]->d.data();
            j.spsi    = v[v.size() - 2]->d.data();
            j.res     = v[v.size() - 1]->d.data();
            j.ld_hpsi = j.ld_spsi = j.ld_res = j.m;
            j.h_diag = j.o_diag = d.back()->d.data();
            j.eval              = eval[i];
            jobs.push_back(j);
        }
        b__.residuals(jobs);
        std::vector<std::vector<double>> r;
        for (size_t i = 0; i < order.size(); i++) {
            r.push_back(flatten(v[3 * i + 2]->get()));
            r.back().insert(r.back().end(), jobs[i].norm.begin(), jobs[i].norm.end());
        }
        return r;
    });
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* memory and mistakes of the caller */

static void
test_memory(Backend& b__)
{
    size_t const start = b__.stats().bytes_allocated;
    size_t const avail = b__.available();
    {
        std::vector<Pair<double>> list;
        for (int i = 0; i < 400; i++) {
            if (list.size() > 20 && irnd(0, 1)) {
                std::swap(list[irnd(0, list.size() - 1)], list.back());
                list.pop_back();
            } else {
                list.emplace_back(b__, random_vector<double>(irnd(1, 3000)));
            }
        }
        double diff{0};
        for (auto& e : list) {
            diff = std::max(diff, max_diff(e.get(), e.h));
        }
        report("arrays keep their contents", diff, 0);
        bool ok = false;
        try {
            b__.allocate(size_t(1) << 50);
        } catch (std::bad_alloc const&) {
            ok = true;
        }
        report("too large array is refused", ok ? 0 : 1, 0);
    }
    report("arena is back to the start", double(b__.stats().bytes_allocated) - double(start), 0);
    /* the CPU backend looks at the free memory of the machine */
    if (b__.name() == "cuda") {
        report("available memory is back", double(avail) - double(b__.available()), 0);
    }

    /* the same address with another set of plane waves */
    std::array<int, 3> box{12, 10, 9};
    double diff{0};
    for (int i = 0; i < 3; i++) {
        Sphere_data s(box);
        s.index.resize(50);
        diff = std::max(diff, compare_local(b__, box, s.index, 1, 1));
    }
    report("box_index is changed in place", diff, 1e-13);

    if (b__.name() == "cuda") {
        std::vector<complex_t> host(100);
        Pair<complex_t> d(b__, host);
        Gemm_job j;
        j.m = j.n = j.k = 10;
        j.lda = j.ldb = j.ldc = 10;
        j.a = j.b = d.d.data();
        j.c       = host.data();
        int num{0};
        try {
            b__.gemm({j});
        } catch (std::invalid_argument const&) {
            num++;
        }
        j.c   = d.d.data();
        j.lda = 9;
        try {
            b__.gemm({j});
        } catch (std::invalid_argument const&) {
            num++;
        }
        report("wrong arguments are refused", 2 - num, 0);
    }
}

/// Many k-points with different spheres: tables which a backend keeps for them may have to be dropped and made again.
static void
test_many_spheres(Backend& b__)
{
    std::array<int, 3> box{32, 30, 36};
    int const num = 100;
    Pair<double> v(b__, random_vector<double>(box[0] * box[1] * box[2]));
    std::vector<Sphere_data> s;
    std::vector<std::unique_ptr<Pair<int>>> idx;
    std::vector<std::unique_ptr<Pair<double>>> ekin;
    std::vector<std::unique_ptr<Pair<complex_t>>> x, y;
    std::vector<Local_job> jobs;
    for (int i = 0; i < num; i++) {
        s.emplace_back(box);
        int ngk = s.back().g.size();
        idx.push_back(std::make_unique<Pair<int>>(b__, s.back().index));
        ekin.push_back(std::make_unique<Pair<double>>(b__, random_vector<double>(ngk)));
        x.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(ngk)));
        y.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(ngk)));
        Local_job j;
        j.box       = box;
        j.ngk       = ngk;
        j.nvec      = 1;
        j.box_index = idx.back()->d.data();
        j.ekin      = ekin.back()->d.data();
        j.v[0]      = v.d.data();
        j.psi       = x.back()->d.data();
        j.hpsi      = y.back()->d.data();
        j.ld_psi = j.ld_hpsi = ngk;
        jobs.push_back(j);
    }
    double diff{0};
    /* the second round finds a different state of the tables */
    for (int r = 0; r < 2; r++) {
        b__.apply_local(jobs);
        for (int i = r; i < num; i += 25) {
            std::vector<complex_t> f(v.h.size(), 0.0);
            for (int ig = 0; ig < jobs[i].ngk; ig++) {
                f[s[i].index[ig]] = x[i]->h[ig];
            }
            slow_fft(f, box, 1);
            for (size_t ir = 0; ir < f.size(); ir++) {
                f[ir] *= v.h[ir] / double(f.size());
            }
            slow_fft(f, box, -1);
            auto h = y[i]->get();
            for (int ig = 0; ig < jobs[i].ngk; ig++) {
                diff = std::max(diff, std::abs(h[ig] - f[s[i].index[ig]] - ekin[i]->h[ig] * x[i]->h[ig]));
            }
        }
        std::reverse(jobs.begin(), jobs.end());
        std::reverse(s.begin(), s.end());
        std::reverse(x.begin(), x.end());
        std::reverse(y.begin(), y.end());
        std::reverse(ekin.begin(), ekin.end());
    }
    report("many different spheres", diff, 1e-13);
}

/// Products which use the results of the products queued before: the same with and without waiting in between.
/** Large products run in several streams and must not start before their input is ready, and the next call must not
 *  start before all of them are done. */
static void
test_chain_of_products(Backend& b__)
{
    int const num  = 5;
    int const rows = 1300;
    int const cols = 100;
    /* one large and one small problem in turn */
    auto num_rows       = [&](int i) { return i % 2 ? 40 : rows; };
    auto num_cols       = [&](int i) { return i % 2 ? 8 : cols; };
    size_t const size_x = size_t(rows) * cols;
    size_t const size_q = size_t(cols) * cols;

    Pair<complex_t> x(b__, random_vector<complex_t>(size_x * num));
    Pair<complex_t> y(b__, std::vector<complex_t>(size_x * num));
    Pair<complex_t> q(b__, std::vector<complex_t>(size_q * num));

    std::vector<complex_t> result[2];
    for (bool wait : {true, false}) {
        b__.copy_to_device(x.d.data(), x.h.data(), x.h.size() * sizeof(complex_t));
        for (int r = 0; r < 4; r++) {
            /* Q = X^H X, Y = X Q, X = Y / rows^2 Q */
            for (int step = 0; step < 3; step++) {
                std::vector<Gemm_job> jobs;
                for (int i = 0; i < num; i++) {
                    auto* px = x.d.data() + size_x * i;
                    auto* py = y.d.data() + size_x * i;
                    auto* pq = q.d.data() + size_q * i;
                    Gemm_job j;
                    j.op_a = step == 0 ? 'C' : 'N';
                    j.m    = step == 0 ? num_cols(i) : num_rows(i);
                    j.n    = num_cols(i);
                    j.k    = step == 0 ? num_rows(i) : num_cols(i);
                    j.a    = step == 2 ? py : px;
                    j.lda  = rows;
                    j.b    = step == 0 ? px : pq;
                    j.ldb  = step == 0 ? rows : cols;
                    j.c    = step == 0 ? pq : (step == 1 ? py : px);
                    j.ldc  = step == 0 ? cols : rows;
                    if (step == 2) {
                        j.alpha = 1.0 / (double(num_rows(i)) * num_rows(i));
                    }
                    jobs.push_back(j);
                }
                /* a problem should not always meet the same stream */
                std::rotate(jobs.begin(), jobs.begin() + (r + 2 * step) % num, jobs.end());
                b__.gemm(jobs);
                if (wait) {
                    complex_t z;
                    b__.copy_to_host(&z, q.d.data(), sizeof(complex_t));
                }
            }
        }
        result[wait] = x.get();
    }
    bool const same = std::memcmp(result[0].data(), result[1].data(), result[0].size() * sizeof(complex_t)) == 0;
    report("chain of products", same ? 0 : 1, 0.5);
}

/// Thousands of small jobs must end up in a few launches.
static void
test_stacking(Backend& b__)
{
    int const num = 3000;
    Pair<complex_t> a(b__, random_vector<complex_t>(40 * 40));
    Pair<complex_t> c(b__, std::vector<complex_t>(40 * 40 * num));
    std::vector<Gemm_job> jobs;
    for (int i = 0; i < num; i++) {
        Gemm_job j;
        j.m   = irnd(0, 40);
        j.n   = irnd(0, 40);
        j.k   = irnd(0, 40);
        j.lda = j.ldb = j.ldc = 40;
        j.a = j.b = a.d.data();
        j.c       = c.d.data() + 1600 * i;
        jobs.push_back(j);
    }
    auto s0 = b__.stats();
    b__.gemm(jobs);
    auto s1 = b__.stats();
    double diff{0};
    auto r = c.get();
    for (int i = 0; i < num; i++) {
        auto& j = jobs[i];
        for (int n = 0; n < j.n; n++) {
            for (int m = 0; m < j.m; m++) {
                complex_t z = r[1600 * i + m + 40 * n];
                for (int k = 0; k < j.k; k++) {
                    z -= a.h[m + 40 * k] * a.h[k + 40 * n];
                }
                diff = std::max(diff, std::abs(z));
            }
        }
    }
    report("3000 small products", diff, 1e-13);
    char const* method = std::getenv("SIRIUS_STACKED_GEMM");
    if (b__.name() == "cuda" && !(method && std::string(method).find("cublas") == 0)) {
        report("launches for them", s1.num_device_calls - s0.num_device_calls, 1);
        report("waits for them", s1.num_waits - s0.num_waits, 0);
    }
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* timings of job lists like those of the solver */

struct Bench_options
{
    int crystals;
    int kpoints;
    int bands;
    int repeat;
    /* average side of the FFT box; the number of plane-waves is 0.056 of its volume */
    int box;
};

/// Rate of copies between ordinary host memory and the device, in the sizes which the stream uses.
void
benchmark_copies(Backend& b__, int repeat__)
{
    std::printf("\n%-34s %14s %14s\n", "copies of ordinary memory", "to device", "to host [GB/s]");
    for (size_t kb : {16, 256, 1024, 8192, 65536, 262144}) {
        size_t bytes = kb << 10;
        if (b__.available() < bytes + bytes / 4) {
            break;
        }
        /* small arrays are sent many at a time as in the real program */
        size_t total = std::max(bytes, size_t(64) << 20);
        if (b__.available() < total + total / 4) {
            total = bytes;
        }
        size_t const n = total / bytes;
        std::vector<char> host(total, 1);
        Device_array<char> dev(b__, total);
        double best[] = {1e10, 1e10};
        for (int i = 0; i <= repeat__; i++) {
            for (int dir : {0, 1}) {
                char dummy;
                b__.copy_to_host(&dummy, dev.data(), 1);
                auto t0 = std::chrono::steady_clock::now();
                for (size_t j = 0; j < n; j++) {
                    if (dir == 0) {
                        b__.copy_to_device(dev.data() + j * bytes, &host[j * bytes], bytes);
                    } else {
                        b__.copy_to_host(&host[j * bytes], dev.data() + j * bytes, bytes);
                    }
                }
                b__.copy_to_host(&dummy, dev.data(), 1);
                best[dir] = std::min(best[dir],
                                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
        }
        std::printf("%8zu x %8zu KB %27.2f %14.2f\n", n, kb, total / best[0] / 1e9, total / best[1] / 1e9);
        std::fflush(stdout);
    }
}

/// Kernels for the job lists of crystals.
/** The default is about 10 atoms: 1000 bohr^3, 45 Ry, 60 bands, 30 k-points, 180 projectors. A crystal of 24 to 60 atoms has
 *  100 to 450 bands and boxes of 64^3 to 96^3 points. */
static void
benchmark_stacked(Backend& b__, Bench_options o__)
{
    int const nb    = o__.bands;
    int const nbeta = 3 * nb;
    /* average size of the subspace */
    int const nsub = 2 * nb;
    /* boxes of different crystals around 45^3; the sphere is a bit smaller than the box allows as in SIRIUS */
    std::vector<int> sides({45, 48, 40, 45, 50, 45, 48, 45});
    if (o__.box != 45) {
        for (auto& n : sides) {
            n = n * o__.box / 45;
            /* next number without large prime factors */
            for (bool good = false; !good; n += !good) {
                int k = n;
                for (int p : {2, 3, 5}) {
                    while (k % p == 0) {
                        k /= p;
                    }
                }
                good = k == 1;
            }
        }
    }

    struct Kpoint
    {
        int ngk;
        int crystal;
        Device_array<int> index;
        Device_array<double> ekin;
        Device_array<complex_t> psi, hpsi, phi;
        Device_array<complex_t> beta;
        Device_array<complex_t> small;
    };
    std::vector<Kpoint> kp;
    std::vector<Device_array<double>> pot;
    std::vector<std::array<int, 3>> box;
    /* the contents does not matter for the speed: one host array for all */
    std::vector<complex_t> noise;
    size_t bytes{0};
    double nr_tot{0};
    for (int c = 0; c < o__.crystals; c++) {
        int n = sides[c % sides.size()];
        box.push_back({n, n, n});
        nr_tot += double(n) * n * n / o__.crystals;
        auto v = random_vector<double>(n * n * n);
        pot.emplace_back(b__, v.size());
        pot.back().upload(v.data());
        for (int k = 0; k < o__.kpoints; k++) {
            Sphere_data s(box.back(), 0.237, true);
            Kpoint p;
            p.ngk     = s.g.size();
            p.crystal = c;
            if (noise.size() < size_t(p.ngk) * nbeta) {
                noise = random_vector<complex_t>(size_t(p.ngk) * nbeta * 1.2);
            }
            p.index = Device_array<int>(b__, p.ngk);
            p.index.upload(s.index.data());
            p.ekin = Device_array<double>(b__, p.ngk);
            p.ekin.upload(std::vector<double>(p.ngk, 0.5).data());
            p.psi   = Device_array<complex_t>(b__, size_t(p.ngk) * nb);
            p.hpsi  = Device_array<complex_t>(b__, size_t(p.ngk) * nb);
            p.phi   = Device_array<complex_t>(b__, size_t(p.ngk) * nsub);
            p.beta  = Device_array<complex_t>(b__, size_t(p.ngk) * nbeta);
            p.small = Device_array<complex_t>(b__, size_t(nbeta) * nbeta);
            for (auto* e : {&p.psi, &p.hpsi, &p.phi, &p.beta, &p.small}) {
                e->upload(noise.data());
                bytes += e->size() * sizeof(complex_t);
            }
            kp.push_back(std::move(p));
        }
    }
    int const num = kp.size();
    double ngk_tot{0};
    for (auto& e : kp) {
        ngk_tot += double(e.ngk) / num;
    }
    std::printf("\n%i crystals, %i k-points, %i bands, %.0f plane waves, box of %.0f points, %.1f GB of arrays\n",
                o__.crystals, o__.kpoints, nb, ngk_tot, nr_tot, bytes / 1e9);
#if defined(SIRIUS_STACKED_CUDA_STANDIN)
    if (b__.name() == "cuda") {
        std::printf("NOT A GPU: this is the CPU stand-in for CUDA, the timings mean nothing\n");
    }
#endif
    std::printf("%-34s %10s %10s %12s %10s %8s\n", "call", "time [ms]", "jobs", "us per job", "TFlop/s", "launches");

    double dummy;
    auto sync = [&]() { b__.copy_to_host(&dummy, kp[0].ekin.data(), sizeof(double)); };
    /* returns seconds */
    auto measure = [&](char const* label, double flops, int num_jobs, std::function<void()> f,
                       std::function<void()> prepare = nullptr) {
        double best{1e10};
        int64_t calls{0};
        for (int i = 0; i <= o__.repeat; i++) {
            if (prepare) {
                prepare();
            }
            sync();
            auto s0 = b__.stats();
            auto t0 = std::chrono::steady_clock::now();
            f();
            sync();
            double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            calls    = b__.stats().num_device_calls - s0.num_device_calls;
            /* the first call makes tables and plans */
            if (i > 0) {
                best = std::min(best, t);
            }
        }
        std::printf("%-34s %10.3f %10i %12.2f %10.3f %8i\n", label, best * 1e3, num_jobs, best * 1e6 / num_jobs,
                    flops / best / 1e12, int(calls));
        std::fflush(stdout);
        return best;
    };
    auto gemm = [&](char const* label, char op, int m, int n, int k, complex_t* (*a)(Kpoint&), complex_t* (*b)(Kpoint&),
                    complex_t* (*c)(Kpoint&)) {
        /* negative numbers stand for the number of plane waves */
        std::vector<Gemm_job> jobs;
        double flops{0};
        for (auto& e : kp) {
            Gemm_job j;
            j.op_a = op;
            j.m    = m < 0 ? e.ngk : m;
            j.n    = n;
            j.k    = k < 0 ? e.ngk : k;
            j.a    = a(e);
            j.b    = b(e);
            j.c    = c(e);
            j.lda  = op == 'N' ? j.m : j.k;
            j.ldb  = j.k;
            j.ldc  = j.m;
            flops += 8.0 * j.m * j.n * j.k;
            jobs.push_back(j);
        }
        return measure(label, flops, num, [&]() { b__.gemm(jobs); });
    };

    double const fft_flops = 5 * nr_tot * std::log2(nr_tot);

    std::vector<Local_job> ljobs;
    std::vector<Density_job> djobs;
    std::vector<Residual_job> rjobs;
    std::vector<Copy_job> cjobs;
    for (auto& e : kp) {
        Local_job j;
        j.box       = box[e.crystal];
        j.ngk       = e.ngk;
        j.nvec      = nb;
        j.box_index = e.index.data();
        j.ekin      = e.ekin.data();
        j.v[0]      = pot[e.crystal].data();
        j.psi       = e.psi.data();
        j.hpsi      = e.hpsi.data();
        j.ld_psi = j.ld_hpsi = e.ngk;
        ljobs.push_back(j);
        Density_job d;
        d.box       = j.box;
        d.ngk       = j.ngk;
        d.nvec      = nb;
        d.box_index = j.box_index;
        d.psi       = j.psi;
        d.ld_psi    = e.ngk;
        d.weight.assign(nb, 1e-10);
        d.rho[0] = pot[e.crystal].data();
        djobs.push_back(d);
        Residual_job r;
        r.m       = e.ngk;
        r.n       = nb;
        r.hpsi    = e.hpsi.data();
        r.spsi    = e.psi.data();
        r.res     = e.phi.data();
        r.ld_hpsi = r.ld_spsi = r.ld_res = e.ngk;
        r.h_diag = r.o_diag = e.ekin.data();
        r.eval.assign(nb, 0.1);
        rjobs.push_back(r);
        Copy_job c;
        c.m      = e.ngk;
        c.src    = e.psi.data();
        c.dst    = e.phi.data();
        c.ld_src = c.ld_dst = e.ngk;
        for (int i = 0; i < nb; i += 2) {
            c.col.push_back(i);
        }
        cjobs.push_back(c);
    }

    double const t_local   = measure("apply_local", 2 * fft_flops * num * nb, num, [&]() { b__.apply_local(ljobs); });
    double const t_density = measure("add_density", fft_flops * num * nb, num, [&]() { b__.add_density(djobs); });
    double const t_inner   = gemm(
            "gemm <beta|psi>", 'C', nbeta, nb, -1, [](Kpoint& e) { return e.beta.data(); },
            [](Kpoint& e) { return e.psi.data(); }, [](Kpoint& e) { return e.small.data(); });
    double const t_add = gemm(
            "gemm beta * D<beta|psi>", 'N', -1, nb, nbeta, [](Kpoint& e) { return e.beta.data(); },
            [](Kpoint& e) { return e.small.data(); }, [](Kpoint& e) { return e.hpsi.data(); });
    double const t_over = gemm(
            "gemm <phi|psi>", 'C', nsub, nb, -1, [](Kpoint& e) { return e.phi.data(); },
            [](Kpoint& e) { return e.psi.data(); }, [](Kpoint& e) { return e.small.data(); });
    double const t_trans = gemm(
            "gemm phi * z", 'N', -1, nb, nsub, [](Kpoint& e) { return e.phi.data(); },
            [](Kpoint& e) { return e.small.data(); }, [](Kpoint& e) { return e.hpsi.data(); });
    double const t_res  = measure("residuals", 0, num, [&]() { b__.residuals(rjobs); });
    double const t_copy = measure("copy", 0, num, [&]() { b__.copy(cjobs); });
    /* done once for each call of the band solver: 10 atoms of 4 types, phase factors are taken from other arrays */
    std::vector<Projector_job> projectors(num);
    for (int i = 0; i < num; i++) {
        auto& j = projectors[i];
        j.m     = kp[i].ngk;
        j.src   = kp[i].phi.data();
        j.phase = kp[i].psi.data();
        j.dst   = kp[i].beta.data();
        for (int l = 0; l < nbeta; l++) {
            j.col.push_back(l % std::min(nbeta * 2 / 5, nsub));
            j.phase_col.push_back(l * 10 / nbeta);
        }
    }
    measure("projectors", 0, num, [&]() { b__.make_projectors(projectors); });

    /* matrices of the subspace: sizes differ a bit between the k-points */
    std::vector<Potrf_job> pjobs(num);
    std::vector<Trsm_job> tjobs(num);
    auto hpd = random_hpd(nb, nb, nb);
    for (int i = 0; i < num; i++) {
        auto& e      = kp[i];
        pjobs[i].n   = nb - i % 8;
        pjobs[i].lda = nb;
        pjobs[i].a   = e.small.data();
        tjobs[i].m   = e.ngk;
        tjobs[i].n   = nb - i % 8;
        tjobs[i].u   = e.small.data();
        tjobs[i].ldu = nb;
        tjobs[i].b   = e.hpsi.data();
        tjobs[i].ldb = e.ngk;
    }
    auto upload = [&](std::vector<complex_t> const& v) {
        for (auto& e : kp) {
            b__.copy_to_device(e.small.data(), v.data(), v.size() * sizeof(complex_t));
        }
    };
    double const n3      = double(nb) * nb * nb;
    double const t_potrf = measure("potrf", 4 * n3 / 3 * num, num, [&]() { b__.potrf(pjobs); }, [&]() { upload(hpd); });
    double const t_trsm  = measure("trsm", 4.0 * nb * nb * ngk_tot * num, num, [&]() { b__.trsm(tjobs); });
    double t_eig{0};
    for (int n : {nb, 2 * nb, 3 * nb}) {
        std::vector<Heevd_job> jobs(num);
        for (int i = 0; i < num; i++) {
            jobs[i].n   = n - i % 8;
            jobs[i].lda = n;
            jobs[i].a   = kp[i].small.data();
        }
        auto a        = random_hpd(n, n, 0);
        std::string l = "heevd " + std::to_string(n - 7) + ".." + std::to_string(n);
        /* reduction 16/3, solution about 4, transformation 8 n^3 */
        double t = measure(l.c_str(), 17.0 * n * n * n * num, num, [&]() { b__.heevd(jobs); }, [&]() { upload(a); });
        if (n == 2 * nb) {
            t_eig = t;
        }
    }

    /* one step of the solver: H and S for a block of bands, orthogonalization, matrix of the subspace, rotation */
    double const step = t_local + t_inner + 2 * t_add + 2 * (t_over + t_trans) + t_potrf + 3 * t_trsm + 2 * t_over +
                        3 * t_trans + t_eig + t_res + 2 * t_copy;
    std::printf("one step of all bands: %.3f ms = %.1f us per k-point\n", step * 1e3, step * 1e6 / num);
    /* 15 SCF iterations with 4.7 steps each and one density */
    double const total = 15 * (4.7 * step + t_density) / o__.crystals;
    std::printf("device time for 15 SCF iterations with 4.7 steps: %.3f s per crystal\n", total);
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* large stacks again and again */

/// Eigen-values of a Hermitian matrix with the Jacobi method: slow, simple and independent of any library.
/** The columns of z__ are multiplied by the same rotations: a unit matrix becomes the eigen-vectors. Order: as found. */
static std::vector<double>
host_jacobi(std::vector<complex_t> a__, int n__, std::vector<complex_t>* z__ = nullptr)
{
    auto a = [&](int i, int j) -> complex_t& { return a__[i + static_cast<size_t>(n__) * j]; };
    for (int j = 0; j < n__; j++) {
        a(j, j) = a(j, j).real();
        for (int i = 0; i < j; i++) {
            a(j, i) = std::conj(a(i, j));
        }
    }
    double norm{0};
    for (auto z : a__) {
        norm += std::norm(z);
    }
    for (int sweep = 0; sweep < 60; sweep++) {
        double off{0};
        for (int q = 1; q < n__; q++) {
            for (int p = 0; p < q; p++) {
                double const r = std::abs(a(p, q));
                off += r * r;
                if (r == 0) {
                    continue;
                }
                complex_t const phase = a(p, q) / r;
                double const theta    = (a(q, q).real() - a(p, p).real()) / (2 * r);
                double const t        = (theta >= 0 ? 1 : -1) / (std::abs(theta) + std::hypot(theta, 1.0));
                double const c        = 1 / std::hypot(t, 1.0);
                complex_t const s     = t * c * phase;
                /* columns, then rows */
                for (int i = 0; i < n__; i++) {
                    complex_t const x = a(i, p), y = a(i, q);
                    a(i, p) = c * x - std::conj(s) * y;
                    a(i, q) = s * x + c * y;
                }
                if (z__) {
                    complex_t* zp = z__->data() + static_cast<size_t>(n__) * p;
                    complex_t* zq = z__->data() + static_cast<size_t>(n__) * q;
                    for (int i = 0; i < n__; i++) {
                        complex_t const x = zp[i], y = zq[i];
                        zp[i] = c * x - std::conj(s) * y;
                        zq[i] = s * x + c * y;
                    }
                }
                for (int i = 0; i < n__; i++) {
                    complex_t const x = a(p, i), y = a(q, i);
                    a(p, i) = c * x - s * y;
                    a(q, i) = std::conj(s) * x + c * y;
                }
            }
        }
        if (!(off > 1e-30 * norm)) {
            break;
        }
    }
    std::vector<double> e(n__);
    for (int i = 0; i < n__; i++) {
        e[i] = a(i, i).real();
    }
    return e;
}

/// The same, ascending.
static std::vector<double>
host_eigen_values(std::vector<complex_t> const& a__, int n__)
{
    auto e = host_jacobi(a__, n__);
    std::sort(e.begin(), e.end());
    return e;
}

#if defined(STACKED_STANDALONE)
/// There is no LAPACK in this program: the CUDA backend gets this solver for matrices which cuSOLVER can not solve.
void
sirius::stacked::heevd_host(Heevd_job& job__)
{
    int const n = job__.n;
    std::vector<complex_t> a(static_cast<size_t>(n) * n), z(a.size());
    for (int j = 0; j < n; j++) {
        std::copy_n(job__.a + static_cast<size_t>(job__.lda) * j, n, &a[static_cast<size_t>(n) * j]);
        z[j + static_cast<size_t>(n) * j] = 1;
    }
    auto const e = host_jacobi(a, n, &z);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) { return e[i] < e[j]; });
    job__.info = 0;
    job__.message.clear();
    job__.eval.resize(n);
    for (int j = 0; j < n; j++) {
        job__.eval[j] = e[order[j]];
        std::copy_n(&z[static_cast<size_t>(n) * order[j]], n, job__.a + static_cast<size_t>(job__.lda) * j);
    }
}
#endif

/// Solve a matrix alone or in a stack of copies and compare with the host; returns a short text.
static std::string
solve_alone(Backend& b__, std::vector<complex_t> const& a__, int n__, int num_copies__ = 1)
{
    std::vector<std::unique_ptr<Pair<complex_t>>> a;
    std::vector<Heevd_job> jobs(num_copies__);
    for (auto& e : jobs) {
        a.push_back(std::make_unique<Pair<complex_t>>(b__, a__));
        e.n = e.lda = n__;
        e.a         = a.back()->d.data();
    }
    b__.heevd(jobs);
    auto const ref = host_eigen_values(a__, n__);
    int num{0};
    double diff{0};
    std::string message;
    for (auto& e : jobs) {
        if (e.info) {
            message = num++ ? message : e.message;
        } else {
            diff = std::max(diff, max_diff(e.eval, ref));
        }
    }
    char s[200];
    std::snprintf(s, sizeof(s), "%i of %i fail, largest difference to the host %.1e, eigen-values from %.6f to %.6f ",
                  num, num_copies__, diff, ref.front(), ref.back());
    return s + message;
}

/// Matrix like that of a subspace after a restart at a k-point of high symmetry.
/** Ritz values are on the diagonal, many of them are equal; the new functions are coupled to them by numbers between
 *  1e-2 and 1e-18 or by zeros. The upper triangle is the one which the solver takes. */
static std::vector<complex_t>
random_subspace(int n__)
{
    std::vector<complex_t> a(n__ * n__, 0.0);
    int const num_old = irnd(n__ / 3, n__ - 1);
    double e{-1};
    for (int i = 0; i < num_old; i++) {
        /* groups of equal values, some of them differ in the last digits */
        if (irnd(0, 2) == 0) {
            e += rnd(0, 0.2);
        } else if (irnd(0, 3) == 0) {
            e += 1e-15 * irnd(0, 3);
        }
        a[i + n__ * i] = e;
    }
    double const scale = std::pow(10.0, -irnd(2, 18));
    for (int j = num_old; j < n__; j++) {
        for (int i = 0; i < j; i++) {
            complex_t const z = (i < num_old ? scale : 0.1) * complex_t(rnd(), rnd());
            /* symmetry makes many of them zero */
            if ((i + j) % 3 == 0) {
                a[i + n__ * j] = z;
                a[j + n__ * i] = std::conj(z);
            }
        }
        a[j + n__ * j] = rnd(0, 3);
    }
    return a;
}

/// Set variables of the environment as long as this object lives.
class Environment
{
  private:
    std::vector<std::pair<std::string, std::string>> old_;

  public:
    explicit Environment(std::vector<std::pair<std::string, std::string>> const& vars__)
    {
        for (auto const& e : vars__) {
            char const* s = std::getenv(e.first.c_str());
            old_.push_back({e.first, s ? s : ""});
            setenv(e.first.c_str(), e.second.c_str(), 1);
        }
    }
    ~Environment()
    {
        for (auto const& e : old_) {
            if (e.second.empty()) {
                unsetenv(e.first.c_str());
            } else {
                setenv(e.first.c_str(), e.second.c_str(), 1);
            }
        }
    }
};

/// Matrices which the solvers of the device refuse are solved on the host.
/** The host solver is called directly; after that both solvers of the stand-in for CUDA are forced to fail. The lower
 *  triangle, which is not referenced, and the rows between n and lda contain other numbers. */
static void
test_heevd_host(Backend& b__)
{
    std::vector<int> const sizes({54, 5, 98, 1, 68, 80, 33, 32, 80, 54, 130, 17});
    int const gap{3};
    std::vector<std::vector<complex_t>> a;
    for (int n : sizes) {
        auto h = random_subspace(std::max(n, 4));
        auto v = random_vector<complex_t>((n + gap) * n);
        for (int j = 0; j < n; j++) {
            std::copy_n(&h[std::max(n, 4) * j], j + 1, &v[(n + gap) * j]);
        }
        a.push_back(v);
    }
    /* the same matrices by an independent method */
    std::vector<std::vector<double>> ref;
    for (size_t i = 0; i < sizes.size(); i++) {
        int const n = sizes[i];
        std::vector<complex_t> h(n * n);
        for (int j = 0; j < n; j++) {
            std::copy_n(&a[i][(n + gap) * j], n, &h[n * j]);
        }
        ref.push_back(host_eigen_values(h, n));
    }
    auto make_job = [&](size_t i, complex_t* a__) {
        Heevd_job e;
        e.n   = sizes[i];
        e.lda = sizes[i] + gap;
        e.a   = a__;
        return e;
    };
    auto check = [&](std::string label, std::vector<Heevd_job> const& jobs,
                     std::vector<std::vector<complex_t>> const& z) {
        double diff{0};
        int num_bad{0};
        for (size_t i = 0; i < sizes.size(); i++) {
            int const n  = sizes[i];
            int const ld = n + gap;
            if (jobs[i].info || !jobs[i].message.empty() || !std::is_sorted(jobs[i].eval.begin(), jobs[i].eval.end())) {
                num_bad++;
                continue;
            }
            diff = std::max(diff, max_diff(jobs[i].eval, ref[i]));
            for (int j = 0; j < n; j++) {
                num_bad += std::memcmp(&z[i][n + ld * j], &a[i][n + ld * j], gap * sizeof(complex_t)) != 0;
                for (int r = 0; r < n; r++) {
                    complex_t s = -jobs[i].eval[j] * z[i][r + ld * j];
                    complex_t o = r == j ? -1.0 : 0.0;
                    for (int k = 0; k < n; k++) {
                        complex_t const h = k > r   ? a[i][r + ld * k]
                                            : k < r ? std::conj(a[i][k + ld * r])
                                                    : a[i][r + ld * r].real();
                        s += h * z[i][k + ld * j];
                        o += std::conj(z[i][k + ld * r]) * z[i][k + ld * j];
                    }
                    diff = std::max({diff, std::abs(s), std::abs(o)});
                }
            }
        }
        report(label, diff, 1e-12);
        report(label + ", info and other rows", num_bad, 0);
    };

    auto z = a;
    std::vector<Heevd_job> jobs;
    for (size_t i = 0; i < sizes.size(); i++) {
        jobs.push_back(make_job(i, z[i].data()));
        heevd_host(jobs.back());
    }
    check("heevd_host", jobs, z);
#if defined(SIRIUS_STACKED_CUDA_STANDIN)
    if (b__.name() == "cpu") {
        return;
    }
    /* all matrices fail twice, or a half of them in the first attempt */
    for (std::string every : {"1", "2"}) {
        Environment env({{"CUDA_STANDIN_SYEV_FAIL", every}, {"CUDA_STANDIN_SYEVD_FAIL", "1"}});
        std::vector<std::unique_ptr<Pair<complex_t>>> h;
        jobs.clear();
        for (size_t i = 0; i < sizes.size(); i++) {
            h.push_back(std::make_unique<Pair<complex_t>>(b__, a[i]));
            jobs.push_back(make_job(i, h.back()->d.data()));
        }
        auto const s0 = b__.stats();
        b__.heevd(jobs);
        auto const s1 = b__.stats();
        for (size_t i = 0; i < sizes.size(); i++) {
            z[i] = h[i]->get();
        }
        check("heevd, both solvers fail (" + every + ")", jobs, z);
        int64_t const num_host = s1.num_eig_host - s0.num_eig_host;
        bool const good        = num_host > 0 && num_host == s1.num_eig_failed - s0.num_eig_failed &&
                          (every != "1" || num_host == static_cast<int64_t>(sizes.size()));
        report("heevd, both solvers fail (" + every + "), solved on the host", good ? 0 : 1, 0);
    }
#endif
}

/// Repeat a matrix from a file: alone and in a large stack of copies.
static void
test_matrix(Backend& b__, std::string const& name__, int stack__)
{
    std::vector<complex_t> a;
    int const n = read_matrix(name__, a);
    if (!n) {
        std::printf("can't read %s\n", name__.c_str());
        num_failed++;
        return;
    }
    std::printf("%s, n = %i\n  alone: %s\n", name__.c_str(), n, solve_alone(b__, a, n).c_str());
    std::printf("  stack: %s\n", solve_alone(b__, a, n, stack__).c_str());
    auto s = b__.stats();
    std::printf("  %lld matrices were repeated one by one, %lld failed again, %lld solved on the host. %s\n",
                (long long)s.num_eig_repeated, (long long)s.num_eig_failed, (long long)s.num_eig_host,
                s.first_eig_repeated.c_str());
}

/// Which change of the matrix would help the solver of the library? All have the same eigen-vectors, apart from their order.
static void
test_matrix_variants(std::string const& backend__, std::string const& name__)
{
    std::vector<complex_t> a;
    int const n = read_matrix(name__, a);
    if (!n) {
        return;
    }
    double norm{0};
    for (int j = 0; j < n; j++) {
        for (int i = 0; i <= j; i++) {
            a[j + n * i] = std::conj(a[i + n * j]);
            norm += (i == j ? 1 : 2) * std::norm(a[i + n * j]);
        }
    }
    norm = std::sqrt(norm);
    struct Variant
    {
        std::string label;
        int n;
        std::vector<complex_t> a;
    };
    std::vector<Variant> variants({{"no change", n, a}});
    auto add = [&](std::string label__, int size__, std::function<complex_t(int, int)> f__) {
        variants.push_back({label__, size__, std::vector<complex_t>(static_cast<size_t>(size__) * size__)});
        for (int j = 0; j < size__; j++) {
            for (int i = 0; i < size__; i++) {
                variants.back().a[i + static_cast<size_t>(size__) * j] = f__(i, j);
            }
        }
    };
    auto at = [&](int i, int j) { return a[i + n * j]; };
    add("divided by the norm", n, [&](int i, int j) { return at(i, j) / norm; });
    add("the norm is added to the diagonal", n, [&](int i, int j) { return at(i, j) + (i == j ? norm : 0.0); });
    add("the norm is subtracted from the diagonal", n, [&](int i, int j) { return at(i, j) - (i == j ? norm : 0.0); });
    add("reversed order", n, [&](int i, int j) { return at(n - 1 - i, n - 1 - j); });
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return at(i, i).real() < at(j, j).real(); });
    add("sorted by the diagonal", n, [&](int i, int j) { return at(order[i], order[j]); });
    for (int m : {n + 1, n + 16, n + 32}) {
        add("extended to " + std::to_string(m), m,
            [&](int i, int j) { return i < n && j < n ? at(i, j) : complex_t(i == j ? 2 * norm : 0.0, 0.0); });
    }
    int const num{64};
    std::printf("  how many of %i copies fail:              XsyevBatched, then reversed | only Xsyevd\n", num);
    std::vector<std::array<int64_t, 3>> failures(variants.size());
    for (bool single : {false, true}) {
        Environment env({{"SIRIUS_STACKED_EIG", single ? "single" : "batched"}, {"SIRIUS_STACKED_DUMP", ""}});
        auto b = make_backend(backend__);
        for (size_t v = 0; v < variants.size(); v++) {
            auto const& x = variants[v];
            std::vector<std::unique_ptr<Pair<complex_t>>> copy;
            std::vector<Heevd_job> jobs(num);
            for (auto& j : jobs) {
                copy.push_back(std::make_unique<Pair<complex_t>>(*b, x.a));
                j.n = j.lda = x.n;
                j.a         = copy.back()->d.data();
            }
            auto const s0 = b->stats();
            b->heevd(jobs);
            auto const s1 = b->stats();
            if (single) {
                failures[v][2] = s1.num_eig_repeated - s0.num_eig_repeated;
            } else {
                failures[v][0] = s1.num_eig_repeated - s0.num_eig_repeated;
                failures[v][1] = s1.num_eig_failed - s0.num_eig_failed;
            }
        }
    }
    for (size_t v = 0; v < variants.size(); v++) {
        std::printf("  %-42s %12lld %12lld | %11lld\n", variants[v].label.c_str(), (long long)failures[v][0],
                    (long long)failures[v][1], (long long)failures[v][2]);
    }
}

/// Repeat large stacks of jobs of random size and order; the answer to a job must always be the same.
/** Jobs are taken from a pool, so the first answer to a member of the pool can be compared with all later ones bit by bit.
 *  Large arrays stay on the device: they are compared by small matrices <x|x>. Arrays which do not take part must not
 *  change. If the library behind the eigen-solver does not repeat its results to the last bit, only the accuracy decides
 *  and the number of different answers is printed. */
static void
stress(Backend& b__, double max_seconds__, int stack__)
{
    auto const start = std::chrono::steady_clock::now();
    auto seconds = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
    using Answer = std::vector<double>;
    struct Check
    {
        std::map<std::pair<int, int>, Answer> first;
        int64_t num{0};
        int64_t num_different{0};
        double diff{0};

        void
        operator()(int kind, int id, Answer const& a)
        {
            num++;
            auto r = first.insert({{kind, id}, a});
            if (!r.second && std::memcmp(a.data(), r.first->second.data(), a.size() * sizeof(double))) {
                num_different++;
                diff = std::max(diff, max_diff(a, r.first->second));
            }
        }
    };
    Check eig, solver;

    /* eigen-value problems: sizes of the subspace of 40 bands and around them, two sizes for the Jacobi method */
    std::vector<int> const sizes({12, 30, 40, 48, 77, 80, 96, 120, 128, 150, 160, 176, 192});
    int const pool = 12;
    struct Matrix
    {
        int n;
        double norm;
        std::unique_ptr<Pair<complex_t>> a;
    };
    std::vector<Matrix> matrices;
    int max_n{0};
    for (int n0 : sizes) {
        for (int i = 0; i < pool; i++) {
            /* a different size with the same padding */
            int n  = n0 - i % 3;
            auto h = i % 2 ? random_subspace(n) : random_hpd(n, n, -0.3 * n);
            double x{0};
            for (int c = 0; c < n; c++) {
                for (int r = 0; r < n; r++) {
                    x += std::norm(h[r + n * c]);
                }
            }
            matrices.push_back({n, std::sqrt(x), std::make_unique<Pair<complex_t>>(b__, h)});
            max_n = std::max(max_n, n);
        }
    }

    /* small k-points: apply_local, products, Cholesky */
    std::vector<Sphere_data> spheres;
    std::vector<int> nvec;
    std::vector<std::unique_ptr<Pair<complex_t>>> psi;
    std::vector<std::unique_ptr<Pair<double>>> pot;
    size_t max_ngk{0};
    int const max_vec{40};
    for (int i = 0; i < 24; i++) {
        spheres.emplace_back(std::array<int, 3>{24 + 3 * (i % 2), 24, i % 3 == 2 ? 30 : 20 + 4 * (i % 3)});
        auto& s = spheres.back();
        nvec.push_back(irnd(1, max_vec));
        psi.push_back(std::make_unique<Pair<complex_t>>(b__, random_vector<complex_t>(s.g.size() * nvec[i])));
        pot.push_back(std::make_unique<Pair<double>>(b__, random_vector<double>(s.box[0] * s.box[1] * s.box[2])));
        max_ngk = std::max(max_ngk, s.g.size());
    }
    std::vector<double> const kinetic(max_ngk, 0.5);

    /* nobody writes here */
    std::vector<std::unique_ptr<Pair<double>>> guard;
    size_t const guard_size = size_t(1) << 17;

    int64_t num_calls{0};
    int64_t num_info{0};
    int64_t num_bad_stacks{0};
    double worst{0};
    double worst_hpsi{0};
    int num_guard{0};
    int largest{0};
    while (seconds() < max_seconds__) {
        guard.push_back(std::make_unique<Pair<double>>(b__, random_vector<double>(guard_size)));
        int const num = irnd(0, 3) ? stack__ : irnd(1, stack__);
        largest       = std::max(largest, num);
        {
            /* mostly one size of the matrix as in the first steps of the solver, else a mixture */
            int const main = irnd(0, static_cast<int>(sizes.size()) - 1);
            bool const mix = irnd(0, 3) == 0;
            std::vector<int> id(num);
            std::vector<size_t> offset(num);
            size_t total{0};
            for (int i = 0; i < num; i++) {
                int k     = mix ? irnd(0, static_cast<int>(sizes.size()) - 1) : main;
                id[i]     = pool * k + irnd(0, pool - 1);
                offset[i] = total;
                size_t n  = matrices[id[i]].n;
                total += n * n;
            }
            /* eigen-vectors, H * eigen-vectors, residuals */
            if (3 * total * sizeof(complex_t) < b__.available() / 10 * 8) {
                Device_array<complex_t> z(b__, total), hz(b__, total), res(b__, total);
                Device_array<double> zero(b__, max_n);
                b__.zero(zero.data(), max_n * sizeof(double));
                std::vector<Copy_job> copy;
                std::vector<Heevd_job> jobs(num);
                for (int i = 0; i < num; i++) {
                    auto& m = matrices[id[i]];
                    Copy_job c;
                    c.m      = m.n;
                    c.src    = m.a->d.data();
                    c.dst    = z.data() + offset[i];
                    c.ld_src = c.ld_dst = m.n;
                    c.col.resize(m.n);
                    std::iota(c.col.begin(), c.col.end(), 0);
                    copy.push_back(c);
                    jobs[i].n = jobs[i].lda = m.n;
                    jobs[i].a               = z.data() + offset[i];
                }
                b__.copy(copy);
                auto again    = jobs;
                auto const s0 = b__.stats();
                b__.heevd(jobs);
                auto const s1   = b__.stats();
                bool const good = std::all_of(jobs.begin(), jobs.end(), [](Heevd_job const& j) { return j.info == 0; });
                if (s1.num_eig_repeated != s0.num_eig_repeated || !good) {
                    num_bad_stacks++;
                }
                if (!good && num_info < 5) {
                    /* the matrix alone and on the host, then the same stack once more */
                    int i = 0;
                    while (!jobs[i].info) {
                        i++;
                    }
                    auto const& m = matrices[id[i]];
                    std::printf("heevd failed: matrix %i, %s\n", id[i], jobs[i].message.c_str());
                    auto file = save_failed_matrix(m.a->h, m.n, "upper triangle is used; " + jobs[i].message);
                    std::printf("  saved as %s\n",
                                file.empty() ? "nothing, SIRIUS_STACKED_DUMP is not set" : file.c_str());
                    std::printf("  alone: %s\n", solve_alone(b__, m.a->h, m.n).c_str());
                    b__.copy(copy);
                    b__.heevd(again);
                    int num_again =
                            std::count_if(again.begin(), again.end(), [](Heevd_job const& j) { return j.info != 0; });
                    std::printf("  the same stack again: %i fail, this one %s\n", num_again,
                                again[i].info ? again[i].message.c_str() : "works");
                    /* the check below needs eigen-values and eigen-vectors of the same solution */
                    for (int k = 0; k < num; k++) {
                        int const info = jobs[k].info;
                        jobs[k]        = again[k];
                        jobs[k].info   = info ? info : again[k].info;
                    }
                }
                std::vector<Gemm_job> mult;
                std::vector<Residual_job> check;
                for (int i = 0; i < num; i++) {
                    auto& m = matrices[id[i]];
                    if (jobs[i].info) {
                        num_info++;
                        continue;
                    }
                    Gemm_job g;
                    g.m = g.n = g.k = g.lda = g.ldb = g.ldc = m.n;
                    g.a                                     = m.a->d.data();
                    g.b                                     = z.data() + offset[i];
                    g.c                                     = hz.data() + offset[i];
                    mult.push_back(g);
                    Residual_job r;
                    r.m = r.n = r.ld_hpsi = r.ld_spsi = r.ld_res = m.n;
                    r.hpsi                                       = g.c;
                    r.spsi                                       = g.b;
                    r.res                                        = res.data() + offset[i];
                    r.h_diag = r.o_diag = zero.data();
                    r.eval              = jobs[i].eval;
                    check.push_back(r);
                }
                b__.gemm(mult);
                b__.residuals(check);
                for (int i = 0, j = 0; i < num; i++) {
                    if (jobs[i].info) {
                        continue;
                    }
                    auto a = jobs[i].eval;
                    for (double e : check[j].norm) {
                        double const x = e / matrices[id[i]].norm;
                        worst          = std::isfinite(x) ? std::max(worst, x) : 1e100;
                        a.push_back(e);
                    }
                    j++;
                    eig(0, id[i], a);
                }
                num_calls++;
            }
        }
        {
            /* the same k-point several times, each time with its own arrays */
            std::vector<int> id(num);
            std::vector<size_t> offset(num);
            size_t total{0};
            size_t num_gk{0};
            for (int i = 0; i < num; i++) {
                id[i]     = irnd(0, static_cast<int>(spheres.size()) - 1);
                offset[i] = total;
                total += spheres[id[i]].g.size() * nvec[id[i]];
                num_gk += spheres[id[i]].g.size();
            }
            size_t const small = static_cast<size_t>(max_vec) * max_vec;
            if ((total + small * num) * sizeof(complex_t) < b__.available() / 10 * 8) {
                Device_array<complex_t> hpsi(b__, total), gram(b__, small * num);
                /* new places for the indices: tables of the backend have to be made again */
                Device_array<int> index(b__, num_gk);
                Device_array<double> ekin(b__, max_ngk);
                ekin.upload(kinetic.data());
                std::vector<int> all;
                for (int i : id) {
                    all.insert(all.end(), spheres[i].index.begin(), spheres[i].index.end());
                }
                index.upload(all.data());
                std::vector<Local_job> local;
                std::vector<Gemm_job> over;
                std::vector<Potrf_job> chol;
                std::vector<Trsm_job> solve;
                size_t pos{0};
                for (int i = 0; i < num; i++) {
                    auto& s       = spheres[id[i]];
                    int const ngk = s.g.size();
                    Local_job j;
                    j.box       = s.box;
                    j.ngk       = ngk;
                    j.nvec      = nvec[id[i]];
                    j.box_index = index.data() + pos;
                    j.ekin      = ekin.data();
                    j.v[0]      = pot[id[i]]->d.data();
                    j.psi       = psi[id[i]]->d.data();
                    j.hpsi      = hpsi.data() + offset[i];
                    j.ld_psi = j.ld_hpsi = ngk;
                    local.push_back(j);
                    pos += ngk;
                    Gemm_job g;
                    g.op_a = 'C';
                    g.m = g.n = g.ldc = j.nvec;
                    g.k = g.lda = g.ldb = ngk;
                    g.a = g.b = j.hpsi;
                    g.c       = gram.data() + small * i;
                    over.push_back(g);
                    Potrf_job p;
                    p.n = p.lda = j.nvec;
                    p.a         = g.c;
                    chol.push_back(p);
                    Trsm_job t;
                    t.m = t.ldb = ngk;
                    t.n = t.ldu = j.nvec;
                    t.u         = g.c;
                    t.b         = j.hpsi;
                    solve.push_back(t);
                }
                b__.apply_local(local);
                b__.gemm(over);
                std::vector<complex_t> h(small * num);
                gram.download(h.data());
                auto compare = [&](int kind) {
                    for (int i = 0; i < num; i++) {
                        auto* p = reinterpret_cast<double const*>(&h[small * i]);
                        solver(kind, id[i], Answer(p, p + 2 * nvec[id[i]] * nvec[id[i]]));
                    }
                };
                compare(0);
                b__.potrf(chol);
                b__.trsm(solve);
                b__.gemm(over);
                gram.download(h.data());
                compare(1);
                for (int i = 0; i < num; i++) {
                    int const n = nvec[id[i]];
                    for (int c = 0; c < n; c++) {
                        for (int r = 0; r < n; r++) {
                            double const x = std::abs(h[small * i + r + n * c] - (r == c ? 1.0 : 0.0));
                            worst_hpsi     = std::isfinite(x) ? std::max(worst_hpsi, x) : 1e100;
                        }
                    }
                }
            }
        }
        for (auto& e : guard) {
            num_guard += std::memcmp(e->get().data(), e->h.data(), guard_size * sizeof(double)) != 0;
        }
        if (guard.size() > 16) {
            std::swap(guard[irnd(0, static_cast<int>(guard.size()) - 1)], guard.back());
            guard.pop_back();
        }
    }
    auto s = b__.stats();
    std::printf("%lld stacks with up to %i jobs in %.0f s, %lld eigen-value problems\n", (long long)num_calls, largest,
                seconds(), (long long)eig.num);
    std::printf(
            "eigen-solver: %lld matrices were repeated one by one, %lld failed again, %lld solved on the host. %s\n",
            (long long)s.num_eig_repeated, (long long)s.num_eig_failed, (long long)s.num_eig_host,
            s.first_eig_repeated.c_str());
    std::printf("eigen-solver: this happened in %lld of the stacks\n", (long long)num_bad_stacks);
    std::printf("eigen-solver: %lld answers differ from the first one, at most by %.2e\n", (long long)eig.num_different,
                eig.diff);
    report("stress, failures of heevd", num_info, 0);
    report("stress, |H z - e z| / |H|", worst, 1e-12);
    report("stress, heevd compared with the first answer", eig.diff, is_reproducible(b__) ? 0 : 1e-9);
    report("stress, the other kernels, number of differences", solver.num_different, 0);
    report("stress, orthogonality after potrf and trsm", worst_hpsi, 1e-6);
    report("stress, arrays which nobody may touch", num_guard, 0);
}

/// Seconds for a function, the best of several calls. Everything is waited for.
static double
best_time(Backend& b__, void const* any__, int repeat__, std::function<void()> f__)
{
    double best{1e10};
    char dummy;
    for (int i = 0; i <= repeat__; i++) {
        b__.copy_to_host(&dummy, any__, 1);
        auto t0 = std::chrono::steady_clock::now();
        f__();
        b__.copy_to_host(&dummy, any__, 1);
        /* the first call makes tables and plans */
        if (i > 0) {
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
    }
    return best;
}

static bool
same_bits(std::vector<complex_t> const& a__, std::vector<complex_t> const& b__)
{
    return a__.size() == b__.size() && !std::memcmp(a__.data(), b__.data(), a__.size() * sizeof(complex_t));
}

template <typename T>
static double
relative_diff(std::vector<T> const& a__, std::vector<T> const& b__)
{
    double x{1e-100};
    for (auto const& e : b__) {
        x = std::max(x, std::abs(e));
    }
    return max_diff(a__, b__) / x;
}

/// Which version of the matrix product is the best for which size? Small mode only checks that everything runs.
static void
scan_gemm(std::string const& name__, bool small__, int repeat__)
{
    struct Variant
    {
        char const* label;
        char const* method;
        char const* tile;
        char const* streams;
    };
    std::vector<Variant> const variants({{"32x32x32", "native", "32x32x32", ""},
                                         {"64x32x32", "native", "64x32x32", ""},
                                         {"tensor64", "native", "tensor64x64", ""},
                                         {"tensor32", "native", "tensor64x32", ""},
                                         {"1 stream", "cublas", "", "1"},
                                         {"4 streams", "cublas", "", "4"},
                                         {"batched", "cublas_batched", "", ""}});
    struct Case
    {
        bool inner;
        int bands;
        /* columns of B, the number of new bands in a step of the solver */
        int narrow;
        int npw;
        int num_jobs;
        std::vector<double> time;
        /* results of all bits: our kernels against each other, those with tensor cores against each other, single calls
           of the library in one and in several streams, the library in batches of 1, 2 and all jobs */
        std::vector<complex_t> native, tensor, single, batched;
        bool same_native{true};
        bool same_tensor{true};
        bool same_single{true};
        bool same_batched{true};
    };
    std::vector<Case> cases;
    size_t const most_input  = small__ ? 4000000 : 200000000;
    size_t const most_output = small__ ? 2000000 : 60000000;
    for (bool inner : {true, false}) {
        for (int npw : {500, 2000, 5400, 20000}) {
            for (int bands : {16, 32, 64, 128, 256}) {
                if (small__ && (npw > 2000 || bands > 64)) {
                    continue;
                }
                Case c;
                c.inner     = inner;
                c.bands     = bands;
                c.narrow    = bands;
                c.npw       = npw;
                double work = 8.0 * bands * bands * npw;
                c.num_jobs  = static_cast<int>(std::min({small__ ? 4.0 : 512.0, std::max(8.0, 4e10 / work),
                                                         double(most_input) / (size_t(bands) * npw) / 2,
                                                         double(most_output) / (size_t(bands) * std::max(bands, npw))}));
                cases.push_back(c);
            }
        }
        /* few products as in the calls of a small stack, also of many bands with a few new ones */
        struct Few
        {
            int bands, narrow, npw, num_jobs;
        };
        for (auto const& f : std::vector<Few>({{48, 48, 5400, 12},
                                               {48, 48, 5400, 48},
                                               {130, 45, 5400, 12},
                                               {130, 45, 5400, 48},
                                               {300, 20, 20000, 12},
                                               {200, 200, 20000, 4}})) {
            if (small__ && f.npw > 5400) {
                continue;
            }
            Case c;
            c.inner    = inner;
            c.bands    = f.bands;
            c.narrow   = f.narrow;
            c.npw      = f.npw;
            c.num_jobs = small__ ? 2 : f.num_jobs;
            cases.push_back(c);
        }
    }
    auto const noise = random_vector<complex_t>(small__ ? 100000 : 4000000);

    for (auto const& v : variants) {
        Environment env({{"SIRIUS_STACKED_GEMM", v.method},
                         {"SIRIUS_STACKED_GEMM_TILE", v.tile},
                         {"SIRIUS_STACKED_GEMM_STREAMS", v.streams}});
        auto backend = make_backend(name__);
        auto& b      = *backend;
        Device_array<complex_t> input(b, most_input);
        Device_array<complex_t> output(b, most_output);
        for (size_t i = 0; i < most_input; i += noise.size()) {
            b.copy_to_device(input.data() + i, noise.data(),
                             std::min(noise.size(), most_input - i) * sizeof(complex_t));
        }
        for (auto& c : cases) {
            std::vector<Gemm_job> jobs(c.num_jobs);
            size_t in{0};
            size_t out{0};
            for (auto& j : jobs) {
                j.op_a = c.inner ? 'C' : 'N';
                j.m    = c.inner ? c.bands : c.npw;
                j.n    = c.narrow;
                j.k    = c.inner ? c.npw : c.bands;
                j.lda  = c.npw;
                j.ldb  = j.k;
                j.ldc  = j.m;
                j.a    = input.data() + in;
                in += size_t(c.npw) * c.bands;
                j.b = input.data() + in;
                in += size_t(j.k) * j.n;
                j.c = output.data() + out;
                out += size_t(j.m) * j.n;
            }
            c.time.push_back(best_time(b, input.data(), repeat__, [&]() { b.gemm(jobs); }) / c.num_jobs);

            auto check = [&](std::vector<complex_t>& ref, bool& same) {
                std::vector<complex_t> h(std::min<size_t>(out, 4 * size_t(jobs[0].m) * jobs[0].n));
                b.copy_to_host(h.data(), output.data(), h.size() * sizeof(complex_t));
                if (ref.empty()) {
                    ref = h;
                }
                same = same && same_bits(ref, h);
                if (relative_diff(ref, h) > 1e-12) {
                    num_failed++;
                    std::printf("FAILED: %s, %i bands, %i plane waves\n", v.label, c.bands, c.npw);
                }
            };
            if (std::string(v.tile).find("tensor") == 0) {
                check(c.tensor, c.same_tensor);
            } else if (std::string(v.method) == "native") {
                check(c.native, c.same_native);
            } else if (std::string(v.method) == "cublas") {
                check(c.single, c.same_single);
            } else {
                check(c.batched, c.same_batched);
                for (int n : {1, 2}) {
                    for (int i = 0; i + n <= 4 && i + n <= c.num_jobs; i += n) {
                        b.gemm({jobs.begin() + i, jobs.begin() + i + n});
                    }
                    check(c.batched, c.same_batched);
                }
            }
        }
    }
    std::printf("\nmatrix products, us per job; streams - one call of the library per job in so many streams (the "
                "choice for "
                "large jobs), batched - one call for all jobs of equal shape\n");
    std::printf("tensor64, tensor32 - our kernel with tensor cores and tiles of 64x64 and 64x32\n");
    std::printf("bits: ours, tensor - all tiles give the same bits; single - the number of streams does not matter; "
                "batched - "
                "batches of 1, 2 and all jobs do not differ\n");
    std::printf("%-24s %6s %8s", "bands x new x plane waves", "jobs", "Mflop");
    for (auto const& v : variants) {
        std::printf(" %10s", v.label);
    }
    std::printf(" %10s %10s %6s %6s %6s %7s\n", "best TF/s", "tensorTF/s", "ours", "tensor", "single", "batched");
    for (auto const& c : cases) {
        double const work = 8.0 * c.bands * c.narrow * c.npw;
        std::printf("%-6s %3i x %3i x %5i %6i %8.1f", c.inner ? "A^H B" : "A z", c.bands, c.narrow, c.npw, c.num_jobs,
                    work / 1e6);
        for (double t : c.time) {
            std::printf(" %10.2f", t * 1e6);
        }
        std::printf(" %10.2f %10.2f %6s %6s %6s %7s\n", work / *std::min_element(c.time.begin(), c.time.end()) / 1e12,
                    work / c.time[2] / 1e12, c.same_native ? "same" : "differ", c.same_tensor ? "same" : "differ",
                    c.same_single ? "same" : "differ", c.same_batched ? "same" : "differ");
        /* the engine relies on this */
        if (!c.same_single) {
            num_failed++;
            std::printf("FAILED: the result of the library depends on the number of streams\n");
        }
    }
    std::fflush(stdout);
}

/// Products of any shape with all versions of our kernel.
/** A result must not differ from that of the default kernel by more than rounding errors. It must have the same bits alone,
 *  in a list, and in a list in another order where one product has NaNs. This has to hold on a real device, too. */
static void
test_products(std::string const& name__)
{
    std::vector<Gemm_job> shapes;
    for (int k : {1, 3, 4, 5, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 257, 767, 768, 769, 1024, 1500, 5400}) {
        for (char op : {'C', 'N'}) {
            Gemm_job j;
            j.op_a = op;
            j.m    = irnd(1, 70);
            j.n    = irnd(1, 70);
            j.k    = k;
            shapes.push_back(j);
        }
    }
    for (int m : {8, 9, 16, 17, 32, 33, 48, 64, 65, 128, 129, 136, 300}) {
        for (char op : {'C', 'N'}) {
            Gemm_job j;
            j.op_a = op;
            j.op_b = irnd(0, 3) ? 'N' : 'C';
            j.m    = m;
            j.n    = irnd(1, 140);
            j.k    = irnd(1, 400);
            shapes.push_back(j);
        }
    }
    for (int i = 0; i < 40; i++) {
        Gemm_job j;
        j.op_a = irnd(0, 1) ? 'C' : 'N';
        j.op_b = irnd(0, 1) ? 'C' : 'N';
        j.m    = irnd(1, 40);
        j.n    = irnd(1, 40);
        j.k    = irnd(1, 80);
        shapes.push_back(j);
    }
    size_t num_in{0};
    size_t num_out{0};
    for (auto& j : shapes) {
        j.lda   = (j.op_a == 'N' ? j.m : j.k) + irnd(0, 3);
        j.ldb   = (j.op_b == 'N' ? j.k : j.n) + irnd(0, 3);
        j.ldc   = j.m + irnd(0, 3);
        j.alpha = irnd(0, 1) ? complex_t(1, 0) : complex_t(rnd(), rnd());
        j.beta  = irnd(0, 1) ? complex_t(0, 0) : complex_t(rnd(), rnd());
        num_in  = std::max(
                {num_in, size_t(j.lda) * (j.op_a == 'N' ? j.k : j.m), size_t(j.ldb) * (j.op_b == 'N' ? j.n : j.k)});
        num_out += size_t(j.ldc) * j.n;
    }
    size_t const num   = shapes.size();
    auto const numbers = random_vector<complex_t>(num_in + num);
    auto const old     = random_vector<complex_t>(num_out);

    std::vector<complex_t> ref;
    std::vector<std::string> tiles({"32x32x32", "64x64x32"});
    char const* chosen = std::getenv("SIRIUS_STACKED_GEMM_TILE");
    if (chosen && std::string(chosen).find("tensor") == 0) {
        /* only on request: if they are wrong on some device, the test of the default kernels has to pass nevertheless */
        tiles.insert(tiles.end(), {"tensor64x64", "tensor64x32"});
    }
    for (auto const& tile : tiles) {
        Environment env({{"SIRIUS_STACKED_GEMM", "native"}, {"SIRIUS_STACKED_GEMM_TILE", tile}});
        auto backend = make_backend(name__);
        auto& b      = *backend;
        Pair<complex_t> in(b, numbers);
        Pair<complex_t> bad(b, std::vector<complex_t>(num_in, std::numeric_limits<double>::quiet_NaN()));
        auto run = [&](std::vector<int> const& order, bool alone, int poison) {
            Pair<complex_t> out(b, old);
            std::vector<Gemm_job> jobs(num);
            size_t pos{0};
            for (size_t i = 0; i < num; i++) {
                jobs[i]   = shapes[i];
                jobs[i].a = static_cast<int>(i) == poison ? bad.d.data() : in.d.data() + i;
                jobs[i].b = in.d.data() + num - i;
                jobs[i].c = out.d.data() + pos;
                pos += size_t(shapes[i].ldc) * shapes[i].n;
            }
            std::vector<Gemm_job> list;
            for (int i : order) {
                list.push_back(jobs[i]);
                if (alone) {
                    b.gemm(list);
                    list.clear();
                }
            }
            b.gemm(list);
            return out.get();
        };
        std::vector<int> order(num);
        std::iota(order.begin(), order.end(), 0);
        auto const x = run(order, false, -1);
        auto const y = run(order, true, -1);
        std::shuffle(order.begin(), order.end(), rng);
        int const poison = num / 2;
        auto const z     = run(order, false, poison);
        if (ref.empty()) {
            ref = x;
        }
        double diff{0};
        int num_alone{0};
        int num_other{0};
        size_t pos{0};
        for (size_t i = 0; i < num; i++) {
            auto const& j     = shapes[i];
            size_t const size = size_t(j.ldc) * j.n;
            for (size_t e = pos; e < pos + size; e++) {
                double const d = std::abs(x[e] - ref[e]) / (j.k + 10);
                diff           = std::max(diff, d <= 1e300 ? d : 1e300);
            }
            num_alone += std::memcmp(&x[pos], &y[pos], size * sizeof(complex_t)) != 0;
            num_other += static_cast<int>(i) != poison && std::memcmp(&x[pos], &z[pos], size * sizeof(complex_t)) != 0;
            pos += size;
        }
        report("products, " + tile + ", difference / terms", diff, 2e-15);
        report("products, " + tile + ", other bits alone", num_alone, 0);
        report("products, " + tile + ", other bits in another list", num_other, 0);
    }
}

/// All kernels for the native transforms give the same: many lengths, shifted spheres and spheres with holes.
static void
test_plane_kernels(std::string const& name__)
{
    struct Case
    {
        Sphere_data sphere;
        std::vector<int> index;
        int nspin;
        std::vector<complex_t> psi;
        std::vector<double> ekin;
        std::vector<double> v;
        std::vector<complex_t> hpsi;
        std::vector<double> rho;
    };
    int const bands = 3;
    std::vector<Case> cases;
    /* one, two and three stages; 128, 256 and 512 threads */
    std::vector<std::array<int, 3>> const boxes({{12, 16, 8},
                                                 {15, 45, 6},
                                                 {45, 45, 5},
                                                 {48, 54, 4},
                                                 {75, 20, 6},
                                                 {64, 64, 4},
                                                 {27, 96, 4},
                                                 {100, 80, 4},
                                                 {10, 24, 6},
                                                 {24, 9, 6}});
    for (auto const& box : boxes) {
        for (int nspin : {1, 2}) {
            /* 0: around the origin, 1: far from it, 2: with holes */
            for (int kind : {0, 1, 2}) {
                Case c{Sphere_data(box), {}, nspin, {}, {}, {}, {}, {}};
                for (int i : c.sphere.index) {
                    int const x = i % box[0];
                    int const y = i / box[0] % box[1];
                    int const z = i / (box[0] * box[1]);
                    if (kind == 1) {
                        c.index.push_back((x + 5) % box[0] + box[0] * ((y + 7) % box[1] + box[1] * z));
                    } else if (kind == 0 || (x != 2 && y != 1)) {
                        c.index.push_back(i);
                    }
                }
                size_t const nr = size_t(box[0]) * box[1] * box[2];
                c.psi           = random_vector<complex_t>(c.index.size() * nspin * bands);
                c.ekin          = random_vector<double>(c.index.size());
                c.v             = random_vector<double>(nr * nspin * nspin);
                cases.push_back(c);
            }
        }
    }
    double diff{0};
    for (std::string method : {"planes_general", "planes", "lines"}) {
        Environment env({{"SIRIUS_STACKED_FFT", method}});
        auto backend = make_backend(name__);
        auto& b      = *backend;
        std::vector<Pair<int>> index;
        std::vector<Pair<double>> ekin, v, rho;
        std::vector<Pair<complex_t>> psi, hpsi;
        std::vector<Local_job> local;
        std::vector<Density_job> density;
        for (auto const& c : cases) {
            index.emplace_back(b, c.index);
            ekin.emplace_back(b, c.ekin);
            v.emplace_back(b, c.v);
            rho.emplace_back(b, std::vector<double>(c.v.size(), 0.0));
            psi.emplace_back(b, c.psi);
            hpsi.emplace_back(b, std::vector<complex_t>(c.psi.size(), 0.0));
            size_t const nr = c.v.size() / (c.nspin * c.nspin);
            Local_job j;
            j.box       = c.sphere.box;
            j.ngk       = static_cast<int>(c.index.size());
            j.nvec      = bands;
            j.nspin     = c.nspin;
            j.box_index = index.back().d.data();
            j.ekin      = ekin.back().d.data();
            j.psi       = psi.back().d.data();
            j.hpsi      = hpsi.back().d.data();
            j.ld_psi = j.ld_hpsi = j.ngk * c.nspin;
            Density_job d;
            d.box       = j.box;
            d.ngk       = j.ngk;
            d.nvec      = bands;
            d.nspin     = c.nspin;
            d.box_index = j.box_index;
            d.psi       = j.psi;
            d.ld_psi    = j.ld_psi;
            d.weight    = {0.5, 0.0, 1.5};
            for (int i = 0; i < c.nspin * c.nspin; i++) {
                j.v[i]   = v.back().d.data() + nr * i;
                d.rho[i] = rho.back().d.data() + nr * i;
            }
            local.push_back(j);
            density.push_back(d);
        }
        b.apply_local(local);
        b.add_density(density);
        for (size_t i = 0; i < cases.size(); i++) {
            auto const h = hpsi[i].get();
            auto const r = rho[i].get();
            if (cases[i].hpsi.empty()) {
                cases[i].hpsi = h;
                cases[i].rho  = r;
            }
            diff = std::max({diff, relative_diff(h, cases[i].hpsi), relative_diff(r, cases[i].rho)});
        }
    }
    report("kernels for planes and lines", diff, 1e-13);
}

/// Kernels for planes against kernels for lines and the library, and the size of the chunks.
static void
scan_fft(std::string const& name__, bool small__, int repeat__)
{
    struct Variant
    {
        char const* label;
        char const* method;
        char const* chunk;
        char const* rows;
    };
    std::vector<Variant> const variants({{"planes, 2 GB", "planes", "2048", "1"},
                                         {"planes, rows 2", "planes", "2048", "2"},
                                         {"planes, rows 4", "planes", "2048", "4"},
                                         {"planes, 512 MB", "planes", "512", "1"},
                                         {"planes, 128 MB", "planes", "128", "1"},
                                         {"planes, 32 MB", "planes", "32", "1"},
                                         {"general planes", "planes_general", "2048", "1"},
                                         {"lines, 2 GB", "lines", "2048", "1"},
                                         {"lines, 128 MB", "lines", "128", "1"},
                                         {"library, 2 GB", "cufft", "2048", "1"}});
    struct Case
    {
        int side;
        int nspin;
        int num_jobs;
        int bands;
        std::vector<complex_t> hpsi;
        std::vector<double> rho;
        std::vector<int> index[2];
        /* seconds of apply_local for all versions */
        std::vector<double> time;
    };
    std::vector<Case> cases;
    for (int n : small__ ? std::vector<int>({18, 60}) : std::vector<int>({32, 45, 48, 64, 80, 100})) {
        for (int nspin : {1, 2}) {
            int const num = small__ ? 2 : std::max(4, static_cast<int>(256 * std::pow(45.0 / n, 3)) / nspin);
            cases.push_back({n, nspin, num, small__ ? 3 : 60, {}, {}, {}, {}});
            for (auto& e : cases.back().index) {
                e = Sphere_data({n, n, n}, 0.237, true).index;
            }
        }
    }
    auto const noise = random_vector<complex_t>(1 << 20);
    auto const pot   = random_vector<double>(4 * 100 * 100 * 100);
    std::printf("\nlocal potential and density, us per band (the same jobs for all versions)\n");
    std::printf("%-5s %5s %5s  %-16s %12s %12s %14s %14s\n", "box", "nspin", "jobs", "version", "apply_local",
                "add_density", "change of Hpsi", "of density");
    std::vector<std::string> table(cases.size());
    for (auto const& v : variants) {
        Environment env({{"SIRIUS_STACKED_FFT", v.method},
                         {"SIRIUS_STACKED_FFT_CHUNK", v.chunk},
                         {"SIRIUS_STACKED_FFT_ROWS", v.rows}});
        auto backend = make_backend(name__);
        auto& b      = *backend;
        for (size_t ic = 0; ic < cases.size(); ic++) {
            auto& c      = cases[ic];
            int const nr = c.side * c.side * c.side;
            std::vector<Device_array<int>> index;
            std::vector<Device_array<complex_t>> psi;
            for (auto const& e : c.index) {
                index.emplace_back(b, e.size());
                index.back().upload(e.data());
            }
            Device_array<double> field(b, size_t(nr) * 4);
            field.upload(pot.data());
            Device_array<double> ekin(b, c.index[0].size() + c.index[1].size());
            ekin.upload(pot.data());
            Device_array<double> rho(b, size_t(nr) * 4);
            b.zero(rho.data(), rho.size() * sizeof(double));
            std::vector<Local_job> local(c.num_jobs);
            std::vector<Density_job> density(c.num_jobs);
            std::vector<Device_array<complex_t>> hpsi;
            for (int i = 0; i < c.num_jobs; i++) {
                int const ngk = static_cast<int>(c.index[i % 2].size());
                psi.emplace_back(b, size_t(ngk) * c.nspin * c.bands);
                hpsi.emplace_back(b, psi.back().size());
                for (size_t k = 0; k < psi.back().size(); k += noise.size()) {
                    b.copy_to_device(psi.back().data() + k, noise.data(),
                                     std::min(noise.size(), psi.back().size() - k) * sizeof(complex_t));
                }
                auto& j     = local[i];
                j.box       = {c.side, c.side, c.side};
                j.ngk       = ngk;
                j.nvec      = c.bands;
                j.nspin     = c.nspin;
                j.box_index = index[i % 2].data();
                j.ekin      = ekin.data();
                j.psi       = psi.back().data();
                j.hpsi      = hpsi.back().data();
                j.ld_psi = j.ld_hpsi = ngk * c.nspin;
                auto& d              = density[i];
                d.box                = j.box;
                d.ngk                = ngk;
                d.nvec               = c.bands;
                d.nspin              = c.nspin;
                d.box_index          = j.box_index;
                d.psi                = j.psi;
                d.ld_psi             = j.ld_psi;
                d.weight.assign(c.bands, 0.5);
                for (int k = 0; k < c.nspin * c.nspin; k++) {
                    j.v[k]   = field.data() + size_t(nr) * k;
                    d.rho[k] = rho.data() + size_t(nr) * k;
                }
            }
            double const num = double(c.num_jobs) * c.bands;
            double const t1  = best_time(b, rho.data(), repeat__, [&]() { b.apply_local(local); }) / num;
            double const t2  = best_time(b, rho.data(), repeat__, [&]() { b.add_density(density); }) / num;
            c.time.push_back(t1);
            /* compare a part of the results */
            std::vector<complex_t> h(std::min<size_t>(psi[0].size(), 200000));
            b.copy_to_host(h.data(), hpsi[0].data(), h.size() * sizeof(complex_t));
            std::vector<double> r(size_t(nr) * c.nspin * c.nspin);
            b.zero(rho.data(), rho.size() * sizeof(double));
            b.add_density(density);
            b.copy_to_host(r.data(), rho.data(), r.size() * sizeof(double));
            if (c.hpsi.empty()) {
                c.hpsi = h;
                c.rho  = r;
            }
            double const diff = relative_diff(h, c.hpsi);
            double const drho = relative_diff(r, c.rho);
            char line[200];
            std::snprintf(line, sizeof(line), "%-5i %5i %5i  %-16s %12.3f %12.3f %14.1e %14.1e\n", c.side, c.nspin,
                          c.num_jobs, v.label, t1 * 1e6, t2 * 1e6, diff, drho);
            table[ic] += line;
            if (diff > 1e-12 || drho > 1e-12) {
                num_failed++;
                table[ic] += "FAILED\n";
            }
        }
    }
    for (auto const& e : table) {
        std::printf("%s", e.c_str());
    }
    /* Do accesses to the shared memory limit apply_local? In one pass 32 threads can reach 8 complex numbers in different
       banks. The passes per point were counted for the loops of Plane_local_kernel with one spin component; rows at a
       distance of 2 or 4 modulo 8 need more of them, everything else stays the same. If the passes are the limit then
       the times grow in this proportion. */
    std::map<int, std::array<double, 3>> const passes({{32, {1.12, 1.83, 3.09}},
                                                       {45, {1.23, 1.58, 2.63}},
                                                       {48, {1.11, 1.63, 2.61}},
                                                       {64, {1.09, 1.74, 3.00}},
                                                       {80, {1.07, 1.65, 2.83}},
                                                       {100, {1.14, 1.69, 2.82}}});
    std::printf(
            "\napply_local and the shared memory, one spin component; cost of a pass from the times with rows 2 and 4\n"
            "%-5s %28s %22s %22s %18s\n",
            "box", "us per band, rows 1, 2, 4", "ratio of the times", "ratio of the passes", "passes / time");
    for (auto const& c : cases) {
        auto const it = passes.find(c.side);
        if (c.nspin != 1 || it == passes.end()) {
            continue;
        }
        auto const& n     = it->second;
        double const pass = (c.time[2] - c.time[1]) / (n[2] - n[1]);
        std::printf("%-5i %10.3f %8.3f %8.3f %8s 1 : %4.2f : %4.2f %8s 1 : %4.2f : %4.2f %17.0f%%\n", c.side,
                    c.time[0] * 1e6, c.time[1] * 1e6, c.time[2] * 1e6, "", c.time[1] / c.time[0], c.time[2] / c.time[0],
                    "", n[1] / n[0], n[2] / n[0], 100 * n[0] * pass / c.time[0]);
    }
    std::printf("close to 100%%: only fewer accesses to the shared memory make these kernels faster\n");
    std::fflush(stdout);
}

/// Matrices for the eigen-solver in the memory of a backend of their own, as a stack has it.
struct Heevd_stack
{
    int n;
    std::unique_ptr<Backend> backend;
    Device_array<complex_t> matrix;
    std::vector<Heevd_job> jobs;

    Heevd_stack(std::string const& name__, int n__, int num__)
        : n{n__}
        , backend{make_backend(name__, 0.45)}
        , matrix(*backend, size_t(n__) * n__ * num__)
        , jobs(num__)
    {
        for (int i = 0; i < num__; i++) {
            jobs[i].n   = n;
            jobs[i].lda = n;
            jobs[i].a   = matrix.data() + size_t(n) * n * i;
        }
    }

    /// The solver has replaced the matrices.
    void
    fill(std::vector<complex_t> const& a__)
    {
        for (auto& e : jobs) {
            backend->copy_to_device(e.a, a__.data(), a__.size() * sizeof(complex_t));
        }
        wait();
    }

    void
    wait()
    {
        char dummy;
        backend->copy_to_host(&dummy, matrix.data(), 1);
    }
};

/// Milliseconds until all functions, each in its own thread, are ready.
static double
time_at_once(std::vector<std::function<void()>> const& list__)
{
    auto const t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> threads;
    for (size_t i = 1; i < list__.size(); i++) {
        threads.emplace_back(list__[i]);
    }
    list__[0]();
    for (auto& t : threads) {
        t.join();
    }
    return 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/// Eigen-value problems as large crystals have them: only few of them have the same size.
/** The solver goes from column to column of a matrix with a few kernels for each, and a small batch keeps only a part of
 *  the device busy with them. How long does a call take if the batch is small, is the solver for single matrices better,
 *  and do two calls of two stacks share the device? */
static void
scan_heevd(std::string const& name__, bool small__, int repeat__)
{
    std::vector<int> const sizes(small__ ? std::vector<int>({40, 96}) : std::vector<int>({192, 384, 576, 800, 1184}));
    std::vector<int> const batches(small__ ? std::vector<int>({1, 2}) : std::vector<int>({1, 4, 16, 64}));
    std::printf(
            "\neigen-value problems, ms per call; two calls - from two threads at once, each with a batch; on device - "
            "mean time of each of these two on the device\n");
    std::printf("%5s %6s %14s %14s %14s %14s %16s\n", "n", "batch", "XsyevBatched", "per matrix", "two calls",
                "on device", "Xsyevd, one each");
    for (int n : sizes) {
        auto const a = random_vector<complex_t>(size_t(n) * n);
        for (int num : batches) {
            if (a.size() * num * sizeof(complex_t) > size_t(1) << 30) {
                continue;
            }
            /* the best call of all threads together, mean time of a call on the device */
            auto run = [&](char const* method__, int num_threads__) {
                Environment env({{"SIRIUS_STACKED_EIG", method__}});
                std::vector<std::unique_ptr<Heevd_stack>> stacks;
                std::vector<std::function<void()>> calls;
                for (int t = 0; t < num_threads__; t++) {
                    stacks.push_back(std::make_unique<Heevd_stack>(name__, n, num));
                    auto* e = stacks.back().get();
                    calls.push_back([e]() { e->backend->heevd(e->jobs); });
                }
                double best{1e10};
                /* the first call makes tables */
                for (int r = 0; r <= repeat__; r++) {
                    for (auto& e : stacks) {
                        e->fill(a);
                        if (r == 1) {
                            e->backend->reset_stats();
                        }
                    }
                    double const t = time_at_once(calls);
                    best           = r > 0 ? std::min(best, t) : best;
                }
                double on_device{0};
                for (auto& e : stacks) {
                    e->wait();
                    auto const w = e->backend->stats().work[static_cast<int>(work_t::heevd)];
                    on_device += 1e3 * w.seconds / std::max<double>(1, w.num_calls) / num_threads__;
                }
                return std::array<double, 2>({best, on_device});
            };
            double const one = run("batched", 1)[0];
            auto const two   = run("batched", 2);
            std::printf("%5i %6i %14.2f %14.3f %14.2f %14.2f", n, num, one, one / num, two[0], two[1]);
            if (num <= 4) {
                std::printf(" %16.2f", run("single", 1)[0]);
            }
            std::printf("\n");
        }
    }
    /* the other stack usually does something else at this time: does it get the part of the device which is free? */
    std::printf(
            "\neigen-solver of one stack while the other one applies the local potential (box 72), ms; if the calls "
            "share the device\nboth together take as long as one of them, otherwise as long as their sum\n");
    std::printf("%5s %6s %14s %14s %14s\n", "n", "batch", "eigen-solver", "potential", "both together");
    int const box   = small__ ? 18 : 72;
    int const bands = small__ ? 2 : 100;
    for (int n : small__ ? std::vector<int>({40}) : std::vector<int>({384, 800})) {
        int const num = small__ ? 2 : 16;
        auto const a  = random_vector<complex_t>(size_t(n) * n);
        Heevd_stack eig(name__, n, num);
        auto other = make_backend(name__, 0.45);
        Sphere_data const sphere({box, box, box}, 0.237, true);
        int const ngk = static_cast<int>(sphere.index.size());
        Pair<int> index(*other, sphere.index);
        Pair<double> v(*other, random_vector<double>(size_t(box) * box * box));
        Pair<double> ekin(*other, random_vector<double>(ngk));
        Pair<complex_t> psi(*other, random_vector<complex_t>(size_t(ngk) * bands));
        Pair<complex_t> hpsi(*other, psi.h);
        Local_job j;
        j.box       = sphere.box;
        j.ngk       = ngk;
        j.nvec      = bands;
        j.box_index = index.d.data();
        j.ekin      = ekin.d.data();
        j.v[0]      = v.d.data();
        j.psi       = psi.d.data();
        j.hpsi      = hpsi.d.data();
        j.ld_psi = j.ld_hpsi = ngk;
        int num_calls{1};
        auto solve = [&]() { eig.backend->heevd(eig.jobs); };
        auto apply = [&]() {
            for (int i = 0; i < num_calls; i++) {
                other->apply_local({j});
            }
            char dummy;
            other->copy_to_host(&dummy, hpsi.d.data(), 1);
        };
        auto best = [&](std::vector<std::function<void()>> const& list__) {
            double t{1e10};
            for (int r = 0; r <= repeat__; r++) {
                eig.fill(a);
                double const x = time_at_once(list__);
                t              = r > 0 ? std::min(t, x) : t;
            }
            return t;
        };
        double const t1 = best({solve});
        /* about the same time for both */
        num_calls       = std::max(1, static_cast<int>(t1 / best({apply})));
        double const t2 = best({apply});
        std::printf("%5i %6i %14.2f %14.2f %14.2f\n", n, num, t1, t2, best({solve, apply}));
        /* the arrays and both backends are released now */
        eig.wait();
    }
    std::fflush(stdout);
}

/// Calls with many small launches while the other stack keeps the device busy with large ones.
/** Each launch of the eigen-solver or of potrf needs the result of the one before. If it waits behind the kernels of the
 *  other stack, such a call takes much longer than alone. Does a CUDA stream of high priority help, and what does it cost
 *  the other stack? */
static void
scan_waiting(std::string const& name__, bool small__, int repeat__)
{
    /* the other stack: local potential for all bands of a k-point, or large products */
    int const box   = small__ ? 18 : 72;
    int const bands = small__ ? 2 : 800;
    auto other      = make_backend(name__, 0.25);
    Sphere_data const sphere({box, box, box}, 0.237, true);
    int const ngk = static_cast<int>(sphere.index.size());
    Pair<int> index(*other, sphere.index);
    Pair<double> v(*other, random_vector<double>(size_t(box) * box * box));
    Pair<double> ekin(*other, random_vector<double>(ngk));
    Pair<complex_t> psi(*other, random_vector<complex_t>(size_t(ngk) * bands));
    Pair<complex_t> hpsi(*other, psi.h);
    Local_job local;
    local.box       = sphere.box;
    local.ngk       = ngk;
    local.nvec      = bands;
    local.box_index = index.d.data();
    local.ekin      = ekin.d.data();
    local.v[0]      = v.d.data();
    local.psi       = psi.d.data();
    local.hpsi      = hpsi.d.data();
    local.ld_psi = local.ld_hpsi = ngk;
    int const m                  = small__ ? 64 : 800;
    int const l                  = small__ ? 64 : 40000;
    Device_array<complex_t> a(*other, size_t(l) * m);
    Device_array<complex_t> c(*other, size_t(m) * m);
    other->zero(a.data(), a.size() * sizeof(complex_t));
    Gemm_job product;
    product.op_a = 'C';
    product.m = product.n = m;
    product.k             = l;
    product.a = product.b = a.data();
    product.c             = c.data();
    product.lda = product.ldb = l;
    product.ldc               = m;
    std::vector<std::function<void()>> const load(
            {[&]() { other->apply_local({local}); }, [&]() { other->gemm({product}); }});
    auto wait = [&]() {
        char dummy;
        other->copy_to_host(&dummy, c.data(), 1);
    };

    struct Row
    {
        std::string label;
        std::vector<int> sizes;
        bool potrf;
        char const* merge;
    };
    /* sizes in a step of the band solver, a crystal with 16 k-points and 400 bands */
    std::vector<int> const mixture(
            small__ ? std::vector<int>({40, 30, 24, 17})
                    : std::vector<int>({792, 760, 728, 700, 640, 610, 560, 497, 430, 396, 396, 330, 260, 180, 90, 26}));
    int const num   = small__ ? 2 : 16;
    int const n1    = small__ ? 24 : 256;
    int const n2    = small__ ? 40 : 800;
    auto const name = [](std::string s__, int n__) { return s__ + " " + std::to_string(n__); };
    std::vector<Row> const rows({{name("potrf", n1), std::vector<int>(num, n1), true, "1"},
                                 {name("potrf", n2), std::vector<int>(num, n2), true, "1"},
                                 {name("eigen-solver", n1), std::vector<int>(num, n1), false, "1"},
                                 {name("eigen-solver", n2), std::vector<int>(num, n2), false, "1"},
                                 {"mixed sizes, not merged", mixture, false, "0"},
                                 {"mixed sizes, merged", mixture, false, "1"}});
    std::printf(
            "\nms per call with %i matrices alone and while another stack works on the device without a break; "
            "%%: speed of the other stack,\n100 - as if it had the device for itself; priority: the calls of this row "
            "are in a CUDA stream of high priority\n",
            num);
    std::printf("%-26s %9s %17s %17s | %9s %17s %17s\n", "", "alone", "potential", "products", "priority:", "potential",
                "products");
    /* calls of the other stack per ms without a second stack */
    std::array<double, 2> speed;
    for (int w = 0; w < 2; w++) {
        load[w]();
        wait();
        double t{1e10};
        for (int r = 0; r < repeat__; r++) {
            t = std::min(t, time_at_once({[&]() {
                             for (int i = 0; i < 4; i++) {
                                 load[w]();
                             }
                             wait();
                         }}));
        }
        speed[w] = 4 / t;
    }
    int64_t num_queries{0};
    double seconds_queries{0};
    for (auto const& row : rows) {
        size_t size{0};
        for (int n : row.sizes) {
            size += static_cast<size_t>(n) * n;
        }
        std::vector<complex_t> h(size, 0);
        size_t pos{0};
        for (int n : row.sizes) {
            for (int j = 0; j < n; j++) {
                for (int i = 0; i < j; i++) {
                    h[pos + i + size_t(n) * j] = complex_t(rnd(), rnd());
                }
                /* positive definite for potrf */
                h[pos + j + size_t(n) * j] = 2 * n;
            }
            pos += static_cast<size_t>(n) * n;
        }
        std::printf("%-26s", row.label.c_str());
        for (char const* priority : {"0", "1"}) {
            Environment env({{"SIRIUS_STACKED_PRIORITY", priority}, {"SIRIUS_STACKED_EIG_MERGE", row.merge}});
            auto b = make_backend(name__, 0.25);
            Device_array<complex_t> matrix(*b, size), work(*b, size);
            b->copy_to_device(matrix.data(), h.data(), size * sizeof(complex_t));
            auto call = [&]() {
                Copy_job copy;
                copy.m = copy.ld_src = copy.ld_dst = static_cast<int>(size);
                copy.src                           = matrix.data();
                copy.dst                           = work.data();
                copy.col                           = {0};
                b->copy({copy});
                char dummy;
                b->copy_to_host(&dummy, work.data(), 1);
                std::vector<Heevd_job> eig;
                std::vector<Potrf_job> chol;
                size_t p{0};
                for (int n : row.sizes) {
                    if (row.potrf) {
                        Potrf_job j;
                        j.n = j.lda = n;
                        j.a         = work.data() + p;
                        chol.push_back(j);
                    } else {
                        Heevd_job j;
                        j.n = j.lda = n;
                        j.a         = work.data() + p;
                        eig.push_back(j);
                    }
                    p += static_cast<size_t>(n) * n;
                }
                return time_at_once({[&]() { row.potrf ? b->potrf(chol) : b->heevd(eig); }});
            };
            /* tables and code of the library are loaded by the first call */
            call();
            for (int w = -1; w < 2; w++) {
                std::atomic<bool> stop{false};
                std::atomic<int> calls{0};
                std::thread thread;
                if (w >= 0) {
                    thread = std::thread([&]() {
                        while (!stop) {
                            for (int i = 0; i < 4; i++) {
                                load[w]();
                            }
                            wait();
                            calls += 4;
                        }
                    });
                    while (!calls) {
                        std::this_thread::yield();
                    }
                }
                int const before = calls;
                auto const start = std::chrono::steady_clock::now();
                double t{0};
                for (int r = 0; r < repeat__; r++) {
                    t += call() / repeat__;
                }
                /* a short call: the other stack is watched for longer, but then its speed says little */
                int const done  = calls - before;
                double const ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                stop            = true;
                if (thread.joinable()) {
                    thread.join();
                }
                if (w < 0) {
                    std::printf("%s %9.2f", priority[0] == '1' ? " |" : "", t);
                } else if (done >= 8) {
                    std::printf(" %11.2f %4.0f%%", t, 100 * done / ms / speed[w]);
                } else {
                    std::printf(" %11.2f    - ", t);
                }
            }
            auto const s = b->stats();
            num_queries += s.num_eig_queries;
            seconds_queries += s.seconds_eig_queries;
        }
        std::printf("\n");
    }
    std::printf("size of the work space of the eigen-solver: %lld questions to the library, %.3f ms each\n",
                static_cast<long long>(num_queries), 1e3 * seconds_queries / std::max<int64_t>(1, num_queries));
    std::fflush(stdout);
}

/// Time of one H application for a given box, all bands in one job.
static void
benchmark(Backend& b__, int n__, int nvec__)
{
    Sphere_data s({n__, n__, n__});
    int ngk = s.g.size();
    Pair<int> index(b__, s.index);
    Pair<double> v(b__, random_vector<double>(n__ * n__ * n__));
    Pair<double> ekin(b__, random_vector<double>(ngk));
    Pair<complex_t> psi(b__, random_vector<complex_t>(ngk * nvec__));
    Local_job j;
    j.box       = s.box;
    j.ngk       = ngk;
    j.nvec      = nvec__;
    j.box_index = index.d.data();
    j.ekin      = ekin.d.data();
    j.v[0]      = v.d.data();
    j.psi       = psi.d.data();
    j.ld_psi    = ngk;
    Pair<complex_t> hpsi(b__, psi.h);
    j.hpsi    = hpsi.d.data();
    j.ld_hpsi = ngk;
    double best{1e10};
    for (int i = 0; i < 5; i++) {
        auto t0 = std::chrono::steady_clock::now();
        b__.apply_local({j});
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::printf("box %3i^3, %6i plane-waves, %3i bands: %8.1f us per band\n", n__, ngk, nvec__, best * 1e6 / nvec__);
}

int
main(int argn, char** argv)
{
    cmd_args args(argn, argv,
                  {{"backend=", "(string) name of the backend: cpu, cuda or auto"},
                   {"benchmark", "measure apply_local for one job"},
                   {"bench", "measure job lists of crystals, by default with about 10 atoms"},
                   {"crystals=", "(int) number of crystals for --bench (default: 1, 8 and 32, as far as they fit)"},
                   {"kpoints=", "(int) number of k-points for --bench (default: 30)"},
                   {"bands=", "(int) number of bands for --bench (default: 60)"},
                   {"box=", "(int) side of the FFT box for --bench (default: 45)"},
                   {"repeat=", "(int) number of measurements for --bench (default: 5)"},
                   {"stress=", "(double) seconds of large stacks, each answer is compared with the first one"},
                   {"seed=", "(int) random numbers of --stress (default: 42)"},
                   {"matrix=", "(string) file of a matrix which has failed, see SIRIUS_STACKED_DUMP: solve it again"},
                   {"stack=", "(int) largest number of jobs in a stack of --stress (default: 1500)"},
                   {"scan", "compare the versions of the kernels for many sizes"},
                   {"scan_small", "the same with a few small sizes, to see that everything runs"},
                   {"no_tests", "skip the tests"}});
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    sirius::initialize(1);
    {
        auto backend = make_backend(args.value<std::string>("backend", "cpu"));
        std::printf("backend: %s\n", backend->name().c_str());
        if (!args.exist("no_tests")) {
            test_fft(*backend);
            test_fft_sizes(*backend);
            test_gemm(*backend);
            test_lapack(*backend);
            test_heevd_degenerate(*backend, "degenerate levels", {64, 61, 48}, 384, 1);
            test_heevd_degenerate(*backend, "large", {600, 520, 870}, 3, 29);
            test_heevd_mixed(*backend);
            test_heevd_host(*backend);
            test_projectors(*backend);
            test_residuals(*backend);
            test_independence(*backend);
            test_memory(*backend);
            test_many_spheres(*backend);
            test_chain_of_products(*backend);
            test_stacking(*backend);
            report("memory is returned", backend->stats().bytes_allocated, 0);
            auto s = backend->stats();
            std::printf("jobs: %lld, transforms: %lld, launches: %lld, waits: %lld\n", (long long)s.num_jobs,
                        (long long)s.num_fft, (long long)s.num_device_calls, (long long)s.num_waits);
        }
        if (args.exist("matrix")) {
            test_matrix(*backend, args.value<std::string>("matrix"), args.value<int>("stack", 1500));
            test_matrix_variants(backend->name(), args.value<std::string>("matrix"));
        }
        if (args.exist("stress")) {
            rng.seed(args.value<int>("seed", 42));
            stress(*backend, args.value<double>("stress"), args.value<int>("stack", 1500));
        }
        if (args.exist("bench")) {
            std::vector<int> crystals({1, 8, 32});
            if (args.exist("crystals")) {
                crystals = {args.value<int>("crystals")};
            }
            benchmark_copies(*backend, args.value<int>("repeat", 5));
            for (int c : crystals) {
                try {
                    benchmark_stacked(*backend, {c, args.value<int>("kpoints", 30), args.value<int>("bands", 60),
                                                 args.value<int>("repeat", 5), args.value<int>("box", 45)});
                } catch (std::bad_alloc const&) {
                    std::printf("%i crystals do not fit into the memory\n", c);
                }
            }
        }
        if (args.exist("benchmark")) {
            for (int n : {24, 32, 36, 45, 48, 60}) {
                for (int nvec : {1, 2, 4, 32}) {
                    benchmark(*backend, n, nvec);
                }
            }
        }
    }
    if (!args.exist("no_tests") && args.value<std::string>("backend", "cpu") == "cuda") {
        test_plane_kernels("cuda");
        test_products("cuda");
    }
    for (bool small : {true, false}) {
        if (args.exist(small ? "scan_small" : "scan")) {
#if defined(SIRIUS_STACKED_CUDA_STANDIN)
            std::printf("NOT A GPU: this is the CPU stand-in for CUDA, the timings mean nothing\n");
#endif
            auto const name = args.value<std::string>("backend", "cpu");
            int const n     = small ? 1 : std::min(3, args.value<int>("repeat", 3));
            scan_gemm(name, small, n);
            scan_fft(name, small, n);
            scan_heevd(name, small, n);
            scan_waiting(name, small, n);
        }
    }
    sirius::finalize(1);
    return num_failed ? 1 : 0;
}
