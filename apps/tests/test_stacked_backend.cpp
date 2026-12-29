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

#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include "sirius.hpp"
#include "stacked/backend.hpp"

using namespace sirius;
using namespace sirius::stacked;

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
    Sphere_data(std::array<int, 3> box__)
        : box(box__)
    {
        std::array<double, 3> k{rnd(-0.5, 0.5), rnd(-0.5, 0.5), rnd(-0.5, 0.5)};
        for (int i = -box[0] / 4; i <= box[0] / 4; i++) {
            for (int j = -box[1] / 4; j <= box[1] / 4; j++) {
                for (int l = -box[2] / 4; l <= box[2] / 4; l++) {
                    double r = std::pow((i + k[0]) / box[0], 2) + std::pow((j + k[1]) / box[1], 2) +
                               std::pow((l + k[2]) / box[2], 2);
                    if (r < 1.0 / 16) {
                        g.push_back({i, j, l});
                    }
                }
            }
        }
        std::shuffle(g.begin(), g.end(), rng);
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
    std::vector<std::array<int, 3>> sizes({{0, 3, 4}, {5, 0, 2}, {6, 4, 0}, {1, 1, 1}, {300, 40, 80}, {2000, 60, 120}});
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
        j.lda = (j.op_a == 'N' ? j.m : j.k) + irnd(1, 3);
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
    std::vector<int> sizes({5, 0, 1, 40, 17, 8, 90, 33, 2, 64});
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
    cmd_args args(argn, argv, {{"backend=", "(string) name of the backend"}, {"benchmark", "measure apply_local"}});
    sirius::initialize(1);
    {
        auto backend = make_backend(args.value<std::string>("backend", "cpu"));
        test_fft(*backend);
        test_gemm(*backend);
        test_lapack(*backend);
        test_residuals(*backend);
        report("memory is returned", backend->stats().bytes_allocated, 0);
        if (args.exist("benchmark")) {
            for (int n : {24, 32, 36, 45, 48, 60}) {
                for (int nvec : {1, 2, 4, 32}) {
                    benchmark(*backend, n, nvec);
                }
            }
        }
    }
    sirius::finalize(1);
    return num_failed ? 1 : 0;
}
