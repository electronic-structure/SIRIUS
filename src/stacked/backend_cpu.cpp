/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file backend_cpu.cpp
 *
 *  \brief CPU backend of the stacked engine.
 *
 *  Work is cut into tasks which are shared between OpenMP threads; each task runs serially. The way a job is cut does
 *  not depend on the number of threads or on the other jobs, so the results are reproducible to the last bit. BLAS and
 *  LAPACK are called inside of a parallel region and must be serial there (true for OpenMP builds of OpenBLAS and for
 *  MKL).
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <omp.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include "core/la/blas_lapack.h"
#include "stacked/backend.hpp"
#include "stacked/lane_fft.hpp"

namespace sirius::stacked {

namespace {

/// Uninitialized aligned buffer of a thread, grows on demand and is reused between calls.
class Scratch
{
  private:
    void* ptr_{nullptr};
    size_t size_{0};

  public:
    Scratch()               = default;
    Scratch(Scratch const&) = delete;
    Scratch&
    operator=(Scratch const&) = delete;
    ~Scratch()
    {
        std::free(ptr_);
    }
    template <typename T>
    T*
    get(size_t n__)
    {
        size_t bytes = (n__ * sizeof(T) / 4096 + 1) * 4096;
        if (bytes > size_) {
            std::free(ptr_);
            size_ = 0;
            ptr_  = std::aligned_alloc(4096, bytes);
            if (!ptr_) {
                throw std::bad_alloc();
            }
            size_ = bytes;
        }
        return static_cast<T*>(ptr_);
    }
};

/// Buffers of the FFT driver.
struct Fft_scratch
{
    std::array<Scratch, 2> planes;
    std::array<Scratch, 2> xy;
    std::array<Scratch, 2> line;
    Scratch columns;
    Scratch tmp;
    Scratch rho;
};

inline Fft_scratch&
fft_scratch()
{
    static thread_local Fft_scratch s;
    return s;
}

/// Decomposition of the G+k sphere of one job into z-columns.
struct Sphere
{
    int n0{0};
    int n1{0};
    int n2{0};
    int ngk{0};
    /* for each z-column its position in the xy-plane: x + n0 * y */
    std::vector<int> column_xy;
    /* G+k vectors of column i are elements offset[i], ..., offset[i + 1] - 1 of the next two arrays */
    std::vector<int> offset;
    std::vector<int> ig;
    std::vector<int> z;

    Sphere() = default;

    Sphere(std::array<int, 3> box__, int ngk__, int const* box_index__)
        : n0{box__[0]}
        , n1{box__[1]}
        , n2{box__[2]}
        , ngk{ngk__}
    {
        int nxy = n0 * n1;
        std::vector<int> count(nxy, 0);
        for (int ig = 0; ig < ngk__; ig++) {
            count[box_index__[ig] % nxy]++;
        }
        std::vector<int> column(nxy, -1);
        offset.push_back(0);
        for (int ixy = 0; ixy < nxy; ixy++) {
            if (count[ixy]) {
                column[ixy] = static_cast<int>(column_xy.size());
                column_xy.push_back(ixy);
                offset.push_back(offset.back() + count[ixy]);
            }
        }
        ig.resize(ngk__);
        z.resize(ngk__);
        auto pos = offset;
        for (int i = 0; i < ngk__; i++) {
            int k = pos[column[box_index__[i] % nxy]]++;
            ig[k] = i;
            z[k]  = box_index__[i] / nxy;
        }
    }

    int
    num_columns() const
    {
        return static_cast<int>(column_xy.size());
    }
};

/// A few bands, possibly from different k-points, which are transformed together.
/** Each SIMD lane holds one band. All lanes share the FFT box. */
class Lane_transform
{
  private:
    static const int max_lanes = 8;

    /* number of z-columns which are transformed one after another before they are written to planes */
    static const int block = 8;

    int n0_;
    int n1_;
    int n2_;
    Lane_fft const& fft0_;
    Lane_fft const& fft1_;
    Lane_fft const& fft2_;

    int num_lanes_{0};
    std::array<Sphere const*, max_lanes> sphere_;

    /* union of the z-columns of all lanes; x and y are positions in the compressed plane and in the full one */
    std::vector<int> column_x_;
    std::vector<int> column_y_;
    /* for each lane and each column in the union: index of the column of that lane or -1 */
    std::array<std::vector<int> const*, max_lanes> lane_column_;
    std::map<Sphere const*, std::vector<int>> sphere_column_;
    /* x-coordinates which hold at least one column */
    std::vector<int> x_;

    /* leading dimensions are not powers of two to avoid cache conflicts */
    size_t ld_plane_;
    size_t ld_y_;

    template <int VL>
    struct Buffers
    {
        std::array<Lane<VL>*, 2> planes{nullptr, nullptr};
        std::array<Lane<VL>*, 2> xy{nullptr, nullptr};
        std::array<Lane<VL>*, 2> line{nullptr, nullptr};
        Lane<VL>* columns{nullptr};
        Lane<VL>* tmp{nullptr};
    };

    template <int VL>
    Buffers<VL>
    get_buffers(int nspin__) const
    {
        auto& s = fft_scratch();
        Buffers<VL> b;
        for (int ispn = 0; ispn < nspin__; ispn++) {
            b.planes[ispn] = s.planes[ispn].get<Lane<VL>>(ld_plane_ * n2_);
            b.xy[ispn]     = s.xy[ispn].get<Lane<VL>>(ld_y_ * x_.size());
            b.line[ispn]   = s.line[ispn].get<Lane<VL>>(n0_);
        }
        b.columns = s.columns.get<Lane<VL>>(static_cast<size_t>(n2_) * block);
        b.tmp     = s.tmp.get<Lane<VL>>(std::max({n0_, n1_, n2_}));
        return b;
    }

    int
    num_columns() const
    {
        return static_cast<int>(column_x_.size());
    }

    /// psi(G) -> psi(x, y, z) for the columns.
    template <int VL>
    void
    columns_to_real(complex_t const* const* psi__, Buffers<VL> const& b__, int ispn__) const
    {
        auto c = b__.columns;
        for (int i0 = 0; i0 < num_columns(); i0 += block) {
            int nb = std::min(block, num_columns() - i0);
            std::memset(static_cast<void*>(c), 0, sizeof(Lane<VL>) * n2_ * nb);
            for (int l = 0; l < num_lanes_; l++) {
                auto& s  = *sphere_[l];
                auto psi = psi__[l];
                for (int i = 0; i < nb; i++) {
                    int j = (*lane_column_[l])[i0 + i];
                    if (j >= 0) {
                        for (int k = s.offset[j]; k < s.offset[j + 1]; k++) {
                            auto z                    = psi[s.ig[k]];
                            c[s.z[k] + n2_ * i].re[l] = z.real();
                            c[s.z[k] + n2_ * i].im[l] = z.imag();
                        }
                    }
                }
            }
            for (int i = 0; i < nb; i++) {
                fft2_.execute<1>(c + n2_ * i, b__.tmp);
            }
            for (int z = 0; z < n2_; z++) {
                auto out = b__.planes[ispn__] + i0 + ld_plane_ * z;
                for (int i = 0; i < nb; i++) {
                    out[i] = c[z + n2_ * i];
                }
            }
        }
    }

    /// Inverse of the previous step; f(l, ig, z) receives the unscaled result.
    template <int VL, typename F>
    void
    columns_to_reciprocal(Buffers<VL> const& b__, int ispn__, F&& f__) const
    {
        auto c = b__.columns;
        for (int i0 = 0; i0 < num_columns(); i0 += block) {
            int nb = std::min(block, num_columns() - i0);
            for (int z = 0; z < n2_; z++) {
                auto in = b__.planes[ispn__] + i0 + ld_plane_ * z;
                for (int i = 0; i < nb; i++) {
                    c[z + n2_ * i] = in[i];
                }
            }
            for (int i = 0; i < nb; i++) {
                fft2_.execute<-1>(c + n2_ * i, b__.tmp);
            }
            for (int l = 0; l < num_lanes_; l++) {
                auto& s = *sphere_[l];
                for (int i = 0; i < nb; i++) {
                    int j = (*lane_column_[l])[i0 + i];
                    if (j >= 0) {
                        for (int k = s.offset[j]; k < s.offset[j + 1]; k++) {
                            auto& v = c[s.z[k] + n2_ * i];
                            f__(l, s.ig[k], complex_t(v.re[l], v.im[l]));
                        }
                    }
                }
            }
        }
    }

    /// Transform y-coordinate of a plane.
    template <int VL>
    void
    plane_to_real(Buffers<VL> const& b__, int ispn__, int z__) const
    {
        auto xy = b__.xy[ispn__];
        std::memset(static_cast<void*>(xy), 0, sizeof(Lane<VL>) * ld_y_ * x_.size());
        auto in = b__.planes[ispn__] + ld_plane_ * z__;
        for (int i = 0; i < num_columns(); i++) {
            xy[column_y_[i] + ld_y_ * column_x_[i]] = in[i];
        }
        for (int ix = 0; ix < static_cast<int>(x_.size()); ix++) {
            fft1_.execute<1>(xy + ld_y_ * ix, b__.tmp);
        }
    }

    template <int VL>
    void
    plane_to_reciprocal(Buffers<VL> const& b__, int ispn__, int z__) const
    {
        auto xy = b__.xy[ispn__];
        for (int ix = 0; ix < static_cast<int>(x_.size()); ix++) {
            fft1_.execute<-1>(xy + ld_y_ * ix, b__.tmp);
        }
        auto out = b__.planes[ispn__] + ld_plane_ * z__;
        for (int i = 0; i < num_columns(); i++) {
            out[i] = xy[column_y_[i] + ld_y_ * column_x_[i]];
        }
    }

    /// Transform x-coordinate of a line.
    template <int VL>
    void
    line_to_real(Buffers<VL> const& b__, int ispn__, int y__) const
    {
        auto x  = b__.line[ispn__];
        auto xy = b__.xy[ispn__] + y__;
        std::memset(static_cast<void*>(x), 0, sizeof(Lane<VL>) * n0_);
        for (int ix = 0; ix < static_cast<int>(x_.size()); ix++) {
            x[x_[ix]] = xy[ld_y_ * ix];
        }
        fft0_.execute<1>(x, b__.tmp);
    }

    template <int VL>
    void
    line_to_reciprocal(Buffers<VL> const& b__, int ispn__, int y__) const
    {
        auto x  = b__.line[ispn__];
        auto xy = b__.xy[ispn__] + y__;
        fft0_.execute<-1>(x, b__.tmp);
        for (int ix = 0; ix < static_cast<int>(x_.size()); ix++) {
            xy[ld_y_ * ix] = x[x_[ix]];
        }
    }

  public:
    Lane_transform(Lane_fft const& fft0__, Lane_fft const& fft1__, Lane_fft const& fft2__,
                   std::vector<Sphere const*> const& lanes__)
        : n0_{fft0__.size()}
        , n1_{fft1__.size()}
        , n2_{fft2__.size()}
        , fft0_{fft0__}
        , fft1_{fft1__}
        , fft2_{fft2__}
        , num_lanes_{static_cast<int>(lanes__.size())}
    {
        for (auto s : lanes__) {
            sphere_column_[s];
        }
        std::vector<int> column(n0_ * n1_, -1);
        for (auto& e : sphere_column_) {
            for (int ixy : e.first->column_xy) {
                column[ixy] = 0;
            }
        }
        std::vector<int> ix(n0_, -1);
        for (int ixy = 0; ixy < n0_ * n1_; ixy++) {
            if (column[ixy] == 0) {
                ix[ixy % n0_] = 0;
            }
        }
        for (int x = 0; x < n0_; x++) {
            if (ix[x] == 0) {
                ix[x] = static_cast<int>(x_.size());
                x_.push_back(x);
            }
        }
        for (int ixy = 0; ixy < n0_ * n1_; ixy++) {
            if (column[ixy] == 0) {
                column[ixy] = num_columns();
                column_x_.push_back(ix[ixy % n0_]);
                column_y_.push_back(ixy / n0_);
            }
        }
        for (auto& e : sphere_column_) {
            e.second = std::vector<int>(num_columns(), -1);
            for (int i = 0; i < e.first->num_columns(); i++) {
                e.second[column[e.first->column_xy[i]]] = i;
            }
        }
        for (int l = 0; l < num_lanes_; l++) {
            sphere_[l]      = lanes__[l];
            lane_column_[l] = &sphere_column_[lanes__[l]];
        }
        ld_plane_ = num_columns() + 3;
        ld_y_     = n1_ + 1;
    }

    /// Apply the potential; psi and hpsi are given for each lane and spin.
    template <int VL>
    void
    apply_local(int nspin__, std::array<double const*, 4> v__, complex_t const* const* psi__, complex_t* const* hpsi__,
                double const* const* ekin__) const
    {
        auto b = get_buffers<VL>(nspin__);
        for (int s = 0; s < nspin__; s++) {
            columns_to_real<VL>(psi__ + s * max_lanes, b, s);
        }
        for (int z = 0; z < n2_; z++) {
            for (int s = 0; s < nspin__; s++) {
                plane_to_real<VL>(b, s, z);
            }
            for (int y = 0; y < n1_; y++) {
                size_t ir = static_cast<size_t>(n0_) * (y + static_cast<size_t>(n1_) * z);
                for (int s = 0; s < nspin__; s++) {
                    line_to_real<VL>(b, s, y);
                }
                if (nspin__ == 1) {
                    auto v = v__[0] + ir;
                    auto f = b.line[0];
                    for (int x = 0; x < n0_; x++) {
                        f[x].re *= v[x];
                        f[x].im *= v[x];
                    }
                } else {
                    auto u = b.line[0];
                    auto d = b.line[1];
                    for (int x = 0; x < n0_; x++) {
                        auto vu = v__[0][ir + x];
                        auto vd = v__[1][ir + x];
                        auto bx = v__[2][ir + x];
                        auto by = v__[3][ir + x];
                        /* H_ud = Bx - i By, H_du = Bx + i By */
                        Lane<VL> hu = {u[x].re * vu + (d[x].re * bx + d[x].im * by),
                                       u[x].im * vu + (d[x].im * bx - d[x].re * by)};
                        Lane<VL> hd = {d[x].re * vd + (u[x].re * bx - u[x].im * by),
                                       d[x].im * vd + (u[x].im * bx + u[x].re * by)};
                        u[x]        = hu;
                        d[x]        = hd;
                    }
                }
                for (int s = 0; s < nspin__; s++) {
                    line_to_reciprocal<VL>(b, s, y);
                }
            }
            for (int s = 0; s < nspin__; s++) {
                plane_to_reciprocal<VL>(b, s, z);
            }
        }
        double scale = 1.0 / n0_ / n1_ / n2_;
        for (int s = 0; s < nspin__; s++) {
            auto psi  = psi__ + s * max_lanes;
            auto hpsi = hpsi__ + s * max_lanes;
            columns_to_reciprocal<VL>(
                    b, s, [&](int l, int ig, complex_t z) { hpsi[l][ig] = ekin__[l][ig] * psi[l][ig] + scale * z; });
        }
    }

    /// Add to the density; rho has nspin * nspin components of the size of the box.
    template <int VL>
    void
    add_density(int nspin__, complex_t const* const* psi__, double const* weight__, double* rho__) const
    {
        auto b    = get_buffers<VL>(nspin__);
        size_t nr = static_cast<size_t>(n0_) * n1_ * n2_;
        Lane<VL> w;
        for (int l = 0; l < VL; l++) {
            w.re[l] = weight__[l];
        }
        auto sum = [](typename Lane<VL>::vector_t const& v) {
            double s{0};
            for (int l = 0; l < VL; l++) {
                s += v[l];
            }
            return s;
        };
        for (int s = 0; s < nspin__; s++) {
            columns_to_real<VL>(psi__ + s * max_lanes, b, s);
        }
        for (int z = 0; z < n2_; z++) {
            for (int s = 0; s < nspin__; s++) {
                plane_to_real<VL>(b, s, z);
            }
            for (int y = 0; y < n1_; y++) {
                auto rho = rho__ + static_cast<size_t>(n0_) * (y + static_cast<size_t>(n1_) * z);
                for (int s = 0; s < nspin__; s++) {
                    line_to_real<VL>(b, s, y);
                    auto f = b.line[s];
                    for (int x = 0; x < n0_; x++) {
                        rho[x + nr * s] += sum((f[x].re * f[x].re + f[x].im * f[x].im) * w.re);
                    }
                }
                if (nspin__ == 2) {
                    auto u = b.line[0];
                    auto d = b.line[1];
                    for (int x = 0; x < n0_; x++) {
                        rho[x + nr * 2] += 2 * sum((u[x].re * d[x].re + u[x].im * d[x].im) * w.re);
                        rho[x + nr * 3] -= 2 * sum((u[x].im * d[x].re - u[x].re * d[x].im) * w.re);
                    }
                }
            }
        }
    }

    static int
    lane_capacity()
    {
        return max_lanes;
    }
};

/// Run independent tasks, the most expensive first.
template <typename F>
void
run_tasks(std::vector<double> const& cost__, F&& f__)
{
    int n = static_cast<int>(cost__.size());
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cost__[a] > cost__[b]; });
    std::exception_ptr error;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < n; i++) {
        try {
            f__(order[i]);
        } catch (...) {
            #pragma omp critical(sirius_stacked_backend_cpu)
            error = std::current_exception();
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

/// Cut n elements into parts of similar size; the number of parts depends only on the cost of the job.
inline std::vector<std::pair<int, int>>
split_range(int n__, double flops__, int min_size__)
{
    const double flops_per_task{2e8};
    int np = std::max(1, std::min(static_cast<int>(flops__ / flops_per_task), n__ / min_size__));
    std::vector<std::pair<int, int>> result;
    int size = (n__ + np - 1) / np;
    /* keep whole blocks of eight */
    size = (size + 7) / 8 * 8;
    for (int i = 0; i < n__; i += size) {
        result.emplace_back(i, std::min(size, n__ - i));
    }
    return result;
}

class Backend_cpu : public Backend
{
  private:
    std::mutex mutex_;
    std::unordered_map<void*, size_t> blocks_;
    std::map<int, std::unique_ptr<Lane_fft>> fft_;
    Backend_stats stats_;

    Lane_fft const&
    get_fft(int n__)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& p = fft_[n__];
        if (!p) {
            p = std::make_unique<Lane_fft>(n__);
        }
        return *p;
    }

    void
    count(size_t num_jobs__, size_t num_calls__, size_t num_fft__ = 0)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.num_jobs += num_jobs__;
        stats_.num_device_calls += num_calls__;
        stats_.num_fft += num_fft__;
        if (num_fft__) {
            stats_.num_fft_calls += num_calls__;
        }
    }

    /// A band of a job.
    struct Band
    {
        int job;
        int band;
    };

    /// Bands which are transformed together.
    struct Fft_task
    {
        std::vector<Band> lanes;
        /* index of the density target and number of this task in the list of tasks of this target */
        int target{0};
        int order{0};
    };

    /// Pack the bands of the jobs with the same key into SIMD lanes.
    template <typename Job, typename F>
    static std::vector<Fft_task>
    make_tasks(std::vector<Job> const& jobs__, F&& key__)
    {
        std::map<decltype(key__(jobs__[0])), int> index;
        std::vector<std::vector<Band>> bands;
        for (int i = 0; i < static_cast<int>(jobs__.size()); i++) {
            if (jobs__[i].nvec > 0 && jobs__[i].ngk > 0) {
                auto it = index.emplace(key__(jobs__[i]), static_cast<int>(bands.size()));
                if (it.second) {
                    bands.emplace_back();
                }
                for (int j = 0; j < jobs__[i].nvec; j++) {
                    bands[it.first->second].push_back({i, j});
                }
            }
        }
        std::vector<Fft_task> tasks;
        int nl = Lane_transform::lane_capacity();
        for (int t = 0; t < static_cast<int>(bands.size()); t++) {
            for (int i = 0; i < static_cast<int>(bands[t].size()); i += nl) {
                Fft_task task;
                task.target = t;
                task.order  = i / nl;
                auto begin  = bands[t].begin() + i;
                task.lanes.assign(begin, begin + std::min<int>(nl, bands[t].size() - i));
                tasks.push_back(std::move(task));
            }
        }
        return tasks;
    }

    template <typename Job>
    static std::vector<Sphere>
    make_spheres(std::vector<Job> const& jobs__)
    {
        std::vector<Sphere> spheres(jobs__.size());
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < static_cast<int>(jobs__.size()); i++) {
            if (jobs__[i].nvec > 0 && jobs__[i].ngk > 0) {
                spheres[i] = Sphere(jobs__[i].box, jobs__[i].ngk, jobs__[i].box_index);
            }
        }
        return spheres;
    }

    template <typename Job>
    std::vector<std::array<Lane_fft const*, 3>>
    make_ffts(std::vector<Job> const& jobs__)
    {
        std::vector<std::array<Lane_fft const*, 3>> result(jobs__.size());
        for (size_t i = 0; i < jobs__.size(); i++) {
            for (int x : {0, 1, 2}) {
                result[i][x] = &get_fft(jobs__[i].box[x]);
            }
        }
        return result;
    }

    template <typename Job>
    static double
    fft_cost(std::vector<Job> const& jobs__, Fft_task const& task__)
    {
        auto& job  = jobs__[task__.lanes[0].job];
        double box = static_cast<double>(job.box[0]) * job.box[1] * job.box[2];
        return box * std::log(box) * job.nspin * task__.lanes.size();
    }

  public:
    ~Backend_cpu()
    {
        for (auto& e : blocks_) {
            std::free(e.first);
        }
    }

    std::string
    name() const override
    {
        return "cpu";
    }

    void*
    allocate(size_t bytes__) override
    {
        if (bytes__ == 0) {
            return nullptr;
        }
        /* large blocks use large pages: fewer page faults and TLB misses */
        const size_t large{size_t(1) << 21};
        size_t align = (bytes__ >= 2 * large) ? large : 64;
        size_t size  = (bytes__ + align - 1) / align * align;
        /* Linux gives out more memory than it has */
        if (size > 32 * large && size > this->available()) {
            throw std::bad_alloc();
        }
        auto ptr = std::aligned_alloc(align, size);
        if (!ptr) {
            throw std::bad_alloc();
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (align == large) {
            madvise(ptr, size, MADV_HUGEPAGE);
        }
#endif
        std::lock_guard<std::mutex> lock(mutex_);
        blocks_[ptr] = size;
        stats_.bytes_allocated += size;
        stats_.bytes_peak = std::max(stats_.bytes_peak, stats_.bytes_allocated);
        return ptr;
    }

    void
    deallocate(void* ptr__) noexcept override
    {
        if (!ptr__) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = blocks_.find(ptr__);
            if (it == blocks_.end()) {
                return;
            }
            stats_.bytes_allocated -= it->second;
            blocks_.erase(it);
        }
        std::free(ptr__);
    }

    size_t
    available() const override
    {
        std::ifstream f("/proc/meminfo");
        std::string key, unit;
        size_t value;
        while (f >> key >> value >> unit) {
            if (key == "MemAvailable:") {
                return value * 1024;
            }
        }
        return static_cast<size_t>(sysconf(_SC_PHYS_PAGES)) * sysconf(_SC_PAGE_SIZE) / 2;
    }

    void
    copy_to_device(void* dst__, void const* src__, size_t bytes__) override
    {
        if (bytes__) {
            std::memcpy(dst__, src__, bytes__);
        }
    }

    void
    copy_to_host(void* dst__, void const* src__, size_t bytes__) override
    {
        if (bytes__) {
            std::memcpy(dst__, src__, bytes__);
        }
    }

    void
    zero(void* ptr__, size_t bytes__) override
    {
        if (bytes__) {
            std::memset(ptr__, 0, bytes__);
        }
    }

    void
    apply_local(std::vector<Local_job> const& jobs__) override
    {
        auto tasks   = make_tasks(jobs__, [](Local_job const& j) { return std::make_tuple(j.box, j.nspin, j.v); });
        auto spheres = make_spheres(jobs__);
        auto ffts    = make_ffts(jobs__);
        std::vector<double> cost;
        for (auto& t : tasks) {
            cost.push_back(fft_cost(jobs__, t));
        }
        run_tasks(cost, [&](int it) {
            auto& t       = tasks[it];
            auto& first   = jobs__[t.lanes[0].job];
            const int max = Lane_transform::lane_capacity();
            std::vector<complex_t const*> psi(max * first.nspin);
            std::vector<complex_t*> hpsi(max * first.nspin);
            std::vector<double const*> ekin(max);
            std::vector<Sphere const*> lanes;
            for (int l = 0; l < static_cast<int>(t.lanes.size()); l++) {
                auto& job = jobs__[t.lanes[l].job];
                lanes.push_back(&spheres[t.lanes[l].job]);
                ekin[l] = job.ekin;
                for (int s = 0; s < job.nspin; s++) {
                    psi[l + max * s]  = job.psi + static_cast<size_t>(job.ld_psi) * t.lanes[l].band + job.ngk * s;
                    hpsi[l + max * s] = job.hpsi + static_cast<size_t>(job.ld_hpsi) * t.lanes[l].band + job.ngk * s;
                }
            }
            auto& f = ffts[t.lanes[0].job];
            Lane_transform tr(*f[0], *f[1], *f[2], lanes);
            if (lanes.size() > 4) {
                tr.apply_local<8>(first.nspin, first.v, psi.data(), hpsi.data(), ekin.data());
            } else if (lanes.size() > 2) {
                tr.apply_local<4>(first.nspin, first.v, psi.data(), hpsi.data(), ekin.data());
            } else {
                tr.apply_local<2>(first.nspin, first.v, psi.data(), hpsi.data(), ekin.data());
            }
        });
        size_t nfft{0};
        for (auto& j : jobs__) {
            nfft += 2 * j.nvec * j.nspin;
        }
        count(jobs__.size(), tasks.size(), nfft);
    }

    void
    add_density(std::vector<Density_job> const& jobs__) override
    {
        auto tasks   = make_tasks(jobs__, [](Density_job const& j) { return j.rho[0]; });
        auto spheres = make_spheres(jobs__);
        auto ffts    = make_ffts(jobs__);
        /* contributions to the same density are added one after another in a fixed order */
        std::vector<std::atomic<int>> turn(tasks.empty() ? 0 : tasks.back().target + 1);
        for (auto& e : turn) {
            e = 0;
        }
        std::atomic<bool> failed{false};
        auto run_task = [&](Fft_task const& t) {
            auto& first   = jobs__[t.lanes[0].job];
            const int max = Lane_transform::lane_capacity();
            std::vector<complex_t const*> psi(max * first.nspin);
            std::vector<double> weight(max, 0.0);
            std::vector<Sphere const*> lanes;
            for (int l = 0; l < static_cast<int>(t.lanes.size()); l++) {
                auto& job = jobs__[t.lanes[l].job];
                lanes.push_back(&spheres[t.lanes[l].job]);
                weight[l] = job.weight[t.lanes[l].band];
                for (int s = 0; s < job.nspin; s++) {
                    psi[l + max * s] = job.psi + static_cast<size_t>(job.ld_psi) * t.lanes[l].band + job.ngk * s;
                }
            }
            size_t nr = static_cast<size_t>(first.box[0]) * first.box[1] * first.box[2];
            int nc    = first.nspin * first.nspin;
            auto rho  = fft_scratch().rho.get<double>(nr * nc);
            std::memset(rho, 0, nr * nc * sizeof(double));
            auto& f = ffts[t.lanes[0].job];
            Lane_transform tr(*f[0], *f[1], *f[2], lanes);
            /* the order of summation over bands depends on the number of lanes, but not on the other targets */
            tr.add_density<8>(first.nspin, psi.data(), weight.data(), rho);

            /* tasks are given to threads in ascending order, so the previous one is finished or in work */
            while (turn[t.target].load(std::memory_order_acquire) != t.order) {
                if (failed) {
                    return;
                }
                std::this_thread::yield();
            }
            for (int c = 0; c < nc; c++) {
                auto out = first.rho[c];
                auto in  = rho + nr * c;
                for (size_t ir = 0; ir < nr; ir++) {
                    out[ir] += in[ir];
                }
            }
            turn[t.target].store(t.order + 1, std::memory_order_release);
        };
        std::exception_ptr error;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int it = 0; it < static_cast<int>(tasks.size()); it++) {
            try {
                run_task(tasks[it]);
            } catch (...) {
                #pragma omp critical(sirius_stacked_backend_cpu)
                error  = std::current_exception();
                failed = true;
            }
        }
        if (error) {
            std::rethrow_exception(error);
        }
        size_t nfft{0};
        for (auto& j : jobs__) {
            nfft += j.nvec * j.nspin;
        }
        count(jobs__.size(), tasks.size(), nfft);
    }

    void
    gemm(std::vector<Gemm_job> const& jobs__) override
    {
        struct Task
        {
            int job;
            int begin;
            int size;
        };
        std::vector<Task> tasks;
        std::vector<double> cost;
        for (int i = 0; i < static_cast<int>(jobs__.size()); i++) {
            auto& j = jobs__[i];
            if (j.m <= 0 || j.n <= 0) {
                continue;
            }
            double flops = 8.0 * j.m * j.n * std::max(j.k, 1);
            for (auto& r : split_range(j.n, flops, 16)) {
                tasks.push_back({i, r.first, r.second});
                cost.push_back(flops * r.second / j.n);
            }
        }
        run_tasks(cost, [&](int it) {
            auto& t    = tasks[it];
            auto& j    = jobs__[t.job];
            ftn_int m  = j.m;
            ftn_int n  = t.size;
            ftn_int k  = j.k;
            auto b     = j.b;
            auto c     = j.c + static_cast<size_t>(j.ldc) * t.begin;
            auto alpha = j.alpha;
            auto beta  = j.beta;
            if (k <= 0) {
                for (int i = 0; i < n; i++) {
                    for (int l = 0; l < m; l++) {
                        auto& z = c[l + static_cast<size_t>(j.ldc) * i];
                        z       = (beta == complex_t(0, 0)) ? complex_t(0, 0) : beta * z;
                    }
                }
                return;
            }
            b += (j.op_b == 'N') ? static_cast<size_t>(j.ldb) * t.begin : t.begin;
            ftn_int lda = j.lda;
            ftn_int ldb = j.ldb;
            ftn_int ldc = j.ldc;
            FORTRAN(zgemm)
            (&j.op_a, &j.op_b, &m, &n, &k, &alpha, const_cast<complex_t*>(j.a), &lda, const_cast<complex_t*>(b), &ldb,
             &beta, c, &ldc, (ftn_len)1, (ftn_len)1);
        });
        count(jobs__.size(), tasks.size());
    }

    void
    potrf(std::vector<Potrf_job>& jobs__) override
    {
        std::vector<double> cost;
        for (auto& j : jobs__) {
            cost.push_back(std::pow(static_cast<double>(j.n), 3));
        }
        run_tasks(cost, [&](int i) {
            auto& j = jobs__[i];
            j.info  = 0;
            if (j.n <= 0) {
                return;
            }
            ftn_int n   = j.n;
            ftn_int lda = j.lda;
            ftn_int info{0};
            FORTRAN(zpotrf)("U", &n, j.a, &lda, &info, (ftn_len)1);
            j.info = info;
            /* NaNs can pass the test for a positive pivot */
            for (int l = 0; j.info == 0 && l < j.n; l++) {
                auto d = j.a[l + static_cast<size_t>(j.lda) * l].real();
                if (!(std::isfinite(d) && d > 0)) {
                    j.info = l + 1;
                }
            }
        });
        count(jobs__.size(), jobs__.size());
    }

    void
    trsm(std::vector<Trsm_job> const& jobs__) override
    {
        struct Task
        {
            int job;
            int begin;
            int size;
        };
        std::vector<Task> tasks;
        std::vector<double> cost;
        for (int i = 0; i < static_cast<int>(jobs__.size()); i++) {
            auto& j = jobs__[i];
            if (j.m <= 0 || j.n <= 0) {
                continue;
            }
            double flops = 4.0 * j.m * j.n * j.n;
            for (auto& r : split_range(j.m, flops, 256)) {
                tasks.push_back({i, r.first, r.second});
                cost.push_back(flops * r.second / j.m);
            }
        }
        run_tasks(cost, [&](int it) {
            auto& t     = tasks[it];
            auto& j     = jobs__[t.job];
            ftn_int m   = t.size;
            ftn_int n   = j.n;
            ftn_int ldu = j.ldu;
            ftn_int ldb = j.ldb;
            complex_t one{1, 0};
            FORTRAN(ztrsm)
            ("R", "U", "N", "N", &m, &n, &one, const_cast<complex_t*>(j.u), &ldu, j.b + t.begin, &ldb, (ftn_len)1,
             (ftn_len)1, (ftn_len)1, (ftn_len)1);
        });
        count(jobs__.size(), tasks.size());
    }

    void
    heevd(std::vector<Heevd_job>& jobs__) override
    {
        std::vector<double> cost;
        for (auto& j : jobs__) {
            cost.push_back(std::pow(static_cast<double>(j.n), 3));
        }
        run_tasks(cost, [&](int i) {
            auto& j = jobs__[i];
            j.info  = 0;
            j.message.clear();
            j.eval.assign(std::max(j.n, 0), 0.0);
            if (j.n <= 0) {
                return;
            }
            /* LAPACK can hang on NaNs */
            double sum{0};
            for (int c = 0; c < j.n; c++) {
                for (int r = 0; r <= c; r++) {
                    auto z = j.a[r + static_cast<size_t>(j.lda) * c];
                    sum += std::abs(z.real()) + std::abs(z.imag());
                }
            }
            if (!std::isfinite(sum)) {
                j.info    = -1;
                j.message = "the matrix contains infinite numbers or NaNs, n = " + std::to_string(j.n);
                return;
            }
            ftn_int n   = j.n;
            ftn_int lda = j.lda;
            ftn_int info{0};
            ftn_int lwork{-1};
            ftn_int lrwork{-1};
            ftn_int liwork{-1};
            complex_t work_size;
            double rwork_size;
            ftn_int iwork_size;
            FORTRAN(zheevd)
            ("V", "U", &n, j.a, &lda, j.eval.data(), &work_size, &lwork, &rwork_size, &lrwork, &iwork_size, &liwork,
             &info, (ftn_len)1, (ftn_len)1);
            lwork  = static_cast<ftn_int>(work_size.real()) + 1;
            lrwork = static_cast<ftn_int>(rwork_size) + 1;
            liwork = iwork_size;
            std::vector<complex_t> work(lwork);
            std::vector<double> rwork(lrwork);
            std::vector<ftn_int> iwork(liwork);
            FORTRAN(zheevd)
            ("V", "U", &n, j.a, &lda, j.eval.data(), work.data(), &lwork, rwork.data(), &lrwork, iwork.data(), &liwork,
             &info, (ftn_len)1, (ftn_len)1);
            j.info = info;
            if (info) {
                j.message = "zheevd, n = " + std::to_string(j.n) + ": info " + std::to_string(info);
            }
        });
        count(jobs__.size(), jobs__.size());
    }

    void
    residuals(std::vector<Residual_job>& jobs__) override
    {
        struct Task
        {
            int job;
            int begin;
            int size;
        };
        std::vector<Task> tasks;
        std::vector<double> cost;
        for (int i = 0; i < static_cast<int>(jobs__.size()); i++) {
            jobs__[i].norm.assign(jobs__[i].n, 0.0);
            for (int j = 0; j < jobs__[i].n; j += 16) {
                tasks.push_back({i, j, std::min(16, jobs__[i].n - j)});
                cost.push_back(static_cast<double>(jobs__[i].m) * tasks.back().size);
            }
        }
        run_tasks(cost, [&](int it) {
            auto& t = tasks[it];
            auto& j = jobs__[t.job];
            for (int i = t.begin; i < t.begin + t.size; i++) {
                /* arrays of real numbers are easier for the compiler */
                auto h = reinterpret_cast<double const*>(j.hpsi + static_cast<size_t>(j.ld_hpsi) * i);
                auto s = reinterpret_cast<double const*>(j.spsi + static_cast<size_t>(j.ld_spsi) * i);
                auto r = reinterpret_cast<double*>(j.res + static_cast<size_t>(j.ld_res) * i);
                auto e = j.eval[i];
                double sum0{0};
                double sum1{0};
                #pragma omp simd reduction(+ : sum0, sum1)
                for (int k = 0; k < j.m; k++) {
                    double x  = j.h_diag[k] - j.o_diag[k] * e;
                    double p  = 1.0 / (0.5 * (1 + x + std::sqrt(1 + (x - 1) * (x - 1))));
                    double re = h[2 * k] - e * s[2 * k];
                    double im = h[2 * k + 1] - e * s[2 * k + 1];
                    sum0 += re * re + im * im;
                    re *= p;
                    im *= p;
                    sum1 += re * re + im * im;
                    r[2 * k]     = re;
                    r[2 * k + 1] = im;
                }
                j.norm[i]    = std::sqrt(sum0);
                double scale = (sum1 > 0) ? 1.0 / std::sqrt(sum1) : 0.0;
                #pragma omp simd
                for (int k = 0; k < 2 * j.m; k++) {
                    r[k] *= scale;
                }
            }
        });
        count(jobs__.size(), tasks.size());
    }

    void
    copy(std::vector<Copy_job> const& jobs__) override
    {
        std::vector<double> cost;
        for (auto& j : jobs__) {
            cost.push_back(static_cast<double>(j.m) * j.col.size());
        }
        run_tasks(cost, [&](int i) {
            auto& j = jobs__[i];
            for (size_t c = 0; c < j.col.size() && j.m > 0; c++) {
                std::memcpy(j.dst + j.ld_dst * c, j.src + static_cast<size_t>(j.ld_src) * j.col[c],
                            j.m * sizeof(complex_t));
            }
        });
        count(jobs__.size(), jobs__.size());
    }

    void
    make_projectors(std::vector<Projector_job> const& jobs__) override
    {
        std::vector<double> cost;
        for (auto& j : jobs__) {
            cost.push_back(static_cast<double>(j.m) * j.col.size());
        }
        run_tasks(cost, [&](int i) {
            auto& j = jobs__[i];
            for (size_t c = 0; c < j.col.size(); c++) {
                auto src   = j.src + static_cast<size_t>(j.m) * j.col[c];
                auto phase = j.phase + static_cast<size_t>(j.m) * j.phase_col[c];
                auto dst   = j.dst + static_cast<size_t>(j.m) * c;
                for (int l = 0; l < j.m; l++) {
                    dst[l] = src[l] * phase[l];
                }
            }
        });
        count(jobs__.size(), jobs__.size());
    }

    Backend_stats
    stats() const override
    {
        std::lock_guard<std::mutex> lock(const_cast<std::mutex&>(mutex_));
        return stats_;
    }

    void
    reset_stats() override
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto s                 = stats_;
        stats_                 = Backend_stats();
        stats_.bytes_allocated = s.bytes_allocated;
        stats_.bytes_peak      = s.bytes_allocated;
    }
};

} // namespace

std::unique_ptr<Backend>
make_backend_cpu()
{
    return std::make_unique<Backend_cpu>();
}

} // namespace sirius::stacked
