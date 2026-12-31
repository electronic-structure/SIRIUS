/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file backend_cuda.cu
 *
 *  \brief CUDA implementation of the batched kernels of the stacked engine.
 *
 *  All work goes through one stream. Calls only queue work; the host waits when it needs numbers (potrf, heevd,
 *  residuals, copy_to_host). Because everything runs in the order of the stream, the work space can be reused by the
 *  next call at once and released memory can be given out again while the device is still busy.
 */

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <sstream>
#include <tuple>
#include <typeinfo>
#include <unordered_map>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <cusolverDn.h>

#include "stacked/backend_cuda.hpp"
#include "stacked/failed_matrix.hpp"
#include "stacked/gpu/dense.hpp"
#include "stacked/gpu/fft.hpp"
#include "stacked/gpu/fft_plane.hpp"
#include "stacked/gpu/memory.hpp"
#include "stacked/gpu/tensor.hpp"

namespace sirius::stacked {

using namespace gpu;

namespace {

void
check_status(cudaError_t err__, char const* what__)
{
    if (err__ != cudaSuccess) {
        throw std::runtime_error(std::string("stacked engine: ") + what__ + " failed: " + cudaGetErrorString(err__));
    }
}

/// cuBLAS, cuFFT and cuSOLVER: zero is success for all of them.
template <typename T>
void
check_library(T err__, char const* what__)
{
    if (static_cast<int>(err__) != 0) {
        throw std::runtime_error(std::string("stacked engine: ") + what__ + " failed with code " +
                                 std::to_string(static_cast<int>(err__)));
    }
}

#define CALL_CUDA(func__, args__) check_status(func__ args__, #func__)
#define CALL_LIB(func__, args__) check_library(func__ args__, #func__)

size_t
env_megabytes(char const* name__, size_t default__)
{
    char const* str = std::getenv(name__);
    if (str && std::atoll(str) > 0) {
        return static_cast<size_t>(std::atoll(str)) << 20;
    }
    return default__;
}

double
env_number(char const* name__, double default__)
{
    char const* str = std::getenv(name__);
    return str && *str ? std::atof(str) : default__;
}

/// Read a choice from the environment; the first option is the default.
int
env_choice(char const* name__, std::vector<std::string> const& options__)
{
    char const* str = std::getenv(name__);
    if (!str || !*str) {
        return 0;
    }
    for (size_t i = 0; i < options__.size(); i++) {
        if (options__[i] == str) {
            return static_cast<int>(i);
        }
    }
    throw std::runtime_error(std::string("wrong value of ") + name__ + ": " + str);
}

/// Raised if the tables of all jobs of one call do not fit; the call is split then.
struct Sphere_memory_full
{
};

/// Bands of one job, common part of Local_job and Density_job.
struct Band_job
{
    std::array<int, 3> box;
    int ngk;
    int nvec;
    int nspin;
    int const* box_index;
    double const* ekin;
    std::array<double const*, 4> v;
    complex_t const* psi;
    int ld_psi;
    complex_t* hpsi;
    int ld_hpsi;
    double const* weight;
    std::array<double*, 4> rho;

    size_t
    num_points() const
    {
        return static_cast<size_t>(box[0]) * box[1] * box[2];
    }
};

/// Split n into factors not larger than fft_max_radix: fewest stages, then smallest sum.
std::vector<int>
find_radices(int n__)
{
    std::vector<std::vector<int>> best(n__ + 1);
    best[1]   = {1};
    auto cost = [](std::vector<int> const& r) {
        return std::pair<size_t, int>(r.size(), std::accumulate(r.begin(), r.end(), 0));
    };
    for (int m = 2; m <= n__; m++) {
        for (int r : {10, 9, 8, 6, 5, 4, 3, 2}) {
            if (m % r == 0 && !best[m / r].empty()) {
                std::vector<int> t = m == r ? std::vector<int>{} : best[m / r];
                t.push_back(r);
                if (best[m].empty() || cost(t) < cost(best[m])) {
                    best[m] = t;
                }
            }
        }
    }
    auto result = best[n__];
    std::sort(result.begin(), result.end(), std::greater<int>());
    if (static_cast<int>(result.size()) > fft_max_stages) {
        result.clear();
    }
    return result;
}

/// Usual number of operations of a transform of the whole box.
double
fft_flops(std::array<int, 3> const& box__)
{
    double const n = static_cast<double>(box__[0]) * box__[1] * box__[2];
    return 5 * n * std::log2(n);
}

double
seconds_since(std::chrono::steady_clock::time_point start__)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start__).count();
}

} // namespace

class Backend_cuda : public Backend
{
  private:
    /* bands of one job are cut into pieces of this size; also the unit in which densities are summed, therefore it
       must depend on nothing but the job */
    static constexpr int max_piece_bands_ = 32;

    enum fft_method
    {
        fft_native,
        fft_cufft,
        fft_lines,
        fft_planes,
        fft_planes_general
    };
    enum gemm_method
    {
        gemm_auto,
        gemm_native,
        gemm_cublas,
        gemm_cublas_batched
    };
    enum eig_method
    {
        eig_auto,
        eig_jacobi,
        eig_batched,
        eig_single
    };

    mutable std::mutex mutex_;
    int device_{0};
    cudaStream_t stream_{nullptr};
    cublasHandle_t blas_{nullptr};
    cusolverDnHandle_t solver_{nullptr};
    cusolverDnParams_t solver_params_{nullptr};
    syevjInfo_t jacobi_params_{nullptr};

    /* more streams for large matrix products, each with its own handle: cuBLAS promises the same bits for the same call
       only if a handle is not shared by streams */
    struct Extra_stream
    {
        cudaStream_t stream{nullptr};
        cublasHandle_t blas{nullptr};
        cudaEvent_t done{nullptr};
    };
    std::vector<Extra_stream> extra_;
    cudaEvent_t extra_start_{nullptr};

    int fft_{fft_native};
    int gemm_{gemm_auto};
    int gemm_tile_{0};
    double gemm_large_{0};
    int gemm_streams_{1};
    int plane_rows_{1};
    int eig_{eig_auto};
    bool eig_merge_{true};
    /* second stream, its kernels go before those of all other streams; not used by default */
    cudaStream_t urgent_{nullptr};
    cudaEvent_t handover_{nullptr};
    bool check_{false};
    /* time of each kernel: the queue is emptied before and after it, which costs some speed */
    bool profile_{false};
    struct Kernel_time
    {
        double seconds{0};
        int64_t launches{0};
        int64_t blocks{0};
    };
    std::map<std::string, Kernel_time> kernel_time_;
    size_t fft_chunk_{0};

    /* device memory: work space, tables of spheres and user arrays share one block */
    char* block_{nullptr};
    char* work_{nullptr};
    size_t work_size_{0};
    size_t work_used_{0};
    /* largest part used since the last check */
    size_t work_touched_{0};
    /* work space of unusually large jobs is taken from the user part for the time of the call */
    std::vector<void*> work_extra_;
    Arena spheres_memory_;
    Arena user_;

    /* tables of one-dimensional transforms */
    void* tables_{nullptr};
    Fft_line const* lines_{nullptr};
    /* number of stages, 0 if a length is not supported */
    std::vector<int> line_stages_;
    zc const* zero_{nullptr};
    /* shared memory that a block may use, in bytes */
    int max_shared_{0};

    /* pinned memory for descriptors on their way to the device: a ring of segments, each guarded by an event */
    static constexpr int num_segments_ = 4;
    char* ring_{nullptr};
    size_t segment_size_{0};
    size_t segment_used_{0};
    int segment_{0};
    std::array<cudaEvent_t, num_segments_> segment_event_{};
    std::array<bool, num_segments_> segment_busy_{};

    /* pinned memory for results */
    char* results_{nullptr};
    size_t results_size_{0};

    /* tables of G+k spheres; they are dropped when the box_index array is released or changed */
    using sphere_key = std::tuple<uintptr_t, int, int, int, int>;
    struct Sphere_entry
    {
        Sphere sphere;
        void* memory;
        int64_t last_use;
    };
    std::map<sphere_key, Sphere_entry> spheres_;
    size_t longest_index_{0};
    int64_t call_{0};

    /* plans for library transforms by (n0, n1, n2, batch) */
    struct Plan
    {
        cufftHandle handle{0};
        size_t work_size{0};
        int64_t last_use{0};
    };
    std::map<std::array<int, 4>, Plan> plans_;

    /* work space of the eigen-solver by (method, size, batch) */
    std::map<std::array<int, 3>, std::pair<size_t, size_t>> eig_work_;

    Backend_stats stats_;

    /* Time of each call on the device: two events are queued with it and read when the queue is empty the next time. The
     * events of all calls since then are the first num_marks_ ones. */
    struct Mark
    {
        cudaEvent_t begin{nullptr};
        cudaEvent_t end{nullptr};
        work_t work;
        int64_t num_jobs;
        double flops;
    };
    static constexpr size_t max_marks_ = 4096;
    bool times_{true};
    std::vector<Mark> marks_;
    size_t num_marks_{0};
    /* end of the last call before the first mark, not valid at the beginning */
    cudaEvent_t last_end_{nullptr};
    bool have_last_end_{false};

    /// The queue is empty: read the events. These numbers are only information, errors are ignored.
    void
    read_marks() noexcept
    {
        for (size_t i = 0; i < num_marks_; i++) {
            auto& m = marks_[i];
            float ms{0};
            if (have_last_end_ && cudaEventElapsedTime(&ms, last_end_, m.begin) == cudaSuccess) {
                stats_.seconds_between += 1e-3 * ms;
            }
            if (cudaEventElapsedTime(&ms, m.begin, m.end) == cudaSuccess) {
                auto& w = stats_.work[static_cast<int>(m.work)];
                w.num_calls++;
                w.num_jobs += m.num_jobs;
                w.flops += m.flops;
                w.seconds += 1e-3 * ms;
            }
            std::swap(last_end_, m.end);
            have_last_end_ = true;
        }
        /* the call which waits has already queued its first event: its mark becomes the first one */
        if (num_marks_ < marks_.size()) {
            std::swap(marks_[0], marks_[num_marks_]);
        }
        num_marks_ = 0;
    }

    /// Every public function starts with this.
    class Entry
    {
      private:
        Backend_cuda& b_;
        std::lock_guard<std::mutex> lock_;
        std::chrono::steady_clock::time_point const start_{std::chrono::steady_clock::now()};
        bool marked_{false};
        work_t work_{work_t::num};
        int64_t num_jobs_{0};

      public:
        /* the caller adds the number of floating-point operations */
        double flops{0};

        explicit Entry(Backend_cuda& b__)
            : b_{b__}
            , lock_{b__.mutex_}
        {
            CALL_CUDA(cudaSetDevice, (b_.device_));
            b_.work_used_ = 0;
            b_.call_++;
        }
        /// With a measurement of the time.
        Entry(Backend_cuda& b__, work_t work__, int64_t num_jobs__)
            : Entry(b__)
        {
            work_     = work__;
            num_jobs_ = num_jobs__;
            if (!b_.times_ || b_.num_marks_ == max_marks_) {
                return;
            }
            if (b_.num_marks_ == b_.marks_.size()) {
                Mark m{};
                if (cudaEventCreateWithFlags(&m.begin, cudaEventDefault) != cudaSuccess) {
                    return;
                }
                if (cudaEventCreateWithFlags(&m.end, cudaEventDefault) != cudaSuccess) {
                    cudaEventDestroy(m.begin);
                    return;
                }
                b_.marks_.push_back(m);
            }
            marked_ = cudaEventRecord(b_.marks_[b_.num_marks_].begin, b_.stream_) == cudaSuccess;
        }
        Entry(Entry const&) = delete;
        Entry&
        operator=(Entry const&) = delete;
        ~Entry()
        {
            if (marked_) {
                auto& m = b_.marks_[b_.num_marks_];
                if (cudaEventRecord(m.end, b_.stream_) == cudaSuccess) {
                    m.work     = work_;
                    m.num_jobs = num_jobs_;
                    m.flops    = flops;
                    b_.num_marks_++;
                }
            }
            for (auto* p : b_.work_extra_) {
                b_.poison(p, b_.user_.deallocate(p));
            }
            b_.work_extra_.clear();
            b_.poison(b_.work_, b_.work_touched_);
            b_.work_touched_ = 0;
            b_.stats_.seconds += seconds_since(start_);
        }
    };

    /// Work with many small launches, one after the other: between two of them the device can go to another stack.
    /** Each launch then waits for large kernels which are already in the queue. In a stream of high priority it is the
     *  next one as soon as there is room. */
    class Urgent
    {
      private:
        Backend_cuda& b_;
        cudaStream_t const usual_;

      public:
        explicit Urgent(Backend_cuda& b__)
            : b_{b__}
            , usual_{b__.stream_}
        {
            if (b_.urgent_) {
                CALL_CUDA(cudaEventRecord, (b_.handover_, usual_));
                CALL_CUDA(cudaStreamWaitEvent, (b_.urgent_, b_.handover_, 0));
                b_.stream_ = b_.urgent_;
            }
        }
        Urgent(Urgent const&) = delete;
        Urgent&
        operator=(Urgent const&) = delete;
        ~Urgent()
        {
            if (b_.urgent_) {
                if (cudaEventRecord(b_.handover_, b_.urgent_) != cudaSuccess ||
                    cudaStreamWaitEvent(usual_, b_.handover_, 0) != cudaSuccess) {
                    cudaStreamSynchronize(b_.urgent_);
                }
                b_.stream_ = usual_;
            }
        }
    };

    /* ------------------------------------------------------------------------------------------------------------ */
    /* waiting, work space, transfer of descriptors and results */

    void
    wait()
    {
        auto const start = std::chrono::steady_clock::now();
        CALL_CUDA(cudaStreamSynchronize, (stream_));
        segment_busy_.fill(false);
        stats_.num_waits++;
        stats_.seconds_waiting += seconds_since(start);
        read_marks();
    }

    /// Copy between the device and ordinary memory of the host; the driver may wait already in the first call.
    void
    copy_and_wait(void* dst__, void const* src__, size_t bytes__, cudaMemcpyKind kind__)
    {
        auto const start = std::chrono::steady_clock::now();
        CALL_CUDA(cudaMemcpyAsync, (dst__, src__, bytes__, kind__, stream_));
        stats_.seconds_waiting += seconds_since(start);
        this->wait();
    }

    /// Only for checks: whoever reads this memory before it is written again gets NaN.
    void
    poison(void* ptr__, size_t bytes__) noexcept
    {
        if (check_ && bytes__) {
            cudaMemsetAsync(ptr__, 0xff, bytes__, stream_);
        }
    }

    size_t
    work_left() const
    {
        return work_size_ - work_used_;
    }

    void*
    work_allocate(size_t bytes__)
    {
        size_t const size = aligned(bytes__);
        if (size <= work_left()) {
            void* p = work_ + work_used_;
            work_used_ += size;
            work_touched_ = std::max(work_touched_, work_used_);
            return p;
        }
        void* p = user_.allocate(size);
        if (!p) {
            throw std::bad_alloc();
        }
        work_extra_.push_back(p);
        return p;
    }

    /// Get pinned memory. It is reused only after the copies queued before the next call of this function are done.
    char*
    ring_allocate(size_t bytes__)
    {
        size_t const size = aligned(bytes__);
        if (size > segment_size_) {
            this->wait();
            if (ring_) {
                CALL_CUDA(cudaFreeHost, (ring_));
                ring_ = nullptr;
            }
            segment_size_ = 0;
            void* p;
            CALL_CUDA(cudaMallocHost, (&p, 2 * size * num_segments_));
            ring_         = static_cast<char*>(p);
            segment_size_ = 2 * size;
            segment_used_ = 0;
        }
        if (segment_used_ + size > segment_size_) {
            CALL_CUDA(cudaEventRecord, (segment_event_[segment_], stream_));
            segment_busy_[segment_] = true;
            segment_                = (segment_ + 1) % num_segments_;
            segment_used_           = 0;
            if (segment_busy_[segment_]) {
                if (cudaEventQuery(segment_event_[segment_]) != cudaSuccess) {
                    auto const start = std::chrono::steady_clock::now();
                    CALL_CUDA(cudaEventSynchronize, (segment_event_[segment_]));
                    stats_.num_waits++;
                    stats_.seconds_waiting += seconds_since(start);
                }
                segment_busy_[segment_] = false;
            }
        }
        char* p = ring_ + segment_size_ * segment_ + segment_used_;
        segment_used_ += size;
        return p;
    }

    /// All descriptors of a set of launches: filled on the host, sent with a single copy.
    class Descriptors
    {
      private:
        Backend_cuda& b_;
        char* host_{nullptr};
        char* device_{nullptr};
        size_t size_{0};
        size_t used_{0};

      public:
        Descriptors(Backend_cuda& b__, size_t size__)
            : b_{b__}
            , size_{aligned(size__)}
        {
            device_ = static_cast<char*>(b_.work_allocate(size_));
            host_   = b_.ring_allocate(size_);
        }

        /// Bytes needed for an array.
        template <typename T>
        static size_t
        bytes(size_t count__)
        {
            return (count__ * sizeof(T) + 15) / 16 * 16;
        }

        /// Return an array on the host and the address which it will have on the device.
        template <typename T>
        std::pair<T*, T*>
        get(size_t count__)
        {
            size_t const offset = used_;
            used_ += bytes<T>(count__);
            if (used_ > size_) {
                throw std::logic_error("stacked engine: wrong estimate of the size of descriptors");
            }
            return {reinterpret_cast<T*>(host_ + offset), reinterpret_cast<T*>(device_ + offset)};
        }

        void
        send()
        {
            if (used_) {
                CALL_CUDA(cudaMemcpyAsync, (device_, host_, used_, cudaMemcpyHostToDevice, b_.stream_));
            }
        }
    };

    /// Pinned memory for results.
    char*
    results(size_t bytes__)
    {
        if (bytes__ > results_size_) {
            if (results_) {
                this->wait();
                CALL_CUDA(cudaFreeHost, (results_));
                results_ = nullptr;
            }
            results_size_ = 0;
            void* p;
            CALL_CUDA(cudaMallocHost, (&p, 2 * bytes__));
            results_      = static_cast<char*>(p);
            results_size_ = 2 * bytes__;
        }
        return results_;
    }

    /// Queue a copy of results to the host and wait for it.
    char*
    fetch(void const* device__, size_t bytes__)
    {
        char* h = this->results(bytes__);
        CALL_CUDA(cudaMemcpyAsync, (h, device__, bytes__, cudaMemcpyDeviceToHost, stream_));
        this->wait();
        return h;
    }

    /// Call a function which queues work on the device, count it and measure the time if this is wanted.
    template <typename F>
    void
    timed(char const* label__, int64_t num_blocks__, F&& f__)
    {
        stats_.num_device_calls++;
        if (!profile_) {
            f__();
            return;
        }
        CALL_CUDA(cudaStreamSynchronize, (stream_));
        auto const start = std::chrono::steady_clock::now();
        f__();
        CALL_CUDA(cudaStreamSynchronize, (stream_));
        auto& t = kernel_time_[label__];
        t.seconds += seconds_since(start);
        t.launches++;
        t.blocks += num_blocks__;
    }

    void
    print_profile() const
    {
        if (kernel_time_.empty()) {
            return;
        }
        std::printf("%-64s %12s %10s %12s\n", "time of kernels (SIRIUS_STACKED_PROFILE)", "time [ms]", "launches",
                    "blocks");
        for (auto const& e : kernel_time_) {
            /* names look like N6sirius7stacked3gpu13Fft_yz_kernelILNS1_8fft_stepE0ELb1EEE */
            std::string name  = e.first;
            size_t const from = name.find("3gpu");
            if (from != std::string::npos) {
                name = name.substr(from + 4);
                name = name.substr(std::min(name.find_first_not_of("0123456789"), name.size()));
            }
            std::printf("%-64s %12.3f %10lld %12lld\n", name.c_str(), e.second.seconds * 1e3,
                        static_cast<long long>(e.second.launches), static_cast<long long>(e.second.blocks));
        }
        std::fflush(stdout);
    }

    template <typename K>
    void
    run(K const& k__, int64_t num_blocks__, int num_shared__ = 0)
    {
        if (num_blocks__ > INT_MAX) {
            throw std::runtime_error("stacked engine: too much work for one launch");
        }
        if (num_blocks__ > 0) {
            timed(typeid(K).name(), num_blocks__,
                  [&]() { launch(stream_, k__, static_cast<int>(num_blocks__), num_shared__); });
        }
    }

    /* ------------------------------------------------------------------------------------------------------------ */
    /* checks of arguments */

    void
    check_pointer(void const* ptr__, size_t bytes__, char const* what__) const
    {
        bool ok = check_ ? user_.live(ptr__, bytes__) : user_.contains(ptr__, bytes__);
        if (!ok) {
            throw std::invalid_argument(std::string("stacked engine: ") + what__ +
                                        " is not inside the memory given out by Backend::allocate()");
        }
    }

    void
    check_matrix(void const* ptr__, int ld__, int m__, int n__, char const* what__) const
    {
        if (m__ < 0 || n__ < 0) {
            throw std::invalid_argument(std::string("stacked engine: negative size of ") + what__);
        }
        if (m__ == 0 || n__ == 0) {
            return;
        }
        if (ld__ < m__) {
            throw std::invalid_argument(std::string("stacked engine: wrong leading dimension of ") + what__);
        }
        check_pointer(ptr__, (static_cast<size_t>(ld__) * (n__ - 1) + m__) * sizeof(complex_t), what__);
    }

    /* ------------------------------------------------------------------------------------------------------------ */
    /* G+k spheres */

    void
    drop_spheres(void const* ptr__, size_t bytes__)
    {
        if (spheres_.empty()) {
            return;
        }
        auto const lo = reinterpret_cast<uintptr_t>(ptr__);
        auto const hi = lo + bytes__;
        auto it       = spheres_.lower_bound(sphere_key(lo > longest_index_ ? lo - longest_index_ : 0, 0, 0, 0, 0));
        while (it != spheres_.end() && std::get<0>(it->first) < hi) {
            if (std::get<0>(it->first) + std::get<1>(it->first) * sizeof(int) > lo) {
                spheres_memory_.deallocate(it->second.memory);
                it = spheres_.erase(it);
            } else {
                ++it;
            }
        }
    }

    /// Analyse box_index: find sticks and planes and send the tables to the device.
    void
    make_sphere(sphere_key const& key__, int const* box_index__)
    {
        int const ngk    = std::get<1>(key__);
        int const n0     = std::get<2>(key__);
        int const n1     = std::get<3>(key__);
        int const n2     = std::get<4>(key__);
        int64_t const nr = static_cast<int64_t>(n0) * n1 * n2;

        std::vector<int> stick(static_cast<size_t>(n0) * n1, -1);
        std::vector<int> xmap(n0, -1);
        for (int ig = 0; ig < ngk; ig++) {
            if (box_index__[ig] < 0 || box_index__[ig] >= nr) {
                throw std::invalid_argument("stacked engine: box_index is outside of the FFT box");
            }
            int const xy  = box_index__[ig] % (n0 * n1);
            stick[xy]     = 0;
            xmap[xy % n0] = 0;
        }
        /* first one of the numbers for which f is true if they follow each other in a periodic sense, otherwise -1 */
        auto start = [](int n, auto&& f) {
            int first{-1};
            for (int i = 0; i < n; i++) {
                if (f(i) && !f((i + n - 1) % n)) {
                    if (first >= 0) {
                        return -1;
                    }
                    first = i;
                }
            }
            return first < 0 ? 0 : first;
        };
        Sphere s{};
        s.x0      = start(n0, [&](int x) { return xmap[x] == 0; });
        s.compact = (s.x0 >= 0);
        std::vector<Fft_column> column(n0);
        std::vector<int> xlist;
        std::vector<int> xself(n0, -1);
        for (int x = 0; x < n0; x++) {
            if (xmap[x] == 0) {
                xmap[x]  = s.num_x++;
                xself[x] = x;
                xlist.push_back(x);
                int const y0 = start(n1, [&](int y) { return stick[x + n0 * y] >= 0; });
                s.compact    = s.compact && y0 >= 0;
                column[x]    = Fft_column{s.num_sticks, std::max(y0, 0), 0};
                for (int i = 0; i < n1; i++) {
                    int& e = stick[x + n0 * ((column[x].y0 + i) % n1)];
                    if (e == 0) {
                        e = s.num_sticks++;
                    }
                }
                column[x].num = s.num_sticks - column[x].stick;
            }
        }
        size_t const size_z = static_cast<size_t>(s.num_sticks) * n2;
        size_t const size_y = static_cast<size_t>(s.num_x) * n1;
        size_t const size   = aligned((size_z + size_y + 2 * n0 + s.num_x) * sizeof(int));
        size_t const bytes  = size + s.num_x * sizeof(Fft_column);

        void* memory = spheres_memory_.allocate(bytes);
        if (!memory) {
            /* forget what this call does not need; work which is still queued is not disturbed because new tables
               are written later in the same stream */
            for (auto it = spheres_.begin(); it != spheres_.end();) {
                if (it->second.last_use != call_) {
                    spheres_memory_.deallocate(it->second.memory);
                    it = spheres_.erase(it);
                } else {
                    ++it;
                }
            }
            memory = spheres_memory_.allocate(bytes);
            if (!memory) {
                throw Sphere_memory_full();
            }
        }
        try {
            int* const h = reinterpret_cast<int*>(ring_allocate(bytes));
            int* const d = static_cast<int*>(memory);
            std::fill(h, h + size_z + size_y, -1);
            for (int ig = 0; ig < ngk; ig++) {
                int const xy = box_index__[ig] % (n0 * n1);
                int const z  = box_index__[ig] / (n0 * n1);
                int& pos     = h[z + static_cast<size_t>(n2) * stick[xy]];
                if (pos >= 0) {
                    throw std::invalid_argument("stacked engine: two plane waves with the same box_index");
                }
                pos = ig;

                h[size_z + xy / n0 + static_cast<size_t>(n1) * xmap[xy % n0]] = stick[xy];
            }
            std::copy(xmap.begin(), xmap.end(), h + size_z + size_y);
            std::copy(xself.begin(), xself.end(), h + size_z + size_y + n0);
            std::copy(xlist.begin(), xlist.end(), h + size_z + size_y + 2 * n0);
            auto* const c = reinterpret_cast<Fft_column*>(reinterpret_cast<char*>(h) + size);
            for (int i = 0; i < s.num_x; i++) {
                c[i] = column[(std::max(s.x0, 0) + i) % n0];
            }
            CALL_CUDA(cudaMemcpyAsync, (d, h, bytes, cudaMemcpyHostToDevice, stream_));
            s.columns = reinterpret_cast<Fft_column const*>(reinterpret_cast<char*>(d) + size);
            s.zmap  = d;
            s.ymap  = d + size_z;
            s.xmap  = d + size_z + size_y;
            s.xself = s.xmap + n0;
            s.xlist = s.xself + n0;
        } catch (...) {
            spheres_memory_.deallocate(memory);
            throw;
        }
        longest_index_  = std::max(longest_index_, ngk * sizeof(int));
        spheres_[key__] = Sphere_entry{s, memory, call_};
    }

    std::vector<Sphere>
    get_spheres(std::vector<Band_job> const& jobs__)
    {
        std::vector<sphere_key> keys;
        std::vector<sphere_key> missing;
        for (auto const& e : jobs__) {
            keys.emplace_back(reinterpret_cast<uintptr_t>(e.box_index), e.ngk, e.box[0], e.box[1], e.box[2]);
            if (keys.size() > 1 && keys[keys.size() - 2] == keys.back()) {
                continue;
            }
            auto it = spheres_.find(keys.back());
            if (it == spheres_.end()) {
                missing.push_back(keys.back());
            } else {
                it->second.last_use = call_;
            }
        }
        std::sort(missing.begin(), missing.end());
        missing.erase(std::unique(missing.begin(), missing.end()), missing.end());
        if (!missing.empty()) {
            size_t bytes{0};
            for (auto const& k : missing) {
                bytes += std::get<1>(k) * sizeof(int);
            }
            char* const h = this->results(bytes);
            size_t offset{0};
            for (auto const& k : missing) {
                size_t const n = std::get<1>(k) * sizeof(int);
                CALL_CUDA(cudaMemcpyAsync, (h + offset, reinterpret_cast<void const*>(std::get<0>(k)), n,
                                            cudaMemcpyDeviceToHost, stream_));
                offset += n;
            }
            this->wait();
            offset = 0;
            for (auto const& k : missing) {
                make_sphere(k, reinterpret_cast<int const*>(h + offset));
                offset += std::get<1>(k) * sizeof(int);
            }
        }
        std::vector<Sphere> result(jobs__.size());
        for (size_t i = 0; i < keys.size(); i++) {
            result[i] = (i > 0 && keys[i] == keys[i - 1]) ? result[i - 1] : spheres_.at(keys[i]).sphere;
        }
        return result;
    }

    /* ------------------------------------------------------------------------------------------------------------ */
    /* local potential and density */

    /// Size of a plane in shared memory: distance between rows and number of points.
    /** Neighbouring threads work on neighbouring rows. With an odd distance 8 of them find their complex numbers in
     *  different banks of the shared memory; other distances are only for measurements of what this is worth. */
    std::pair<int, int>
    plane_size(int n0__, int n1__) const
    {
        int width = n0__ | 1;
        if (plane_rows_ > 1) {
            width = n0__;
            while (width % 8 != plane_rows_) {
                width++;
            }
        }
        return {width, width * n1__};
    }

    /// Shared memory for a plane and for one more element, which is zero.
    static int
    plane_shared_size(int points__, int nspin__, bool density__)
    {
        return fft_shared_size(points__, nspin__, density__) + 1;
    }

    /// Kernels for planes need the whole plane in shared memory.
    /** With two spin components the potential needs so many registers that a single plane does not keep a processor busy
     *  (same time as lines at a box of 100 on a GH200); with one it is 25% faster than lines there.
     *  This is decided by the box and spin of the job alone, results do not depend on the other jobs. */
    bool
    use_planes(Band_job const& job__, bool density__) const
    {
        if (fft_ == fft_lines) {
            return false;
        }
        size_t const bytes =
                sizeof(zc) * plane_shared_size(plane_size(job__.box[0], job__.box[1]).second, job__.nspin, density__);
        size_t const most = max_shared_;
        bool const whole  = density__ || job__.nspin == 1 || fft_ == fft_planes || fft_ == fft_planes_general;
        return bytes <= (whole ? most : most / 2);
    }

    /// Short kernels for planes work for all usual spheres and boxes; this also depends on the job alone.
    bool
    use_short(Fft_piece const& p__) const
    {
        return fft_ != fft_planes_general && p__.sphere.compact && line_stages_[p__.n0] >= 2 &&
               line_stages_[p__.n1] >= 2;
    }

    /// Common entry: check, choose the method.
    void
    run_bands(std::vector<Band_job> const& jobs__, bool density__)
    {
        std::vector<Band_job> planes;
        std::vector<Band_job> lines;
        std::vector<Band_job> library;
        for (auto const& e : jobs__) {
            for (int i = 0; i < 3; i++) {
                if (e.box[i] <= 0) {
                    throw std::invalid_argument("stacked engine: wrong FFT box");
                }
            }
            if (e.nspin != 1 && e.nspin != 2) {
                throw std::invalid_argument("stacked engine: nspin must be 1 or 2");
            }
            check_matrix(e.psi, e.ld_psi, e.ngk * e.nspin, e.nvec, "psi");
            if (e.nvec == 0 || e.ngk == 0) {
                continue;
            }
            if (e.num_points() > INT_MAX) {
                throw std::invalid_argument("stacked engine: FFT box is too large");
            }
            check_pointer(e.box_index, e.ngk * sizeof(int), "box_index");
            for (int i = 0; i < e.nspin * e.nspin; i++) {
                check_pointer(density__ ? e.rho[i] : e.v[i], e.num_points() * sizeof(double), density__ ? "rho" : "v");
            }
            if (!density__) {
                check_matrix(e.hpsi, e.ld_hpsi, e.ngk * e.nspin, e.nvec, "hpsi");
                check_pointer(e.ekin, e.ngk * sizeof(double), "ekin");
            }
            stats_.num_fft += static_cast<int64_t>(e.nvec) * e.nspin * (density__ ? 1 : 2);
            bool ok = (fft_ != fft_cufft);
            for (int i = 0; i < 3; i++) {
                ok = ok && e.box[i] <= fft_max_size && line_stages_[e.box[i]] > 0;
            }
            (ok ? (use_planes(e, density__) ? planes : lines) : library).push_back(e);
        }
        run_native(planes, density__, true);
        run_native(lines, density__, false);
        run_library(library, density__);
    }

    void
    run_native(std::vector<Band_job> const& jobs__, bool density__, bool planes__)
    {
        if (jobs__.empty()) {
            return;
        }
        std::vector<Sphere> spheres;
        try {
            spheres = get_spheres(jobs__);
        } catch (Sphere_memory_full const&) {
            if (jobs__.size() == 1) {
                throw std::bad_alloc();
            }
            auto const middle = jobs__.begin() + jobs__.size() / 2;
            call_++;
            run_native({jobs__.begin(), middle}, density__, planes__);
            call_++;
            run_native({middle, jobs__.end()}, density__, planes__);
            return;
        }

        std::vector<Fft_piece> chunk;
        std::vector<Band_job const*> chunk_jobs;
        std::vector<int> chunk_first;
        size_t chunk_bytes{0};
        /* leave an eighth of the work space for descriptors */
        size_t const limit = std::min(fft_chunk_, work_size_ / 8 * 7);

        auto flush = [&]() {
            submit_native(chunk, chunk_jobs, chunk_first, density__, planes__);
            chunk.clear();
            chunk_jobs.clear();
            chunk_first.clear();
            chunk_bytes = 0;
        };

        /* equal shares of lines for all blocks */
        auto num_lines = [](int total, int length) {
            /* an odd number, see Line_layout */
            int const most = std::max(1, (fft_block_points / length - 1) | 1);
            int const nb   = (total + most - 1) / most;
            return (total + nb - 1) / nb;
        };

        for (size_t ijob = 0; ijob < jobs__.size(); ijob++) {
            auto const& e = jobs__[ijob];
            auto const& s = spheres[ijob];

            Fft_piece p{};
            p.n0           = e.box[0];
            p.n1           = e.box[1];
            p.n2           = e.box[2];
            p.nspin        = e.nspin;
            p.stick_lines  = num_lines(s.num_sticks, p.n2);
            p.stick_blocks = (s.num_sticks + p.stick_lines - 1) / p.stick_lines;
            p.plane_lines  = num_lines(p.n2, std::max(p.n0, p.n1));
            p.plane_blocks = (p.n2 + p.plane_lines - 1) / p.plane_lines;
            p.width        = plane_size(p.n0, p.n1).first;
            p.inv_num_x    = reciprocal(s.num_x);
            p.inv_n1       = reciprocal(p.n1);
            p.zero         = zero_;
            p.ngk          = e.ngk;
            p.ld_psi       = e.ld_psi;
            p.ld_hpsi      = e.ld_hpsi;
            p.line0        = lines_ + p.n0;
            p.line1        = lines_ + p.n1;
            p.line2        = lines_ + p.n2;
            p.sphere       = s;
            p.ekin         = e.ekin;
            for (int i = 0; i < 4; i++) {
                p.v[i] = e.v[i];
            }

            size_t const band_bytes =
                    sizeof(zc) * e.nspin * p.n2 * (s.num_sticks + (planes__ ? 0 : static_cast<size_t>(s.num_x) * p.n1));
            size_t const rho_bytes = density__ ? sizeof(double) * e.nspin * e.nspin * e.num_points() : 0;
            auto piece_bytes       = [&](int nband) {
                return aligned(band_bytes * nband) + 2 * memory_alignment + aligned(rho_bytes);
            };
            int max_bands = max_piece_bands_;
            while (max_bands > 1 && piece_bytes(max_bands) > limit) {
                max_bands /= 2;
            }
            /* a single band larger than this limit still gets its chance in work_allocate() */

            for (int first = 0; first < e.nvec; first += max_bands) {
                p.nband = std::min(max_bands, e.nvec - first);
                if (density__ &&
                    std::all_of(e.weight + first, e.weight + first + p.nband, [](double w) { return w == 0; })) {
                    continue;
                }
                p.psi  = dev(e.psi) + p.ld_psi * first;
                p.hpsi = e.hpsi ? dev(e.hpsi) + p.ld_hpsi * first : nullptr;
                if (chunk_bytes + piece_bytes(p.nband) > limit) {
                    flush();
                }
                chunk_bytes += piece_bytes(p.nband);
                chunk.push_back(p);
                chunk_jobs.push_back(&e);
                chunk_first.push_back(first);
            }
        }
        flush();
    }

    /// Sum up the densities of the pieces in the order of the jobs.
    struct Rho_terms
    {
        struct Target
        {
            double* rho;
            int64_t size;
            std::vector<double const*> terms;
        };
        std::vector<Target> targets;
        std::unordered_map<double*, size_t> index;
        size_t num_terms{0};

        void
        add(Band_job const& job__, double const* rho__)
        {
            int64_t const nr = static_cast<int64_t>(job__.num_points());
            for (int i = 0; i < job__.nspin * job__.nspin; i++) {
                auto r = index.insert({job__.rho[i], targets.size()});
                if (r.second) {
                    targets.push_back({job__.rho[i], nr, {}});
                }
                auto& t = targets[r.first->second];
                if (t.size != nr) {
                    throw std::invalid_argument("stacked engine: the same density is used with different boxes");
                }
                t.terms.push_back(rho__ + nr * i);
                num_terms++;
            }
        }

        size_t
        bytes() const
        {
            return Descriptors::bytes<Rho_task>(targets.size()) + Descriptors::bytes<int>(targets.size() + 1) +
                   Descriptors::bytes<double const*>(num_terms);
        }

        /// Fill descriptors, return the kernel and the number of blocks.
        std::pair<Rho_sum_kernel, int64_t>
        get(Descriptors& descr__) const
        {
            auto tasks  = descr__.get<Rho_task>(targets.size());
            auto prefix = descr__.get<int>(targets.size() + 1);
            auto list   = descr__.get<double const*>(num_terms);
            int64_t nb{0};
            int pos{0};
            for (size_t i = 0; i < targets.size(); i++) {
                auto const& t   = targets[i];
                tasks.first[i]  = Rho_task{t.rho, t.size, pos, static_cast<int>(t.terms.size())};
                prefix.first[i] = static_cast<int>(nb);
                nb += (t.size + Rho_sum_kernel::block_points - 1) / Rho_sum_kernel::block_points;
                for (auto* p : t.terms) {
                    list.first[pos++] = p;
                }
            }
            return {Rho_sum_kernel{tasks.second, prefix.second, static_cast<int>(targets.size()), list.second}, nb};
        }
    };

    void
    submit_native(std::vector<Fft_piece>& pieces__, std::vector<Band_job const*> const& jobs__,
                  std::vector<int> const& first__, bool density__, bool planes__)
    {
        if (pieces__.empty()) {
            return;
        }
        size_t const mark = work_used_;
        int const n       = static_cast<int>(pieces__.size());

        /* buffers */
        Rho_terms rho;
        size_t num_weights{0};
        for (int i = 0; i < n; i++) {
            auto& p         = pieces__[i];
            size_t const nt = static_cast<size_t>(p.nspin) * p.nband;
            p.a             = static_cast<zc*>(work_allocate(sizeof(zc) * nt * p.n2 * p.sphere.num_sticks));
            if (!planes__) {
                p.b = static_cast<zc*>(work_allocate(sizeof(zc) * nt * p.n2 * p.n1 * p.sphere.num_x));
            }
            if (density__) {
                size_t const nr = static_cast<size_t>(p.n0) * p.n1 * p.n2;
                p.rho           = static_cast<double*>(work_allocate(sizeof(double) * nr * p.nspin * p.nspin));
                rho.add(*jobs__[i], p.rho);
                num_weights += p.nband;
            }
        }

        /* descriptors: pieces and for each launch the number of the first block of each piece:
            - transforms along z;
            - lines along y (not for planes);
            - lines along x or planes (large ones separately), first for collinear, then for spinor wave-functions;
            - planes with the short kernels: three numbers of threads for each kind of wave-functions */
        constexpr int num_prefix = 12;
        constexpr int points_128 = 3072;
        std::array<int, num_prefix> num_shared{};
        Descriptors descr(*this, Descriptors::bytes<Fft_piece>(n) + num_prefix * Descriptors::bytes<int>(n + 1) +
                                         Descriptors::bytes<double>(num_weights) + rho.bytes());
        auto pieces = descr.get<Fft_piece>(n);
        auto weight = descr.get<double>(num_weights);
        std::array<std::pair<int*, int*>, num_prefix> prefix;
        std::array<int64_t, num_prefix> num_blocks{};
        for (auto& e : prefix) {
            e = descr.get<int>(n + 1);
        }
        size_t iw{0};
        for (int i = 0; i < n; i++) {
            auto& p = pieces__[i];
            if (density__) {
                p.weight = weight.second + iw;
                for (int k = 0; k < p.nband; k++) {
                    weight.first[iw++] = jobs__[i]->weight[first__[i] + k];
                }
            }
            for (int k = 0; k < num_prefix; k++) {
                prefix[k].first[i] = static_cast<int>(num_blocks[k]);
            }
            int64_t const nt = static_cast<int64_t>(p.nspin) * p.nband;
            num_blocks[0] += nt * p.stick_blocks;
            int const points = planes__ ? plane_size(p.n0, p.n1).second : fft_block_points;
            int const shared = planes__ ? plane_shared_size(points, p.nspin, density__)
                                        : fft_shared_size(points, p.nspin, density__);
            int k            = 2 * p.nspin + (planes__ && points > points_128);
            if (planes__ && use_short(p)) {
                int const threads = plane_num_threads(p.nspin, shared);
                k                 = 3 + 3 * p.nspin + (threads > 128) + (threads > 256);
            }
            if (planes__) {
                num_blocks[k] += static_cast<int64_t>(p.n2) * (density__ ? 1 : p.nband);
            } else {
                num_blocks[1] += nt * p.plane_blocks * p.sphere.num_x;
                num_blocks[k] += static_cast<int64_t>(p.plane_blocks) * p.n1 * (density__ ? 1 : p.nband);
            }
            num_shared[k]   = std::max(num_shared[k], shared);
            pieces.first[i] = p;
            if (*std::max_element(num_blocks.begin(), num_blocks.end()) > INT_MAX) {
                throw std::runtime_error("stacked engine: too much work for one launch");
            }
        }
        std::pair<Rho_sum_kernel, int64_t> sum{};
        if (density__) {
            sum = rho.get(descr);
        }
        descr.send();

        auto const* pd        = pieces.second;
        int64_t const calls   = stats_.num_device_calls;
        constexpr auto z_real = fft_step::z_to_real;
        constexpr auto z_back = fft_step::z_to_recip;
        /* launch number i of the list above */
        auto go = [&](auto kernel, int i, int shared) {
            kernel.pieces     = pd;
            kernel.prefix     = prefix[i].second;
            kernel.num_pieces = n;
            run(kernel, num_blocks[i], shared);
        };
        if (planes__) {
            go(Fft_yz_kernel<z_real, true>{}, 0, fft_block_points);
            if (density__) {
                go(Fft_plane_density_kernel<1, 128>{}, 2, num_shared[2]);
                go(Fft_plane_density_kernel<1, 256>{}, 3, num_shared[3]);
                go(Fft_plane_density_kernel<2, 128>{}, 4, num_shared[4]);
                go(Fft_plane_density_kernel<2, 256>{}, 5, num_shared[5]);
                go(Plane_density_kernel<1, 128>{}, 6, num_shared[6]);
                go(Plane_density_kernel<1, 256>{}, 7, num_shared[7]);
                go(Plane_density_kernel<1, 512>{}, 8, num_shared[8]);
                go(Plane_density_kernel<2, 256>{}, 10, num_shared[10]);
                go(Plane_density_kernel<2, 512>{}, 11, num_shared[11]);
            } else {
                go(Fft_plane_local_kernel<1, 128>{}, 2, num_shared[2]);
                go(Fft_plane_local_kernel<1, 256>{}, 3, num_shared[3]);
                go(Fft_plane_local_kernel<2, 128>{}, 4, num_shared[4]);
                go(Fft_plane_local_kernel<2, 256>{}, 5, num_shared[5]);
                go(Plane_local_kernel<1, 128>{}, 6, num_shared[6]);
                go(Plane_local_kernel<1, 256>{}, 7, num_shared[7]);
                go(Plane_local_kernel<1, 512>{}, 8, num_shared[8]);
                go(Plane_local_kernel<2, 256>{}, 10, num_shared[10]);
                go(Plane_local_kernel<2, 512>{}, 11, num_shared[11]);
                go(Fft_yz_kernel<z_back, true>{}, 0, fft_block_points);
            }
        } else {
            go(Fft_yz_kernel<z_real>{}, 0, fft_block_points);
            go(Fft_yz_kernel<fft_step::y_to_real>{}, 1, fft_block_points);
            if (density__) {
                go(Fft_x_density_kernel<1>{}, 2, num_shared[2]);
                go(Fft_x_density_kernel<2>{}, 4, num_shared[4]);
            } else {
                go(Fft_x_local_kernel<1>{}, 2, num_shared[2]);
                go(Fft_x_local_kernel<2>{}, 4, num_shared[4]);
                go(Fft_yz_kernel<fft_step::y_to_recip>{}, 1, fft_block_points);
                go(Fft_yz_kernel<z_back>{}, 0, fft_block_points);
            }
        }
        stats_.num_fft_calls += stats_.num_device_calls - calls;
        if (density__) {
            run(sum.first, sum.second);
        }
        work_used_ = mark;
    }

    /* ------------------------------------------------------------------------------------------------------------ */
    /* the same with library transforms of full boxes */

    Plan&
    get_plan(std::array<int, 3> box__, int batch__)
    {
        std::array<int, 4> const key{box__[0], box__[1], box__[2], batch__};
        auto it = plans_.find(key);
        if (it == plans_.end()) {
            if (plans_.size() >= 128) {
                auto oldest = std::min_element(plans_.begin(), plans_.end(), [](auto const& a, auto const& b) {
                    return a.second.last_use < b.second.last_use;
                });
                this->wait();
                CALL_LIB(cufftDestroy, (oldest->second.handle));
                plans_.erase(oldest);
            }
            Plan plan;
            CALL_LIB(cufftCreate, (&plan.handle));
            try {
                CALL_LIB(cufftSetAutoAllocation, (plan.handle, 0));
                int dims[]   = {box__[2], box__[1], box__[0]};
                int const nr = box__[0] * box__[1] * box__[2];
                CALL_LIB(cufftMakePlanMany,
                         (plan.handle, 3, dims, nullptr, 1, nr, nullptr, 1, nr, CUFFT_Z2Z, batch__, &plan.work_size));
                CALL_LIB(cufftSetStream, (plan.handle, stream_));
            } catch (...) {
                cufftDestroy(plan.handle);
                throw;
            }
            it = plans_.emplace(key, plan).first;
        }
        it->second.last_use = call_;
        return it->second;
    }

    /// Batches which are used for a number of transforms: powers of two; the rest below 16 is padded.
    static std::vector<int>
    split_batch(int count__)
    {
        std::vector<int> result;
        while (count__ > 0) {
            int b = 1;
            while (2 * b <= count__) {
                b *= 2;
            }
            if (count__ < 16 && b < count__) {
                b *= 2;
            }
            result.push_back(b);
            count__ -= b;
        }
        return result;
    }

    void
    run_library(std::vector<Band_job> const& jobs__, bool density__)
    {
        /* one box after the other, in the order of jobs */
        std::map<std::array<int, 3>, std::vector<Band_job const*>> by_box;
        for (auto const& e : jobs__) {
            by_box[e.box].push_back(&e);
        }
        size_t const limit = std::min(fft_chunk_, work_size_ / 8 * 7);
        for (auto const& [box, list] : by_box) {
            size_t const nr = list[0]->num_points();
            /* buffer and work area of the library */
            int most{1};
            while (2 * most * nr * sizeof(zc) * 2 <= limit) {
                most *= 2;
            }
            while (most > 1 && aligned(most * nr * sizeof(zc)) + get_plan(box, most).work_size > limit) {
                most /= 2;
            }

            std::vector<Box_piece> chunk;
            std::vector<Band_job const*> chunk_jobs;
            std::vector<int> chunk_first;
            int num{0};
            size_t rho_bytes{0};
            for (auto const* e : list) {
                Box_piece p{};
                p.nr        = nr;
                p.nspin     = e->nspin;
                p.ngk       = e->ngk;
                p.ld_psi    = e->ld_psi;
                p.ld_hpsi   = e->ld_hpsi;
                p.box_index = e->box_index;
                p.ekin      = e->ekin;
                for (int i = 0; i < 4; i++) {
                    p.v[i] = e->v[i];
                }
                int const max_bands = std::max(1, std::min(max_piece_bands_, most / p.nspin));
                for (int first = 0; first < e->nvec; first += max_bands) {
                    p.nband = std::min(max_bands, e->nvec - first);
                    p.psi   = dev(e->psi) + p.ld_psi * first;
                    p.hpsi  = e->hpsi ? dev(e->hpsi) + p.ld_hpsi * first : nullptr;
                    if (num > 0 && (num + p.nband * p.nspin > most || rho_bytes > limit / 8)) {
                        submit_library(box, chunk, chunk_jobs, chunk_first, density__);
                        chunk.clear();
                        chunk_jobs.clear();
                        chunk_first.clear();
                        num       = 0;
                        rho_bytes = 0;
                    }
                    num += p.nband * p.nspin;
                    rho_bytes += density__ ? nr * sizeof(double) * p.nspin * p.nspin : 0;
                    chunk.push_back(p);
                    chunk_jobs.push_back(e);
                    chunk_first.push_back(first);
                }
            }
            submit_library(box, chunk, chunk_jobs, chunk_first, density__);
        }
    }

    void
    submit_library(std::array<int, 3> box__, std::vector<Box_piece>& pieces__,
                   std::vector<Band_job const*> const& jobs__, std::vector<int> const& first__, bool density__)
    {
        size_t const mark = work_used_;
        int const n       = static_cast<int>(pieces__.size());
        size_t const nr   = pieces__[0].nr;

        int num{0};
        size_t num_weights{0};
        for (auto const& p : pieces__) {
            num += p.nband * p.nspin;
            num_weights += p.nband;
        }
        auto const batches = split_batch(num);
        int const num_box  = std::accumulate(batches.begin(), batches.end(), 0);

        zc* const buffer = static_cast<zc*>(work_allocate(sizeof(zc) * nr * num_box));
        size_t lib_work{0};
        for (int b : batches) {
            lib_work = std::max(lib_work, get_plan(box__, b).work_size);
        }
        void* const lib_memory = work_allocate(std::max(lib_work, sizeof(zc)));

        Rho_terms rho;
        zc* box = buffer;
        for (int i = 0; i < n; i++) {
            auto& p = pieces__[i];
            p.box   = box;
            box += nr * p.nband * p.nspin;
            if (density__) {
                p.rho = static_cast<double*>(work_allocate(sizeof(double) * nr * p.nspin * p.nspin));
                rho.add(*jobs__[i], p.rho);
            }
        }

        Descriptors descr(*this, Descriptors::bytes<Box_piece>(n) + 3 * Descriptors::bytes<int>(n + 1) +
                                         Descriptors::bytes<double>(num_weights) + rho.bytes());
        auto pieces  = descr.get<Box_piece>(n);
        auto weight  = descr.get<double>(num_weights);
        auto sphere  = descr.get<int>(n + 1);
        auto points  = descr.get<int>(n + 1);
        auto density = descr.get<int>(n + 1);
        int64_t num_sphere{0};
        int64_t num_points{0};
        int64_t num_density{0};
        size_t iw{0};
        auto blocks = [](int64_t size) {
            constexpr int b = Box_kernel<box_step::scatter>::block_points;
            return (size + b - 1) / b;
        };
        for (int i = 0; i < n; i++) {
            auto& p = pieces__[i];
            if (density__) {
                p.weight = weight.second + iw;
                for (int k = 0; k < p.nband; k++) {
                    weight.first[iw++] = jobs__[i]->weight[first__[i] + k];
                }
            }
            sphere.first[i]  = static_cast<int>(num_sphere);
            points.first[i]  = static_cast<int>(num_points);
            density.first[i] = static_cast<int>(num_density);
            num_sphere += p.nband * blocks(p.ngk);
            num_points += p.nband * blocks(p.nr);
            num_density += blocks(p.nr);
            pieces.first[i] = p;
        }
        std::pair<Rho_sum_kernel, int64_t> sum{};
        if (density__) {
            sum = rho.get(descr);
        }
        descr.send();

        auto transform = [&](int direction) {
            zc* p = buffer;
            for (int b : batches) {
                auto& plan = get_plan(box__, b);
                CALL_LIB(cufftSetWorkArea, (plan.handle, lib_memory));
                auto* data = reinterpret_cast<cufftDoubleComplex*>(p);
                timed("cufftExecZ2Z", b, [&]() { CALL_LIB(cufftExecZ2Z, (plan.handle, data, data, direction)); });
                stats_.num_fft_calls++;
                p += nr * b;
            }
        };

        CALL_CUDA(cudaMemsetAsync, (buffer, 0, sizeof(zc) * nr * num_box, stream_));
        run(Box_kernel<box_step::scatter>{pieces.second, sphere.second, n}, num_sphere);
        transform(CUFFT_INVERSE);
        if (density__) {
            run(Box_kernel<box_step::density>{pieces.second, density.second, n}, num_density);
            run(sum.first, sum.second);
        } else {
            run(Box_kernel<box_step::multiply>{pieces.second, points.second, n}, num_points);
            transform(CUFFT_FORWARD);
            run(Box_kernel<box_step::gather>{pieces.second, sphere.second, n}, num_sphere);
        }
        work_used_ = mark;
    }

    /* ------------------------------------------------------------------------------------------------------------ */
    /* eigen-value problems */

    int
    find_eig_method(int n__) const
    {
        if (eig_ != eig_auto) {
            return eig_;
        }
        /* The Jacobi solver is made for small sizes. On a GH200 20 matrices of n = 864 together are 2.8 times faster than
           one after another (28 of n = 600: 3.8 times), larger ones were not measured. */
        return n__ <= 32 ? eig_jacobi : (n__ <= 1536 ? eig_batched : eig_single);
    }

    /// Size to which a matrix is extended. Depends only on n, so that a job does not feel its neighbours.
    static int
    eig_size(int n__, int method__)
    {
        auto up = [n__](int m) { return (n__ + m - 1) / m * m; };
        if (method__ == eig_single) {
            return n__;
        }
        if (n__ <= 32) {
            return up(8);
        }
        return n__ <= 128 ? up(16) : up(32);
    }

    /// Work space on device and host in bytes.
    std::pair<size_t, size_t>
    get_eig_work(int method__, int size__, int batch__)
    {
        std::array<int, 3> const key{method__, size__, batch__};
        auto it = eig_work_.find(key);
        if (it == eig_work_.end()) {
            auto const start = std::chrono::steady_clock::now();
            std::pair<size_t, size_t> w{0, 0};
            if (method__ == eig_jacobi) {
                int lwork{0};
                CALL_LIB(cusolverDnZheevjBatched_bufferSize,
                         (solver_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, size__, nullptr, size__, nullptr,
                          &lwork, jacobi_params_, batch__));
                w.first = lwork * sizeof(cuDoubleComplex);
            } else if (method__ == eig_batched) {
                CALL_LIB(cusolverDnXsyevBatched_bufferSize,
                         (solver_, solver_params_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, size__, CUDA_C_64F,
                          nullptr, size__, CUDA_R_64F, nullptr, CUDA_C_64F, &w.first, &w.second, batch__));
            } else {
                CALL_LIB(cusolverDnXsyevd_bufferSize,
                         (solver_, solver_params_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, size__, CUDA_C_64F,
                          nullptr, size__, CUDA_R_64F, nullptr, CUDA_C_64F, &w.first, &w.second));
            }
            if (eig_work_.size() > 4096) {
                eig_work_.clear();
            }
            it = eig_work_.emplace(key, w).first;
            stats_.num_eig_queries++;
            stats_.seconds_eig_queries += seconds_since(start);
        }
        return it->second;
    }

    /// Estimate of the time of one call of the library in ms.
    /** Measured on a GH200 with random matrices (cuSOLVER of CUDA 13.4): the batched solver is not faster than one matrix
     *  after the other for up to three or four of them, and a larger batch costs almost nothing but a fixed time, which
     *  comes from the launches for each column. The jump at 128 belongs to the library. Only the choice of the batches
     *  depends on these numbers. */
    static double
    eig_time(int size__, int batch__)
    {
        struct Row
        {
            int n;
            double alone, fixed, each;
        };
        static constexpr std::array<Row, 13> table({{{32, 0.4, 0.4, 0.002},
                                                     {48, 0.55, 0.33, 0.0036},
                                                     {64, 0.7, 0.42, 0.0046},
                                                     {112, 1.2, 1.1, 0.0194},
                                                     {128, 1.35, 1.4, 0.031},
                                                     {144, 1.5, 4.8, 0.032},
                                                     {192, 1.95, 6.0, 0.054},
                                                     {224, 2.3, 7.0, 0.088},
                                                     {384, 4.27, 12.5, 0.313},
                                                     {576, 7.16, 23.5, 0.843},
                                                     {800, 10.5, 37.4, 1.69},
                                                     {1184, 18.5, 55, 4.7},
                                                     {1536, 28, 75, 10}}});
        size_t i{1};
        while (i + 1 < table.size() && size__ > table[i].n) {
            i++;
        }
        auto const& a  = table[i - 1];
        auto const& b  = table[i];
        double const x = std::max(0.0, static_cast<double>(size__ - a.n) / (b.n - a.n));
        auto mix       = [x](double u, double v) { return u + x * (v - u); };
        return std::min(batch__ * mix(a.alone, b.alone), mix(a.fixed, b.fixed) + batch__ * mix(a.each, b.each));
    }

    /// Matrices which the library gets together, all padded to the same size.
    struct Eig_group
    {
        int method;
        int size;
        int first;
        int count;
    };

    /// Sort the list and divide it into groups.
    /** All matrices of one size are in one group. In a step of the band solver every k-point has another number of new
     *  bands: many groups with few matrices. With merge__ neighbours are united and padded to the size of the largest one
     *  if this is faster according to eig_time(). */
    std::vector<Eig_group>
    eig_groups(std::vector<Heevd_job> const& jobs__, std::vector<int>& list__, bool again__) const
    {
        auto method = [&](int i) { return again__ ? static_cast<int>(eig_single) : find_eig_method(jobs__[i].n); };
        auto size   = [&](int i) { return eig_size(jobs__[i].n, method(i)); };
        std::stable_sort(list__.begin(), list__.end(), [&](int i, int j) {
            return std::pair<int, int>(method(i), size(i)) < std::pair<int, int>(method(j), size(j));
        });
        std::vector<Eig_group> groups;
        for (int k = 0; k < static_cast<int>(list__.size()); k++) {
            int const i = list__[k];
            if (groups.empty() || groups.back().size != size(i) || groups.back().method != method(i)) {
                groups.push_back({method(i), size(i), k, 0});
            }
            groups.back().count++;
        }
        if (!eig_merge_ || again__) {
            return groups;
        }
        /* best[i]: shortest time for the first i groups, the last batch begins with group from[i] */
        size_t const n = groups.size();
        std::vector<double> best(n + 1, 0);
        std::vector<size_t> from(n + 1, 0);
        for (size_t i = 1; i <= n; i++) {
            auto const& last = groups[i - 1];
            best[i]          = std::numeric_limits<double>::max();
            int count{0};
            for (size_t j = i; j-- > 0;) {
                count += groups[j].count;
                double const t = best[j] + eig_time(last.size, count);
                if (t < best[i]) {
                    best[i] = t;
                    from[i] = j;
                }
                if (last.method == eig_single) {
                    /* one matrix after the other: nothing to win */
                    break;
                }
            }
        }
        std::vector<Eig_group> merged;
        for (size_t i = n; i > 0; i = from[i]) {
            auto g  = groups[i - 1];
            g.first = groups[from[i]].first;
            g.count = groups[i - 1].first + groups[i - 1].count - g.first;
            merged.push_back(g);
        }
        std::reverse(merged.begin(), merged.end());
        return merged;
    }

    static char const*
    eig_name(int method__)
    {
        return method__ == eig_jacobi ? "zheevjBatched" : (method__ == eig_batched ? "XsyevBatched" : "Xsyevd");
    }

    /// Append everything that is known about a failure to the message of the job.
    static void
    describe_failure(Heevd_job& job__, char const* method__, int size__, int batch__, int stack__, int status__,
                     int library_error__, int info__, double const* w__, double const* norm__)
    {
        std::stringstream s;
        s << (job__.message.empty() ? "" : "; then ") << method__ << ", n = " << job__.n << ", with padding " << size__
          << ", batch " << batch__ << ", stack " << stack__ << ": ";
        if (status__ == eig_bad_input) {
            s << "the matrix contains infinite numbers or NaNs";
        } else if (library_error__) {
            s << "the call was refused with code " << library_error__;
        } else if (status__ != eig_failed) {
            s << "wrong status " << status__;
        } else {
            double sum{0};
            int num_bad{0};
            int num_wrong{0};
            for (int i = 0; i < job__.n; i++) {
                sum += w__[i];
                num_bad += !std::isfinite(w__[i]);
                num_wrong += (i > 0 && !(w__[i] >= w__[i - 1]));
            }
            s << "info " << info__ << ", " << num_bad << " eigen-values are not finite, " << num_wrong
              << " are not in order, sum - trace = " << sum - norm__[1];
        }
        s << ", norm of the matrix " << norm__[0];
        job__.message += s.str();
    }

    /// Solve the selected jobs, on request with the solver for single matrices and with rows and columns in reversed order.
    /** On return status is eig_ok, eig_bad_input or eig_failed; failures are described in message. */
    void
    run_eig(std::vector<Heevd_job>& jobs__, std::vector<int> list__, bool again__, std::vector<int>& status__,
            std::vector<int>& solver_info__)
    {
        if (list__.empty()) {
            return;
        }
        int const num = static_cast<int>(list__.size());
        auto const groups = this->eig_groups(jobs__, list__, again__);

        /* results of all jobs are fetched together: eigen-values, norms and traces, status, info of the solver */
        size_t num_eval{0};
        for (auto const& g : groups) {
            num_eval += static_cast<size_t>(g.size) * g.count;
        }
        size_t const result_bytes = (num_eval + 2 * num) * sizeof(double) + 2 * num * sizeof(int);
        char* const result        = static_cast<char*>(work_allocate(result_bytes));
        double* const w           = reinterpret_cast<double*>(result);
        double* const norm        = w + num_eval;
        int* const status         = reinterpret_cast<int*>(norm + 2 * num);
        int* const info           = status + num;
        /* error code of the library if it has refused the call; size of the batch */
        std::vector<int> library_error(num, 0);
        std::vector<int> batch(num, 0);
        std::vector<int> size(num, 0);
        std::vector<int> method(num, 0);
        /* host work space must live until the device is done, also if something below throws */
        struct Host_work
        {
            Backend_cuda& b;
            std::vector<std::unique_ptr<char[]>> list;
            bool in_use{true};
            ~Host_work()
            {
                if (in_use && !list.empty()) {
                    cudaStreamSynchronize(b.stream_);
                }
            }
        } host_work{*this, {}};

        size_t const mark = work_used_;
        size_t w_pos{0};
        size_t group{0};
        for (int first = 0; first < num;) {
            if (first == groups[group].first + groups[group].count) {
                group++;
            }
            int const n0   = groups[group].size;
            int const mth  = groups[group].method;
            int const last = groups[group].first + groups[group].count;
            /* a batch must fit into the work space; it is also kept below 2 GB and 32768 matrices as other users of
               the batched solver do */
            size_t const matrix_bytes = sizeof(zc) * n0 * n0;
            size_t const most         = std::max<size_t>(1, std::min<size_t>(INT_MAX / matrix_bytes, 32768));
            int count                 = static_cast<int>(std::min<size_t>(last - first, most));
            auto need                 = [&](int c) {
                size_t const solver = get_eig_work(mth, n0, mth == eig_single ? 1 : c).first;
                return aligned(matrix_bytes * c) + aligned(solver) +
                       aligned(Descriptors::bytes<Eig_item>(c) + Descriptors::bytes<int>(c + 1));
            };
            while (count > 1 && need(count) > work_left()) {
                count = (count + 1) / 2;
            }

            zc* const z          = static_cast<zc*>(work_allocate(matrix_bytes * count));
            auto const lwork     = get_eig_work(mth, n0, mth == eig_single ? 1 : count);
            void* const dev_work = work_allocate(std::max<size_t>(lwork.first, 16));
            /* the library may use it when the device comes to this call, therefore each call gets its own */
            auto new_host_work = [&]() {
                host_work.list.emplace_back(new char[std::max<size_t>(lwork.second, 16)]);
                return host_work.list.back().get();
            };

            Descriptors descr(*this, Descriptors::bytes<Eig_item>(count) + Descriptors::bytes<int>(count + 1));
            auto items  = descr.get<Eig_item>(count);
            auto prefix = descr.get<int>(count + 1);
            int64_t num_col{0};
            for (int i = 0; i < count; i++) {
                auto const& job = jobs__[list__[first + i]];
                Eig_item e;
                e.n             = job.n;
                e.size          = n0;
                e.reversed      = again__;
                e.lda           = job.lda;
                e.a             = dev(job.a);
                e.z             = z + static_cast<size_t>(n0) * n0 * i;
                e.w             = w + w_pos + static_cast<size_t>(n0) * i;
                e.solver_info   = info + first + i;
                e.status        = status + first + i;
                e.norm          = norm + 2 * (first + i);
                items.first[i]  = e;
                prefix.first[i] = static_cast<int>(num_col);
                num_col += job.n;
            }
            descr.send();

            run(Eig_scan_kernel{items.second}, count, Eig_scan_kernel::num_shared);
            run(Eig_pack_kernel{items.second, n0}, static_cast<int64_t>(count) * n0);

            auto* zz        = reinterpret_cast<cuDoubleComplex*>(z);
            double* const e = w + w_pos;
            int err{0};
            auto& stat =
                    stats_.eig[std::lower_bound(Backend_stats::eig_sizes.begin(), Backend_stats::eig_sizes.end(), n0) -
                               Backend_stats::eig_sizes.begin()];
            int const together = mth == eig_single ? 1 : count;
            stat.num_calls += count / together;
            stat.num_matrices += count;
            stat.num_alone += together == 1 ? count : 0;
            stat.largest             = std::max<int64_t>(stat.largest, together);
            auto const start_library = std::chrono::steady_clock::now();
            if (mth == eig_jacobi) {
                timed("cusolverDnZheevjBatched", count, [&]() {
                    err = cusolverDnZheevjBatched(solver_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n0, zz, n0,
                                                  e, static_cast<cuDoubleComplex*>(dev_work),
                                                  static_cast<int>(lwork.first / sizeof(cuDoubleComplex)), info + first,
                                                  jacobi_params_, count);
                });
            } else if (mth == eig_batched) {
                timed("cusolverDnXsyevBatched", count, [&]() {
                    err = cusolverDnXsyevBatched(solver_, solver_params_, CUSOLVER_EIG_MODE_VECTOR,
                                                 CUBLAS_FILL_MODE_LOWER, n0, CUDA_C_64F, z, n0, CUDA_R_64F, e,
                                                 CUDA_C_64F, dev_work, lwork.first, new_host_work(), lwork.second,
                                                 info + first, count);
                });
            } else {
                for (int i = 0; i < count && err == 0; i++) {
                    timed("cusolverDnXsyevd", 1, [&]() {
                        err = cusolverDnXsyevd(solver_, solver_params_, CUSOLVER_EIG_MODE_VECTOR,
                                               CUBLAS_FILL_MODE_LOWER, n0, CUDA_C_64F,
                                               z + static_cast<size_t>(n0) * n0 * i, n0, CUDA_R_64F,
                                               e + static_cast<size_t>(n0) * i, CUDA_C_64F, dev_work, lwork.first,
                                               new_host_work(), lwork.second, info + first + i);
                    });
                }
            }
            stats_.seconds_eig_library += seconds_since(start_library);
            if (err == 0) {
                run(Eig_check_kernel{items.second}, count);
                run(Eig_unpack_kernel{items.second, prefix.second, count}, num_col);
            } else {
                /* the call was refused: the matrices of these jobs are still intact */
                std::fill(library_error.begin() + first, library_error.begin() + first + count, err);
            }
            std::fill_n(batch.begin() + first, count, together);
            std::fill_n(size.begin() + first, count, n0);
            std::fill_n(method.begin() + first, count, mth);
            w_pos += static_cast<size_t>(n0) * count;
            first += count;
            work_used_ = mark;
        }

        double const waiting = stats_.seconds_waiting;
        char const* h        = this->fetch(result, result_bytes);
        stats_.seconds_eig_waiting += stats_.seconds_waiting - waiting;
        host_work.in_use    = false;
        double const* h_w   = reinterpret_cast<double const*>(h);
        double const* h_nrm = h_w + num_eval;
        int const* h_status = reinterpret_cast<int const*>(h_nrm + 2 * num);
        w_pos               = 0;
        for (int k = 0; k < num; k++) {
            int const i      = list__[k];
            auto& job        = jobs__[i];
            status__[i]      = h_status[k] == eig_ok && library_error[k] ? static_cast<int>(eig_failed) : h_status[k];
            solver_info__[i] = library_error[k] ? 0 : h_status[num + k];
            if (status__[i] == eig_ok) {
                job.eval.assign(h_w + w_pos, h_w + w_pos + job.n);
                /* degenerate values can be in the wrong order by a rounding error, see Eig_check_kernel; the values are
                   put in order, for the vectors this change is not larger than their error */
                std::sort(job.eval.begin(), job.eval.end());
            } else {
                describe_failure(job, again__ ? "Xsyevd in reversed order" : eig_name(method[k]), size[k], batch[k],
                                 num, status__[i], library_error[k], h_status[num + k], h_w + w_pos, h_nrm + 2 * k);
            }
            w_pos += size[k];
        }
    }

    /// Solve a matrix on the host which both solvers of cuSOLVER have refused. Returns false if this fails, too.
    /** cuSOLVER sometimes does not converge for finite Hermitian matrices of crystals with high symmetry (info > 0), for
     *  which LAPACK has no difficulty. The matrix of a failed job was not touched, so it is still the original one. */
    bool
    solve_on_host(Heevd_job& job__)
    {
        size_t const n   = job__.n;
        size_t const lda = job__.lda;
        /* rows behind n belong to somebody else, they go back as they came */
        std::vector<complex_t> a(lda * (n - 1) + n);
        copy_and_wait(a.data(), job__.a, a.size() * sizeof(complex_t), cudaMemcpyDeviceToHost);
        std::vector<complex_t> matrix(n * n);
        double norm[2] = {0, 0};
        for (size_t j = 0; j < n; j++) {
            std::copy_n(&a[lda * j], n, &matrix[n * j]);
            for (size_t i = 0; i < j; i++) {
                norm[0] += 2 * std::norm(a[i + lda * j]);
            }
            double const d = a[j + lda * j].real();
            norm[0] += d * d;
            norm[1] += d;
        }
        norm[0] = std::sqrt(norm[0]);

        Heevd_job h;
        h.n   = job__.n;
        h.lda = job__.lda;
        h.a   = a.data();
        heevd_host(h);
        bool const ok = h.info == 0 && good_eigen_values(h.eval.data(), h.n, norm[0], norm[1]);
        if (!ok) {
            describe_failure(job__, "LAPACK on the host", h.n, 1, 1, eig_failed, 0, h.info, h.eval.data(), norm);
            return false;
        }
        /* for a report to the authors of the library; half of the files are left for matrices which nobody can solve */
        save_failed_matrix(matrix, h.n, "upper triangle is used; solved by LAPACK on the host after: " + job__.message,
                           10);
        std::sort(h.eval.begin(), h.eval.end());
        job__.eval = std::move(h.eval);
        copy_and_wait(job__.a, a.data(), a.size() * sizeof(complex_t), cudaMemcpyHostToDevice);
        return true;
    }

    /* ------------------------------------------------------------------------------------------------------------ */
    /* setup */

    void
    release() noexcept
    {
        cudaSetDevice(device_);
        if (stream_) {
            cudaStreamSynchronize(stream_);
        }
        if (urgent_) {
            cudaStreamSynchronize(urgent_);
            cudaStreamDestroy(urgent_);
        }
        if (handover_) {
            cudaEventDestroy(handover_);
        }
        for (auto& e : extra_) {
            if (e.stream) {
                cudaStreamSynchronize(e.stream);
            }
            if (e.blas) {
                cublasDestroy(e.blas);
            }
            if (e.done) {
                cudaEventDestroy(e.done);
            }
            if (e.stream) {
                cudaStreamDestroy(e.stream);
            }
        }
        if (extra_start_) {
            cudaEventDestroy(extra_start_);
        }
        for (auto& m : marks_) {
            cudaEventDestroy(m.begin);
            cudaEventDestroy(m.end);
        }
        if (last_end_) {
            cudaEventDestroy(last_end_);
        }
        for (auto& e : plans_) {
            cufftDestroy(e.second.handle);
        }
        if (blas_) {
            cublasDestroy(blas_);
        }
        if (jacobi_params_) {
            cusolverDnDestroySyevjInfo(jacobi_params_);
        }
        if (solver_params_) {
            cusolverDnDestroyParams(solver_params_);
        }
        if (solver_) {
            cusolverDnDestroy(solver_);
        }
        for (auto e : segment_event_) {
            if (e) {
                cudaEventDestroy(e);
            }
        }
        if (stream_) {
            cudaStreamDestroy(stream_);
        }
        if (ring_) {
            cudaFreeHost(ring_);
        }
        if (results_) {
            cudaFreeHost(results_);
        }
        if (tables_) {
            cudaFree(tables_);
        }
        if (block_) {
            cudaFree(block_);
        }
    }

    /// Tables of all one-dimensional transforms.
    void
    make_tables()
    {
        /* a line of n points needs n roots and n indices */
        size_t const num_points = static_cast<size_t>(fft_max_size) * (fft_max_size + 1) / 2;
        size_t const bytes_line = aligned(sizeof(Fft_line) * (fft_max_size + 1));
        size_t const bytes_root = aligned(sizeof(zc) * num_points);
        size_t const bytes_used = bytes_line + bytes_root + aligned(sizeof(int) * num_points);
        /* the last element is zero */
        size_t const bytes = bytes_used + aligned(sizeof(zc));
        CALL_CUDA(cudaMalloc, (&tables_, bytes));

        std::unique_ptr<zc[]> host(new zc[bytes / sizeof(zc)]());
        char* const h        = reinterpret_cast<char*>(host.get());
        char* const d        = static_cast<char*>(tables_);
        auto* const line     = reinterpret_cast<Fft_line*>(h);
        auto* const root     = reinterpret_cast<zc*>(h + bytes_line);
        auto* const index    = reinterpret_cast<int*>(h + bytes_line + bytes_root);
        auto* const dev_root = reinterpret_cast<zc*>(d + bytes_line);
        auto* const dev_idx  = reinterpret_cast<int*>(d + bytes_line + bytes_root);

        lines_ = static_cast<Fft_line const*>(tables_);
        zero_  = reinterpret_cast<zc const*>(d + bytes_used);
        line_stages_.assign(fft_max_size + 1, 0);
        size_t pos{0};
        for (int n = 1; n <= fft_max_size; n++) {
            auto const radix = find_radices(n);
            if (radix.empty()) {
                continue;
            }
            line_stages_[n]    = static_cast<int>(radix.size());
            line[n].n          = n;
            line[n].num_stages = static_cast<int>(radix.size());
            int length         = n;
            for (size_t i = 0; i < radix.size(); i++) {
                int const m      = length / radix[i];
                line[n].stage[i] = Fft_stage{radix[i], length, m, n / length, n / radix[i], reciprocal(m)};
                length           = m;
            }
            line[n].w     = dev_root + pos;
            line[n].index = dev_idx + pos;
            for (int k = 0; k < n; k++) {
                /* measure the angle from the nearest multiple of pi / 2: smallest rounding error */
                int const quarter = (8 * k / n + 1) / 2;
                double const a    = 3.14159265358979323846 * (8 * k - 2 * quarter * n) / (4.0 * n);
                double const c    = std::cos(a);
                double const s    = std::sin(a);
                switch (quarter % 4) {
                    case 0: {
                        root[pos + k] = zc{c, s};
                        break;
                    }
                    case 1: {
                        root[pos + k] = zc{-s, c};
                        break;
                    }
                    case 2: {
                        root[pos + k] = zc{-c, -s};
                        break;
                    }
                    default: {
                        root[pos + k] = zc{s, -c};
                        break;
                    }
                }
                /* position -> frequency */
                int len    = n;
                int rest   = k;
                int factor = 1;
                int freq   = 0;
                for (int r : radix) {
                    len /= r;
                    freq += factor * (rest / len);
                    rest %= len;
                    factor *= r;
                }
                index[pos + k] = freq;
            }
            pos += n;
        }
        CALL_CUDA(cudaMemcpyAsync, (tables_, h, bytes, cudaMemcpyHostToDevice, stream_));
        this->wait();
    }

    void
    setup(double share__)
    {
        fft_       = env_choice("SIRIUS_STACKED_FFT", {"native", "cufft", "lines", "planes", "planes_general"});
        gemm_      = env_choice("SIRIUS_STACKED_GEMM", {"auto", "native", "cublas", "cublas_batched"});
        gemm_tile_ =
                env_choice("SIRIUS_STACKED_GEMM_TILE", {"32x32x32", "64x32x32", "64x64x32", "64x64x32r8", "64x64x16",
                                                        "32x32x64", "32x32x32simple", "tensor64x64", "tensor64x32"});
        eig_       = env_choice("SIRIUS_STACKED_EIG", {"auto", "jacobi", "batched", "single"});
        eig_merge_ = env_choice("SIRIUS_STACKED_EIG_MERGE", {"1", "0"}) == 0;
        check_     = env_choice("SIRIUS_STACKED_CHECK", {"0", "1"}) == 1;
        profile_   = env_choice("SIRIUS_STACKED_PROFILE", {"0", "1"}) == 1;
        times_     = env_choice("SIRIUS_STACKED_TIMES", {"1", "0"}) == 0;
        /* the time of our kernel exceeds that of cuBLAS (faster, but one launch for each product) from here on; for the
           kernel with tensor cores this is an estimate */
        gemm_large_ = 1e6 * env_number("SIRIUS_STACKED_GEMM_LARGE", gemm_tensor() ? 400 : 100);
        plane_rows_ = 1 << env_choice("SIRIUS_STACKED_FFT_ROWS", {"1", "2", "4"});
        fft_chunk_  = env_megabytes("SIRIUS_STACKED_FFT_CHUNK", size_t(2048) << 20);
        /* the queue is emptied to measure the time of a product */
        gemm_streams_ = profile_ ? 1 : static_cast<int>(env_number("SIRIUS_STACKED_GEMM_STREAMS", 4));
        if (gemm_streams_ < 1 || gemm_streams_ > 16) {
            throw std::runtime_error("stacked engine: SIRIUS_STACKED_GEMM_STREAMS must be a number from 1 to 16");
        }

        if (!have_cuda_device()) {
            throw std::runtime_error("stacked engine: no CUDA device");
        }
        CALL_CUDA(cudaGetDevice, (&device_));
        CALL_CUDA(cudaSetDevice, (device_));
        CALL_CUDA(cudaDeviceGetAttribute, (&max_shared_, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_));
        if (gemm_tensor()) {
            int major{0};
            CALL_CUDA(cudaDeviceGetAttribute, (&major, cudaDevAttrComputeCapabilityMajor, device_));
            if (major < 8) {
                throw std::runtime_error(
                        "stacked engine: the device has no tensor cores for double precision, choose another "
                        "SIRIUS_STACKED_GEMM_TILE");
            }
        }
        CALL_CUDA(cudaStreamCreateWithFlags, (&stream_, cudaStreamNonBlocking));
        for (auto& e : segment_event_) {
            CALL_CUDA(cudaEventCreateWithFlags, (&e, cudaEventDisableTiming));
        }
        CALL_CUDA(cudaEventCreateWithFlags, (&last_end_, cudaEventDefault));
        CALL_LIB(cublasCreate, (&blas_));
        CALL_LIB(cublasSetStream, (blas_, stream_));
        CALL_CUDA(cudaEventCreateWithFlags, (&extra_start_, cudaEventDisableTiming));
        extra_.resize(gemm_streams_ - 1);
        for (auto& e : extra_) {
            CALL_CUDA(cudaStreamCreateWithFlags, (&e.stream, cudaStreamNonBlocking));
            CALL_CUDA(cudaEventCreateWithFlags, (&e.done, cudaEventDisableTiming));
            CALL_LIB(cublasCreate, (&e.blas));
            CALL_LIB(cublasSetStream, (e.blas, e.stream));
        }
        CALL_LIB(cusolverDnCreate, (&solver_));
        if (env_choice("SIRIUS_STACKED_PRIORITY", {"0", "1"}) == 1) {
            /* the number is clamped to the highest priority which the device has */
            CALL_CUDA(cudaStreamCreateWithPriority, (&urgent_, cudaStreamNonBlocking, -100));
            CALL_CUDA(cudaEventCreateWithFlags, (&handover_, cudaEventDisableTiming));
        }
        CALL_LIB(cusolverDnSetStream, (solver_, urgent_ ? urgent_ : stream_));
        CALL_LIB(cusolverDnCreateParams, (&solver_params_));
        CALL_LIB(cusolverDnCreateSyevjInfo, (&jacobi_params_));
        CALL_LIB(cusolverDnXsyevjSetSortEig, (jacobi_params_, 1));

        void* p{nullptr};
        size_t const segment = size_t(8) << 20;
        CALL_CUDA(cudaMallocHost, (&p, segment * num_segments_));
        ring_         = static_cast<char*>(p);
        segment_size_ = segment;
        make_tables();

        size_t free{0};
        size_t total{0};
        CALL_CUDA(cudaMemGetInfo, (&free, &total));
        /* a second backend does not find the memory of the first one free */
        size_t const given = env_megabytes("SIRIUS_STACKED_GPU_MEMORY", 0);
        size_t size        = given ? static_cast<size_t>(given * share__)
                                   : std::min(free / 100 * 85, static_cast<size_t>(total / 100 * 85 * share__));
        size               = size / memory_alignment * memory_alignment;
        CALL_CUDA(cudaMalloc, (&p, size));
        block_ = static_cast<char*>(p);
        /* cudaMalloc aligns to 256 bytes at least, but this is not promised */
        size_t const shift = aligned(reinterpret_cast<uintptr_t>(block_)) - reinterpret_cast<uintptr_t>(block_);
        char* const begin  = block_ + shift;
        size -= std::min(size, shift);

        size_t const work    = env_megabytes("SIRIUS_STACKED_GPU_WORK", std::min(size / 4, size_t(4096) << 20));
        size_t const spheres = aligned(size / 64);
        work_                = begin;
        work_size_           = aligned(std::min(work, size / 2));
        spheres_memory_      = Arena(begin + work_size_, spheres);
        user_                = Arena(begin + work_size_ + spheres, size - work_size_ - spheres);
        if (check_) {
            CALL_CUDA(cudaMemsetAsync, (work_, 0xff, work_size_, stream_));
        }
    }

  public:
    explicit Backend_cuda(double share__)
    {
        try {
            this->setup(share__);
            if (gemm_tensor() && (gemm_ == gemm_auto || gemm_ == gemm_native)) {
                this->check_tensor_products();
            }
        } catch (...) {
            this->release();
            throw;
        }
    }

    ~Backend_cuda() override
    {
        this->print_profile();
        this->release();
    }

    Backend_cuda(Backend_cuda const&) = delete;
    Backend_cuda&
    operator=(Backend_cuda const&) = delete;

    std::string
    name() const override
    {
        return "cuda";
    }

    void*
    allocate(size_t bytes__) override
    {
        if (bytes__ == 0) {
            return nullptr;
        }
        Entry entry(*this);
        void* p = user_.allocate(bytes__);
        if (!p) {
            throw std::bad_alloc();
        }
        if (check_) {
            CALL_CUDA(cudaMemsetAsync, (p, 0xff, bytes__, stream_));
        }
        stats_.bytes_allocated = user_.used();
        stats_.bytes_peak      = std::max(stats_.bytes_peak, stats_.bytes_allocated);
        return p;
    }

    void
    deallocate(void* ptr__) noexcept override
    {
        if (!ptr__) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        size_t const size = user_.deallocate(ptr__);
        if (size) {
            drop_spheres(ptr__, size);
            cudaSetDevice(device_);
            poison(ptr__, size);
        }
        stats_.bytes_allocated = user_.used();
    }

    size_t
    available() const override
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return user_.available();
    }

    void
    copy_to_device(void* dst__, void const* src__, size_t bytes__) override
    {
        if (bytes__ == 0) {
            return;
        }
        Entry entry(*this, work_t::transfer, 1);
        check_pointer(dst__, bytes__, "destination of a copy");
        drop_spheres(dst__, bytes__);
        stats_.num_copies++;
        stats_.bytes_to_device += bytes__;
        if (bytes__ <= segment_size_ / 4) {
            /* small arrays do not stop the host */
            char* h = ring_allocate(bytes__);
            std::memcpy(h, src__, bytes__);
            CALL_CUDA(cudaMemcpyAsync, (dst__, h, bytes__, cudaMemcpyHostToDevice, stream_));
        } else {
            copy_and_wait(dst__, src__, bytes__, cudaMemcpyHostToDevice);
        }
    }

    void
    copy_to_host(void* dst__, void const* src__, size_t bytes__) override
    {
        if (bytes__ == 0) {
            return;
        }
        Entry entry(*this, work_t::transfer, 1);
        check_pointer(src__, bytes__, "source of a copy");
        stats_.num_copies++;
        stats_.bytes_to_host += bytes__;
        copy_and_wait(dst__, src__, bytes__, cudaMemcpyDeviceToHost);
    }

    void
    zero(void* ptr__, size_t bytes__) override
    {
        if (bytes__ == 0) {
            return;
        }
        Entry entry(*this);
        check_pointer(ptr__, bytes__, "array");
        drop_spheres(ptr__, bytes__);
        CALL_CUDA(cudaMemsetAsync, (ptr__, 0, bytes__, stream_));
        stats_.num_device_calls++;
    }

    void
    discard(void* ptr__, size_t bytes__) override
    {
        if (check_ && bytes__) {
            Entry entry(*this);
            check_pointer(ptr__, bytes__, "array");
            drop_spheres(ptr__, bytes__);
            poison(ptr__, bytes__);
        }
    }

    void
    apply_local(std::vector<Local_job> const& jobs__) override
    {
        Entry entry(*this, work_t::local, jobs__.size());
        stats_.num_jobs += jobs__.size();
        std::vector<Band_job> jobs;
        jobs.reserve(jobs__.size());
        for (auto const& e : jobs__) {
            entry.flops += 2 * fft_flops(e.box) * e.nspin * e.nvec;
            jobs.push_back({e.box,
                            e.ngk,
                            e.nvec,
                            e.nspin,
                            e.box_index,
                            e.ekin,
                            e.v,
                            e.psi,
                            e.ld_psi,
                            e.hpsi,
                            e.ld_hpsi,
                            nullptr,
                            {nullptr, nullptr, nullptr, nullptr}});
        }
        run_bands(jobs, false);
    }

    void
    add_density(std::vector<Density_job> const& jobs__) override
    {
        Entry entry(*this, work_t::density, jobs__.size());
        stats_.num_jobs += jobs__.size();
        std::vector<Band_job> jobs;
        jobs.reserve(jobs__.size());
        for (auto const& e : jobs__) {
            entry.flops += fft_flops(e.box) * e.nspin * e.nvec;
            if (static_cast<int>(e.weight.size()) < e.nvec) {
                throw std::invalid_argument("stacked engine: not enough weights for the density");
            }
            jobs.push_back({e.box,
                            e.ngk,
                            e.nvec,
                            e.nspin,
                            e.box_index,
                            nullptr,
                            {nullptr, nullptr, nullptr, nullptr},
                            e.psi,
                            e.ld_psi,
                            nullptr,
                            0,
                            e.weight.data(),
                            e.rho});
        }
        run_bands(jobs, true);
    }

    /// True if our kernel for products uses the tensor cores.
    bool
    gemm_tensor() const
    {
        return gemm_tile_ >= 7;
    }

    static Gemm_item
    gemm_item(Gemm_job const& e__)
    {
        Gemm_item g;
        g.m         = e__.m;
        g.n         = e__.n;
        g.k         = e__.alpha == complex_t(0, 0) ? 0 : e__.k;
        g.conj_a    = e__.op_a == 'C';
        g.conj_b    = e__.op_b == 'C';
        g.overwrite = e__.beta == complex_t(0, 0);
        g.lda       = e__.lda;
        g.ldb       = e__.ldb;
        g.ldc       = e__.ldc;
        g.alpha     = zc{e__.alpha.real(), e__.alpha.imag()};
        g.beta      = zc{e__.beta.real(), e__.beta.imag()};
        g.a         = dev(e__.a);
        g.b         = dev(e__.b);
        g.c         = dev(e__.c);
        return g;
    }

    /// All products of the list in one launch.
    template <typename K>
    void
    gemm_native_kernel(std::vector<Gemm_job const*> const& jobs__)
    {
        int const n = static_cast<int>(jobs__.size());
        Descriptors descr(*this, Descriptors::bytes<Gemm_item>(n) + Descriptors::bytes<int>(n + 1));
        auto items  = descr.get<Gemm_item>(n);
        auto prefix = descr.get<int>(n + 1);
        int64_t num_blocks{0};
        for (int i = 0; i < n; i++) {
            auto const& e = *jobs__[i];
            items.first[i]  = gemm_item(e);
            prefix.first[i] = static_cast<int>(num_blocks);
            num_blocks += K::num_blocks(e.m, e.n);
        }
        descr.send();
        run(K{items.second, prefix.second, n}, num_blocks, K::num_shared);
    }

    /// The same with the tensor cores: one launch for the products and one for the sums which were cut into pieces.
    /** More launches are made only if the pieces need more memory than there is for intermediate results. */
    template <typename K>
    void
    gemm_tensor_kernel(std::vector<Gemm_job const*> const& jobs__)
    {
        size_t const limit = work_left() / 2 / sizeof(zc);
        for (size_t first = 0; first < jobs__.size();) {
            /* elements for the pieces */
            size_t num_elements{0};
            size_t last = first;
            for (; last < jobs__.size(); last++) {
                auto const g     = gemm_item(*jobs__[last]);
                int const parts  = gemm_num_parts(g.m, g.n, g.k);
                size_t const add = parts > 1 ? static_cast<size_t>(g.m) * g.n * parts : 0;
                if (last > first && num_elements + add > limit) {
                    break;
                }
                num_elements += add;
            }
            int const n       = static_cast<int>(last - first);
            size_t const mark = work_used_;
            Descriptors descr(*this, 2 * Descriptors::bytes<Gemm_tensor_item>(n) + 2 * Descriptors::bytes<int>(n + 1));
            zc* sums        = num_elements ? static_cast<zc*>(work_allocate(num_elements * sizeof(zc))) : nullptr;
            auto items      = descr.get<Gemm_tensor_item>(n);
            auto prefix     = descr.get<int>(n + 1);
            auto sum_items  = descr.get<Gemm_tensor_item>(n);
            auto sum_prefix = descr.get<int>(n + 1);
            int64_t num_blocks{0};
            int64_t num_sum_blocks{0};
            int num_sums{0};
            for (int i = 0; i < n; i++) {
                Gemm_tensor_item t;
                t.g             = gemm_item(*jobs__[first + i]);
                t.num_parts     = gemm_num_parts(t.g.m, t.g.n, t.g.k);
                t.part          = 4 * num_tiles(num_tiles(t.g.k, t.num_parts), 4);
                t.sums          = nullptr;
                prefix.first[i] = static_cast<int>(num_blocks);
                num_blocks += K::num_blocks(t.g.m, t.g.n, t.num_parts);
                if (t.num_parts > 1) {
                    t.sums = sums;
                    sums += static_cast<size_t>(t.g.m) * t.g.n * t.num_parts;
                    sum_items.first[num_sums]    = t;
                    sum_prefix.first[num_sums++] = static_cast<int>(num_sum_blocks);
                    num_sum_blocks += Gemm_sum_kernel::num_blocks(t.g.m, t.g.n);
                }
                items.first[i] = t;
            }
            descr.send();
            run(K{items.second, prefix.second, n}, num_blocks, K::num_shared);
            run(Gemm_sum_kernel{sum_items.second, sum_prefix.second, num_sums}, num_sum_blocks);
            /* later launches of this stream may overwrite it */
            work_used_ = mark;
            first      = last;
        }
    }

    /// Products of equal shape in one call of the library.
    void
    gemm_library_batched(std::vector<Gemm_job const*> const& jobs__)
    {
        using shape_key = std::tuple<char, char, int, int, int, int, int, int, double, double, double, double>;
        std::map<shape_key, std::vector<Gemm_job const*>> shapes;
        for (auto const* e : jobs__) {
            shapes[shape_key(e->op_a, e->op_b, e->m, e->n, e->k, e->lda, e->ldb, e->ldc, e->alpha.real(),
                             e->alpha.imag(), e->beta.real(), e->beta.imag())]
                    .push_back(e);
        }
        for (auto const& kv : shapes) {
            auto const& list = kv.second;
            auto const& e    = *list[0];
            size_t const n   = list.size();
            Descriptors descr(*this, 3 * Descriptors::bytes<void*>(n));
            auto a = descr.get<cuDoubleComplex const*>(n);
            auto b = descr.get<cuDoubleComplex const*>(n);
            auto c = descr.get<cuDoubleComplex*>(n);
            for (size_t i = 0; i < n; i++) {
                a.first[i] = reinterpret_cast<cuDoubleComplex const*>(list[i]->a);
                b.first[i] = reinterpret_cast<cuDoubleComplex const*>(list[i]->b);
                c.first[i] = reinterpret_cast<cuDoubleComplex*>(list[i]->c);
            }
            descr.send();
            auto const al = make_cuDoubleComplex(e.alpha.real(), e.alpha.imag());
            auto const be = make_cuDoubleComplex(e.beta.real(), e.beta.imag());
            timed("cublasZgemmBatched", n, [&]() {
                CALL_LIB(cublasZgemmBatched, (blas_, e.op_a == 'C' ? CUBLAS_OP_C : CUBLAS_OP_N,
                                              e.op_b == 'C' ? CUBLAS_OP_C : CUBLAS_OP_N, e.m, e.n, e.k, &al, a.second,
                                              e.lda, b.second, e.ldb, &be, c.second, e.ldc, static_cast<int>(n)));
            });
        }
    }

    /// All products of the list in one launch of our kernel.
    void
    gemm_native_kernel(std::vector<Gemm_job const*> const& jobs__)
    {
        if (jobs__.empty()) {
            return;
        }
        /* the choice is the same for all jobs of a run */
        switch (gemm_tile_) {
            case 1: {
                gemm_native_kernel<Gemm_kernel<64, 32, 32>>(jobs__);
                break;
            }
            case 2: {
                gemm_native_kernel<Gemm_kernel<64, 64, 32>>(jobs__);
                break;
            }
            case 3: {
                gemm_native_kernel<Gemm_kernel<64, 64, 32, 8, 4>>(jobs__);
                break;
            }
            case 4: {
                gemm_native_kernel<Gemm_kernel<64, 64, 16>>(jobs__);
                break;
            }
            case 5: {
                gemm_native_kernel<Gemm_kernel<32, 32, 64>>(jobs__);
                break;
            }
            case 6: {
                gemm_native_kernel<Gemm_kernel<32, 32, 32, 4, 4, false>>(jobs__);
                break;
            }
            case 7: {
                gemm_tensor_kernel<Gemm_tensor_kernel<64, 64>>(jobs__);
                break;
            }
            case 8: {
                gemm_tensor_kernel<Gemm_tensor_kernel<64, 32>>(jobs__);
                break;
            }
            default: {
                gemm_native_kernel<Gemm_kernel<>>(jobs__);
            }
        }
    }

    /// One product in one call of the library.
    void
    gemm_library(cublasHandle_t blas__, Gemm_job const& e__)
    {
        auto const al = make_cuDoubleComplex(e__.alpha.real(), e__.alpha.imag());
        auto const be = make_cuDoubleComplex(e__.beta.real(), e__.beta.imag());
        timed("cublasZgemm", 1, [&]() {
            CALL_LIB(cublasZgemm,
                     (blas__, e__.op_a == 'C' ? CUBLAS_OP_C : CUBLAS_OP_N, e__.op_b == 'C' ? CUBLAS_OP_C : CUBLAS_OP_N,
                      e__.m, e__.n, e__.k, &al, reinterpret_cast<cuDoubleComplex const*>(e__.a), e__.lda,
                      reinterpret_cast<cuDoubleComplex const*>(e__.b), e__.ldb, &be,
                      reinterpret_cast<cuDoubleComplex*>(e__.c), e__.ldc));
        });
    }

    /// Small products in one launch of our kernel and, at the same time, the large ones one by one in several streams.
    /** One product of a few hundred million operations does not fill the device: most of its time is the latency of a
     *  launch. The products of a list do not depend on each other. The stream which runs a product has no influence on
     *  the bits of the result. */
    void
    gemm_streams(std::vector<Gemm_job const*> const& native__, std::vector<Gemm_job const*> const& library__)
    {
        auto num_op = [](Gemm_job const* e) { return 8.0 * e->m * e->n * e->k; };

        int const num_parts = static_cast<int>(library__.size()) + (native__.empty() ? 0 : 1);
        int const num_extra = std::min(static_cast<int>(extra_.size()), num_parts - 1);
        if (num_extra <= 0) {
            gemm_native_kernel(native__);
            for (auto const* e : library__) {
                gemm_library(blas_, *e);
            }
            return;
        }
        /* load of the streams in operations of the library; the first one is the main stream */
        std::vector<double> load(num_extra + 1, 0);
        for (auto const* e : native__) {
            /* our kernel is about five times slower, but not with tensor cores */
            load[0] += (gemm_tensor() ? 1 : 5) * num_op(e);
        }
        /* the longest products first, each goes to the stream with the least work */
        auto library = library__;
        std::stable_sort(library.begin(), library.end(),
                         [&](Gemm_job const* a, Gemm_job const* b) { return num_op(a) > num_op(b); });
        try {
            /* what was queued before may produce the input */
            CALL_CUDA(cudaEventRecord, (extra_start_, stream_));
            for (int i = 0; i < num_extra; i++) {
                CALL_CUDA(cudaStreamWaitEvent, (extra_[i].stream, extra_start_, 0));
            }
            gemm_native_kernel(native__);
            for (auto const* e : library) {
                int const i = static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
                gemm_library(i == 0 ? blas_ : extra_[i - 1].blas, *e);
                /* the time of a launch is worth so many operations */
                load[i] += num_op(e) + 5e8;
            }
            /* later work of the main stream may need the results */
            for (int i = 0; i < num_extra; i++) {
                CALL_CUDA(cudaEventRecord, (extra_[i].done, extra_[i].stream));
                CALL_CUDA(cudaStreamWaitEvent, (stream_, extra_[i].done, 0));
            }
        } catch (...) {
            /* nothing may run on when the caller releases the arrays */
            for (auto& e : extra_) {
                cudaStreamSynchronize(e.stream);
            }
            throw;
        }
    }

    /// Compare the kernel with tensor cores with the ordinary one before anything is calculated with it.
    /** It takes a few milliseconds. The results of a product in the list and alone must have the same bits. */
    void
    check_tensor_products()
    {
        Entry entry(*this);
        auto const stats = stats_;
        struct Shape
        {
            char op_a, op_b;
            int m, n, k;
        };
        std::vector<Shape> const shapes({{'C', 'N', 1, 1, 1},
                                         {'N', 'N', 9, 3, 5},
                                         {'C', 'C', 7, 8, 32},
                                         {'N', 'C', 16, 33, 31},
                                         {'C', 'N', 8, 17, 130},
                                         {'N', 'N', 300, 20, 60},
                                         {'C', 'N', 65, 40, 257},
                                         {'C', 'N', 24, 64, 767},
                                         {'C', 'N', 48, 48, 768},
                                         {'C', 'N', 70, 45, 1501}});
        size_t num_in{0};
        size_t num_out{0};
        for (auto const& e : shapes) {
            num_in = std::max(num_in, static_cast<size_t>(std::max(e.m, e.n)) * e.k + shapes.size());
            num_out += static_cast<size_t>(e.m) * e.n;
        }
        Descriptors descr(*this, Descriptors::bytes<complex_t>(num_in));
        auto input = descr.get<complex_t>(num_in);
        std::mt19937 rng(1);
        for (size_t i = 0; i < num_in; i++) {
            input.first[i] = complex_t(rng() / 4294967296.0 - 0.5, rng() / 4294967296.0 - 0.5);
        }
        descr.send();
        auto* const output = static_cast<complex_t*>(work_allocate(3 * num_out * sizeof(complex_t)));
        for (int version : {0, 1, 2}) {
            /* once without and once with old values */
            for (complex_t beta : {complex_t(0, 0), complex_t(0.5, -2)}) {
                std::vector<Gemm_job> jobs;
                size_t pos = version * num_out;
                for (auto const& e : shapes) {
                    Gemm_job j;
                    j.op_a  = e.op_a;
                    j.op_b  = e.op_b;
                    j.m     = e.m;
                    j.n     = e.n;
                    j.k     = e.k;
                    j.alpha = complex_t(-1, 0.25);
                    j.beta  = beta;
                    j.a     = input.second;
                    j.lda   = e.op_a == 'C' ? e.k : e.m;
                    j.b     = input.second + jobs.size();
                    j.ldb   = e.op_b == 'C' ? e.n : e.k;
                    j.c     = output + pos;
                    j.ldc   = e.m;
                    pos += static_cast<size_t>(e.m) * e.n;
                    jobs.push_back(j);
                }
                std::vector<Gemm_job const*> list;
                for (auto const& j : jobs) {
                    list.push_back(&j);
                }
                if (version == 0) {
                    gemm_native_kernel<Gemm_kernel<>>(list);
                } else if (version == 1) {
                    gemm_native_kernel(list);
                } else {
                    for (auto const* j : list) {
                        gemm_native_kernel(std::vector<Gemm_job const*>({j}));
                    }
                }
            }
        }
        std::stringstream wrong;
        auto const* r = reinterpret_cast<complex_t const*>(this->fetch(output, 3 * num_out * sizeof(complex_t)));
        for (auto const& e : shapes) {
            size_t const size = static_cast<size_t>(e.m) * e.n;
            double diff{0};
            for (size_t i = 0; i < size; i++) {
                double const d = std::abs(r[i] - r[i + num_out]);
                diff           = std::max(diff, d <= 1e300 ? d : 1e300);
            }
            bool const same = !std::memcmp(r + num_out, r + 2 * num_out, size * sizeof(complex_t));
            if (diff > 2e-15 * (e.k + 10) || !same) {
                wrong << "; " << e.op_a << e.op_b << " " << e.m << " x " << e.n << " x " << e.k
                      << ": difference to the ordinary kernel " << diff << ", " << (same ? "the same" : "other")
                      << " bits alone";
            }
            r += size;
        }
        if (!wrong.str().empty()) {
            throw std::runtime_error("stacked engine: matrix products with tensor cores are wrong, choose another "
                                     "SIRIUS_STACKED_GEMM_TILE" +
                                     wrong.str());
        }
        stats_ = stats;
        kernel_time_.clear();
    }

    /// Our kernel for small products, cuBLAS for large ones.
    /** The result of a job must not depend on the other jobs, therefore the choice is made by the size of the job alone
     *  and cuBLAS gets large products one by one: it returns the same bits for the same call on the same type of
     *  device, but nothing is promised for the same product in batches of different length. */
    void
    gemm(std::vector<Gemm_job> const& jobs__) override
    {
        Entry entry(*this, !jobs__.empty() && jobs__[0].op_a == 'C' ? work_t::overlap : work_t::rotate, jobs__.size());
        stats_.num_jobs += jobs__.size();

        std::vector<Gemm_job const*> library;
        std::vector<Gemm_job const*> native;

        for (auto const& e : jobs__) {
            for (char op : {e.op_a, e.op_b}) {
                if (op != 'N' && op != 'C') {
                    throw std::invalid_argument("stacked engine: wrong operation in gemm");
                }
            }
            bool const ca = (e.op_a == 'C');
            bool const cb = (e.op_b == 'C');
            check_matrix(e.c, e.ldc, e.m, e.n, "matrix C");
            if (e.k < 0) {
                throw std::invalid_argument("stacked engine: negative size of a matrix product");
            }
            if (e.m == 0 || e.n == 0) {
                continue;
            }
            bool const empty = (e.k == 0 || e.alpha == complex_t(0, 0));
            entry.flops += empty ? 0 : 8.0 * e.m * e.n * e.k;
            if (!empty) {
                check_matrix(e.a, e.lda, ca ? e.k : e.m, ca ? e.m : e.k, "matrix A");
                check_matrix(e.b, e.ldb, cb ? e.n : e.k, cb ? e.k : e.n, "matrix B");
            }
            bool const large = 8.0 * e.m * e.n * e.k > gemm_large_;
            if (!empty && gemm_ != gemm_native && (gemm_ != gemm_auto || large)) {
                library.push_back(&e);
            } else {
                native.push_back(&e);
            }
        }

        if (gemm_ == gemm_cublas_batched) {
            gemm_native_kernel(native);
            gemm_library_batched(library);
        } else {
            gemm_streams(native, library);
        }
    }

    void
    potrf(std::vector<Potrf_job>& jobs__) override
    {
        Entry entry(*this, work_t::potrf, jobs__.size());
        Urgent urgent(*this);
        stats_.num_jobs += jobs__.size();
        /* largest first: the launch for a panel takes only those that still have it */
        std::vector<int> list;
        for (size_t i = 0; i < jobs__.size(); i++) {
            jobs__[i].info = 0;
            check_matrix(jobs__[i].a, jobs__[i].lda, jobs__[i].n, jobs__[i].n, "matrix of potrf");
            entry.flops += 4.0 / 3 * jobs__[i].n * jobs__[i].n * jobs__[i].n;
            if (jobs__[i].n > 0) {
                list.push_back(static_cast<int>(i));
            }
        }
        if (list.empty()) {
            return;
        }
        std::stable_sort(list.begin(), list.end(), [&](int i, int j) { return jobs__[i].n > jobs__[j].n; });
        int const n          = static_cast<int>(list.size());
        int const num_panels = num_tiles(jobs__[list[0]].n);

        Descriptors descr(*this, Descriptors::bytes<Potrf_item>(n) + Descriptors::bytes<int>(n) +
                                         num_panels * Descriptors::bytes<int>(n + 1));
        auto items = descr.get<Potrf_item>(n);
        auto info  = descr.get<int>(n);
        for (int i = 0; i < n; i++) {
            auto const& e  = jobs__[list[i]];
            items.first[i] = Potrf_item{e.n, e.lda, dev(e.a), info.second + i};
            info.first[i]  = 0;
        }
        std::vector<int*> prefix(num_panels);
        std::vector<int> num_diag(num_panels, 0);
        std::vector<int64_t> num_row(num_panels, 0);
        for (int p = 0; p < num_panels; p++) {
            auto t    = descr.get<int>(n + 1);
            prefix[p] = t.second;
            for (int i = 0; i < n; i++) {
                int const nt = num_tiles(jobs__[list[i]].n);
                t.first[i]   = static_cast<int>(num_row[p]);
                num_diag[p] += nt > p;
                num_row[p] += std::max(0, nt - p - 1);
            }
        }
        descr.send();
        for (int p = 0; p < num_panels; p++) {
            run(Potrf_diag_kernel{items.second, p}, num_diag[p], tile_shared);
            run(Potrf_row_kernel{items.second, prefix[p], n, p}, num_row[p], tile_shared);
        }
        int const* h = reinterpret_cast<int const*>(this->fetch(info.second, n * sizeof(int)));
        for (int i = 0; i < n; i++) {
            jobs__[list[i]].info = h[i];
        }
    }

    void
    trsm(std::vector<Trsm_job> const& jobs__) override
    {
        Entry entry(*this, work_t::trsm, jobs__.size());
        stats_.num_jobs += jobs__.size();
        int n{0};
        for (auto const& e : jobs__) {
            check_matrix(e.b, e.ldb, e.m, e.n, "matrix B of trsm");
            entry.flops += 4.0 * e.m * e.n * e.n;
            if (e.m && e.n) {
                check_matrix(e.u, e.ldu, e.n, e.n, "matrix U of trsm");
                n++;
            }
        }
        if (n == 0) {
            return;
        }
        Descriptors descr(*this, Descriptors::bytes<Trsm_item>(n) + Descriptors::bytes<int>(n + 1));
        auto items  = descr.get<Trsm_item>(n);
        auto prefix = descr.get<int>(n + 1);
        int64_t num_blocks{0};
        int i{0};
        for (auto const& e : jobs__) {
            if (e.m && e.n) {
                items.first[i]  = Trsm_item{e.m, e.n, e.ldu, e.ldb, dev(e.u), dev(e.b)};
                prefix.first[i] = static_cast<int>(num_blocks);
                num_blocks += num_tiles(e.m);
                i++;
            }
        }
        descr.send();
        run(Trsm_kernel{items.second, prefix.second, n}, num_blocks, tile_shared);
    }

    void
    heevd(std::vector<Heevd_job>& jobs__) override
    {
        Entry entry(*this, work_t::heevd, jobs__.size());
        Urgent urgent(*this);
        stats_.num_jobs += jobs__.size();
        std::vector<int> list;
        for (size_t i = 0; i < jobs__.size(); i++) {
            auto& e = jobs__[i];
            check_matrix(e.a, e.lda, e.n, e.n, "matrix of heevd");
            e.info         = 0;
            e.num_repeated = 0;
            e.message.clear();
            e.eval.assign(e.n, 0.0);
            /* reduction 16/3, solution about 4, transformation 8 */
            entry.flops += 17.0 * e.n * e.n * e.n;
            if (e.n > 0) {
                list.push_back(static_cast<int>(i));
            }
        }
        std::vector<int> status(jobs__.size(), eig_ok);
        std::vector<int> info(jobs__.size(), 0);
        run_eig(jobs__, list, false, status, info);
        /* Second chance for jobs which the batched solver could not do: one by one, with rows and columns in reversed
           order. The solvers of the library fail for the same matrices (degenerate levels of crystals with high symmetry),
           again and again, but eight of eight such matrices were solved when their order was reversed. */
        std::vector<int> again;
        for (int i : list) {
            if (status[i] == eig_failed) {
                again.push_back(i);
            }
        }
        work_used_ = 0;
        stats_.num_eig_repeated += again.size();
        if (!again.empty() && stats_.first_eig_repeated.empty()) {
            stats_.first_eig_repeated = jobs__[again[0]].message;
        }
        run_eig(jobs__, again, true, status, info);
        for (int i : again) {
            jobs__[i].num_repeated = 1;
            if (status[i] == eig_failed) {
                stats_.num_eig_failed++;
                jobs__[i].num_repeated = 2;
                if (solve_on_host(jobs__[i])) {
                    status[i] = eig_ok;
                    stats_.num_eig_host++;
                }
            }
        }
        for (int i : list) {
            if (status[i] == eig_ok) {
                jobs__[i].message.clear();
            } else if (status[i] == eig_bad_input) {
                jobs__[i].info = -1;
                stats_.num_eig_bad_input++;
            } else {
                jobs__[i].info = info[i] != 0 ? info[i] : jobs__[i].n + 1;
            }
        }
    }

    void
    residuals(std::vector<Residual_job>& jobs__) override
    {
        Entry entry(*this, work_t::residuals, jobs__.size());
        stats_.num_jobs += jobs__.size();
        int n{0};
        int64_t num_col{0};
        for (auto& e : jobs__) {
            check_matrix(e.hpsi, e.ld_hpsi, e.m, e.n, "hpsi");
            check_matrix(e.spsi, e.ld_spsi, e.m, e.n, "spsi");
            check_matrix(e.res, e.ld_res, e.m, e.n, "residuals");
            e.norm.assign(e.n, 0.0);
            if (static_cast<int>(e.eval.size()) < e.n) {
                throw std::invalid_argument("stacked engine: not enough band energies for the residuals");
            }
            if (e.m && e.n) {
                check_pointer(e.h_diag, e.m * sizeof(double), "h_diag");
                check_pointer(e.o_diag, e.m * sizeof(double), "o_diag");
                n++;
                num_col += e.n;
            }
        }
        if (n == 0) {
            return;
        }
        if (num_col > INT_MAX) {
            throw std::runtime_error("stacked engine: too much work for one launch");
        }
        double* const norm = static_cast<double*>(work_allocate(num_col * sizeof(double)));
        Descriptors descr(*this, Descriptors::bytes<Residual_item>(n) + Descriptors::bytes<int>(n + 1) +
                                         Descriptors::bytes<double>(num_col));
        auto items  = descr.get<Residual_item>(n);
        auto prefix = descr.get<int>(n + 1);
        auto eval   = descr.get<double>(num_col);
        int i{0};
        int col{0};
        for (auto const& e : jobs__) {
            if (e.m && e.n) {
                Residual_item r;
                r.m             = e.m;
                r.n             = e.n;
                r.ld_hpsi       = e.ld_hpsi;
                r.ld_spsi       = e.ld_spsi;
                r.ld_res        = e.ld_res;
                r.hpsi          = dev(e.hpsi);
                r.spsi          = dev(e.spsi);
                r.res           = dev(e.res);
                r.h_diag        = e.h_diag;
                r.o_diag        = e.o_diag;
                r.eval          = eval.second + col;
                r.norm          = norm + col;
                items.first[i]  = r;
                prefix.first[i] = col;
                std::copy(e.eval.begin(), e.eval.begin() + e.n, eval.first + col);
                col += e.n;
                i++;
            }
        }
        descr.send();
        run(Residual_kernel{items.second, prefix.second, n}, num_col, Residual_kernel::num_shared);
        double const* h = reinterpret_cast<double const*>(this->fetch(norm, num_col * sizeof(double)));
        for (auto& e : jobs__) {
            if (e.m && e.n) {
                std::copy(h, h + e.n, e.norm.begin());
                h += e.n;
            }
        }
    }

    void
    copy(std::vector<Copy_job> const& jobs__) override
    {
        Entry entry(*this, work_t::copy, jobs__.size());
        stats_.num_jobs += jobs__.size();
        int n{0};
        int64_t num_col{0};
        for (auto const& e : jobs__) {
            int const nc = static_cast<int>(e.col.size());
            check_matrix(e.dst, e.ld_dst, e.m, nc, "destination of a copy");
            if (e.m && nc) {
                auto range = std::minmax_element(e.col.begin(), e.col.end());
                if (*range.first < 0) {
                    throw std::invalid_argument("stacked engine: negative column index");
                }
                check_matrix(e.src, e.ld_src, e.m, *range.second + 1, "source of a copy");
                n++;
                num_col += nc;
            }
        }
        if (n == 0) {
            return;
        }
        if (num_col > INT_MAX) {
            throw std::runtime_error("stacked engine: too much work for one launch");
        }
        Descriptors descr(*this, Descriptors::bytes<Copy_item>(n) + Descriptors::bytes<int>(n + 1) +
                                         Descriptors::bytes<int>(num_col));
        auto items  = descr.get<Copy_item>(n);
        auto prefix = descr.get<int>(n + 1);
        auto cols   = descr.get<int>(num_col);
        int i{0};
        int pos{0};
        for (auto const& e : jobs__) {
            if (e.m && !e.col.empty()) {
                items.first[i]  = Copy_item{e.m, e.ld_src, e.ld_dst, dev(e.src), dev(e.dst), cols.second + pos};
                prefix.first[i] = pos;
                std::copy(e.col.begin(), e.col.end(), cols.first + pos);
                pos += static_cast<int>(e.col.size());
                i++;
            }
        }
        descr.send();
        run(Copy_kernel{items.second, prefix.second, n}, num_col);
    }

    void
    make_projectors(std::vector<Projector_job> const& jobs__) override
    {
        Entry entry(*this, work_t::projectors, jobs__.size());
        stats_.num_jobs += jobs__.size();
        int n{0};
        int64_t num_col{0};
        for (auto const& e : jobs__) {
            int const nc = static_cast<int>(e.col.size());
            if (e.phase_col.size() != e.col.size()) {
                throw std::invalid_argument("stacked engine: wrong number of phase factors");
            }
            check_matrix(e.dst, e.m, e.m, nc, "projectors");
            if (e.m && nc) {
                auto r1 = std::minmax_element(e.col.begin(), e.col.end());
                auto r2 = std::minmax_element(e.phase_col.begin(), e.phase_col.end());
                if (*r1.first < 0 || *r2.first < 0) {
                    throw std::invalid_argument("stacked engine: negative column index");
                }
                check_matrix(e.src, e.m, e.m, *r1.second + 1, "functions of atom types");
                check_matrix(e.phase, e.m, e.m, *r2.second + 1, "phase factors");
                n++;
                num_col += nc;
            }
        }
        if (n == 0) {
            return;
        }
        if (num_col > INT_MAX / 2) {
            throw std::runtime_error("stacked engine: too much work for one launch");
        }
        Descriptors descr(*this, Descriptors::bytes<Projector_item>(n) + Descriptors::bytes<int>(n + 1) +
                                         Descriptors::bytes<int>(2 * num_col));
        auto items  = descr.get<Projector_item>(n);
        auto prefix = descr.get<int>(n + 1);
        auto cols   = descr.get<int>(2 * num_col);
        int i{0};
        int pos{0};
        for (auto const& e : jobs__) {
            if (e.m && !e.col.empty()) {
                items.first[i]  = Projector_item{e.m, dev(e.src), dev(e.phase), dev(e.dst), cols.second + 2 * pos};
                prefix.first[i] = pos;
                for (size_t j = 0; j < e.col.size(); j++, pos++) {
                    cols.first[2 * pos]     = e.col[j];
                    cols.first[2 * pos + 1] = e.phase_col[j];
                }
                i++;
            }
        }
        descr.send();
        run(Projector_kernel{items.second, prefix.second, n}, num_col);
    }

    Backend_stats
    stats() const override
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return stats_;
    }

    void
    reset_stats() override
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_                 = Backend_stats();
        stats_.bytes_allocated = user_.used();
        stats_.bytes_peak      = user_.used();
    }
};

bool
have_cuda_device() noexcept
{
    int n{0};
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

std::unique_ptr<Backend>
make_backend_cuda(double share__)
{
    return std::unique_ptr<Backend>(new Backend_cuda(share__));
}

} // namespace sirius::stacked
