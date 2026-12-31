/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* TEST ONLY. Stand-in for a header of the CUDA toolkit, see README.md in this folder. */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <complex>
#include <cstdio>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <set>
#include <sys/mman.h>

#include "cublas_v2.h"
#include "cuda_runtime.h"
#include "cufft.h"
#include "cusolverDn.h"

typedef std::complex<double> complex_t;

extern "C" void
zheevd_(char const* jobz, char const* uplo, int const* n, complex_t* a, int const* lda, double* w, complex_t* work,
        int const* lwork, double* rwork, int const* lrwork, int* iwork, int const* liwork, int* info, size_t, size_t);

namespace cuda_standin {

struct Stream;

struct Event
{
    /* how many times it was recorded and how many of these records are done */
    int64_t recorded{0};
    int64_t done{0};
    Stream* stream{nullptr};
    bool timing{true};
    std::chrono::steady_clock::time_point time;
};

struct Stream
{
    struct Task
    {
        std::function<void()> run;
        /* records of events do not need any memory */
        bool uses_memory;
    };
    std::deque<Task> queue;
    /* the thread which has used it last */
    std::thread::id user;

    void
    push(std::function<void()> f__, bool uses_memory__ = true)
    {
        queue.push_back({std::move(f__), uses_memory__});
        user = std::this_thread::get_id();
    }
};

namespace {

std::recursive_mutex mutex;
std::map<uintptr_t, size_t> device_memory;
std::map<uintptr_t, size_t> pinned_memory;
size_t device_used{0};
/* one for each host thread, as in the real runtime */
thread_local cudaError_t last_error{cudaSuccess};
/* wrong use of the device: stays, like the errors of the real one which stop all later work */
cudaError_t device_error{cudaSuccess};
int running{0};
std::set<Stream*> streams;

long
env(char const* name__, long default__)
{
    char const* s = std::getenv(name__);
    return s && *s ? std::atol(s) : default__;
}

/* device memory can be touched only while queued work runs */
void
open_memory(bool open__)
{
    for (auto& e : device_memory) {
        mprotect(reinterpret_cast<void*>(e.first), e.second, open__ ? PROT_READ | PROT_WRITE : PROT_NONE);
    }
}

bool
inside(std::map<uintptr_t, size_t> const& map__, void const* ptr__, size_t bytes__)
{
    auto p  = reinterpret_cast<uintptr_t>(ptr__);
    auto it = map__.upper_bound(p);
    if (it == map__.begin()) {
        return false;
    }
    --it;
    return p < it->first + it->second && p + bytes__ <= it->first + it->second;
}

uint64_t
checksum(void const* ptr__, size_t bytes__)
{
    uint64_t h{14695981039346656037ull};
    auto p = static_cast<unsigned char const*>(ptr__);
    size_t i{0};
    for (; i + 8 <= bytes__; i += 8) {
        uint64_t x;
        std::memcpy(&x, p + i, 8);
        h = (h ^ x) * 1099511628211ull;
        h ^= h >> 29;
    }
    for (; i < bytes__; i++) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return h;
}

/// Run queued work until the condition is met.
template <typename F>
void
run_until(Stream* s__, F&& stop__)
{
    if (s__->queue.empty() || stop__()) {
        return;
    }
    if (running++ == 0) {
        open_memory(true);
    }
    while (!s__->queue.empty() && !stop__()) {
        auto f = std::move(s__->queue.front());
        s__->queue.pop_front();
        f.run();
    }
    if (--running == 0) {
        open_memory(false);
    }
}

void
run_all(Stream* s__)
{
    run_until(s__, []() { return false; });
}

/// The device goes on by itself: at random moments a random part of the queue is done.
void
random_progress(Stream* s__)
{
    static long const seed = env("CUDA_STANDIN_PROGRESS", 0);
    if (!seed || running) {
        return;
    }
    static std::mt19937 rnd(static_cast<unsigned>(seed));
    if (rnd() % 4 == 0) {
        size_t n = rnd() % (s__->queue.size() + 1);
        run_until(s__, [&n]() { return n-- == 0; });
    }
}

cudaError_t
result()
{
    return device_error;
}

/// Runtime functions also keep the code for cudaGetLastError().
cudaError_t
failed(cudaError_t err__)
{
    last_error = err__;
    return err__;
}

/// Memory, plans and work areas must not be released while queued work may still use them.
/** Streams of other threads have nothing to do with it: each backend uses only its own memory. */
void
check_idle(char const* what__)
{
    for (auto* e : streams) {
        bool const busy = std::any_of(e->queue.begin(), e->queue.end(), [](auto const& t) { return t.uses_memory; });
        if (busy && e->user == std::this_thread::get_id()) {
            fail(cudaErrorInvalidValue, std::string(what__) + " while work is queued");
        }
    }
}

bool
overlap(void const* a__, size_t size_a__, void const* b__, size_t size_b__)
{
    auto a = reinterpret_cast<uintptr_t>(a__);
    auto b = reinterpret_cast<uintptr_t>(b__);
    return a < b + size_b__ && b < a + size_a__;
}

} // namespace

void
enqueue(cudaStream_t stream__, std::function<void()> f__)
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    stream__->push(std::move(f__));
    random_progress(stream__);
}

void
fail(cudaError_t err__, std::string const& what__)
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    std::fprintf(stderr, "[cuda stand-in] error %i: %s\n", static_cast<int>(err__), what__.c_str());
    last_error   = err__;
    device_error = err__;
}

bool
refuse_launch()
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    static long const every = env("CUDA_STANDIN_LAUNCH_FAIL", 0);
    static std::mt19937 rnd(static_cast<unsigned>(every));
    if (every <= 0 || rnd() % every) {
        return false;
    }
    /* the device itself is fine, the next launch works */
    last_error = cudaErrorNotReady;
    return true;
}

bool
on_device(void const* ptr__, size_t bytes__)
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    return inside(device_memory, ptr__, bytes__);
}

void
scan_for_host_pointers(void const* ptr__, size_t bytes__, char const* what__)
{
    static bool const check = env("CUDA_STANDIN_CHECK", 0) != 0;
    if (!check) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex);
    for (size_t i = 0; i + 8 <= bytes__; i += 8) {
        void* p;
        std::memcpy(&p, static_cast<char const*>(ptr__) + i, 8);
        if (inside(pinned_memory, p, 1)) {
            fail(cudaErrorInvalidValue, std::string("host pointer in ") + what__);
        }
    }
}

int
thread_order()
{
    static int const order = []() {
        char const* s = std::getenv("CUDA_STANDIN_ORDER");
        std::string o = s ? s : "forward";
        return o == "reverse" ? 1 : (o == "shuffle" ? 2 : 0);
    }();
    return order;
}

} // namespace cuda_standin

using namespace cuda_standin;

#define STANDIN_LOCK std::lock_guard<std::recursive_mutex> lock(mutex)

/* ---------------------------------------------------------------------------------------------------------------- */
/* runtime */

char const*
cudaGetErrorString(cudaError_t err)
{
    switch (err) {
        case cudaSuccess: {
            return "no error";
        }
        case cudaErrorInvalidValue: {
            return "invalid argument";
        }
        case cudaErrorMemoryAllocation: {
            return "out of memory";
        }
        case cudaErrorInvalidConfiguration: {
            return "invalid configuration argument";
        }
        case cudaErrorNotReady: {
            return "not ready";
        }
        default: {
            return "unknown error";
        }
    }
}

cudaError_t
cudaGetLastError()
{
    STANDIN_LOCK;
    auto e     = last_error;
    last_error = cudaSuccess;
    return e;
}

cudaError_t
cudaGetDeviceCount(int* n)
{
    *n = 1;
    return cudaSuccess;
}

cudaError_t
cudaGetDevice(int* n)
{
    *n = 0;
    return cudaSuccess;
}

cudaError_t
cudaSetDevice(int n)
{
    return n == 0 ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t
cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device)
{
    if (device != 0 || (attr != cudaDevAttrMaxSharedMemoryPerBlockOptin && attr != cudaDevAttrComputeCapabilityMajor)) {
        return cudaErrorInvalidValue;
    }
    *value = attr == cudaDevAttrComputeCapabilityMajor ? 9 : 227 * 1024;
    return cudaSuccess;
}

cudaError_t
cudaMemGetInfo(size_t* free, size_t* total)
{
    STANDIN_LOCK;
    *total = static_cast<size_t>(env("CUDA_STANDIN_MEMORY", 2048)) << 20;
    *free  = *total - std::min(*total, device_used);
    return cudaSuccess;
}

cudaError_t
cudaMalloc(void** ptr, size_t bytes)
{
    STANDIN_LOCK;
    size_t free, total;
    cudaMemGetInfo(&free, &total);
    if (bytes > free) {
        return failed(cudaErrorMemoryAllocation);
    }
    if (bytes == 0) {
        *ptr = nullptr;
        return cudaSuccess;
    }
    size_t const size = (bytes + 4095) / 4096 * 4096;
    void* p           = mmap(nullptr, size, running ? PROT_READ | PROT_WRITE : PROT_NONE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        return cudaErrorMemoryAllocation;
    }
    device_memory[reinterpret_cast<uintptr_t>(p)] = size;
    device_used += size;
    *ptr = p;
    return cudaSuccess;
}

cudaError_t
cudaFree(void* ptr)
{
    STANDIN_LOCK;
    if (!ptr) {
        return cudaSuccess;
    }
    auto it = device_memory.find(reinterpret_cast<uintptr_t>(ptr));
    if (it == device_memory.end()) {
        return failed(cudaErrorInvalidValue);
    }
    check_idle("cudaFree");
    munmap(ptr, it->second);
    device_used -= it->second;
    device_memory.erase(it);
    return cudaSuccess;
}

cudaError_t
cudaMallocHost(void** ptr, size_t bytes)
{
    STANDIN_LOCK;
    *ptr = std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096);
    if (!*ptr) {
        return cudaErrorMemoryAllocation;
    }
    pinned_memory[reinterpret_cast<uintptr_t>(*ptr)] = bytes;
    /* nothing is promised about the contents */
    std::memset(*ptr, 0xff, bytes);
    return cudaSuccess;
}

cudaError_t
cudaFreeHost(void* ptr)
{
    STANDIN_LOCK;
    auto it = pinned_memory.find(reinterpret_cast<uintptr_t>(ptr));
    if (it == pinned_memory.end()) {
        return failed(cudaErrorInvalidValue);
    }
    check_idle("cudaFreeHost");
    pinned_memory.erase(it);
    std::free(ptr);
    return cudaSuccess;
}

cudaError_t
cudaMemcpyAsync(void* dst, void const* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream)
{
    STANDIN_LOCK;
    bool const to_device   = (kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice);
    bool const from_device = (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice);
    if (on_device(dst, bytes) != to_device || on_device(src, bytes) != from_device || !dst || !src) {
        fail(cudaErrorInvalidValue, "copy with wrong pointers");
        return cudaErrorInvalidValue;
    }
    if (overlap(dst, bytes, src, bytes)) {
        fail(cudaErrorInvalidValue, "copy between overlapping arrays");
        return cudaErrorInvalidValue;
    }
    void const* host  = to_device ? src : dst;
    bool const pinned = inside(pinned_memory, host, bytes);
    bool const small  = bytes <= (1 << 22);
    /* host memory must not change as long as the copy is queued, and results must not be read before they are here */
    uint64_t const sum = to_device && pinned ? checksum(src, bytes) : 0;
    if (pinned && !to_device) {
        std::memset(dst, 0xff, bytes);
    }
    stream->push([=]() {
        if (to_device && pinned && small) {
            scan_for_host_pointers(src, bytes, "data sent to the device");
        }
        if (to_device && pinned && checksum(src, bytes) != sum) {
            fail(cudaErrorUnknown, "host memory was changed before it was copied");
        }
        std::memcpy(dst, src, bytes);
    });
    random_progress(stream);
    if (!pinned && kind != cudaMemcpyDeviceToDevice) {
        /* pageable host memory: the real function also returns only when the host memory is free again */
        run_all(stream);
    }
    return result();
}

cudaError_t
cudaMemsetAsync(void* ptr, int value, size_t bytes, cudaStream_t stream)
{
    STANDIN_LOCK;
    if (!on_device(ptr, bytes)) {
        fail(cudaErrorInvalidValue, "memset with wrong pointer");
        return cudaErrorInvalidValue;
    }
    stream->push([=]() { std::memset(ptr, value, bytes); });
    return cudaSuccess;
}

cudaError_t
cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned)
{
    STANDIN_LOCK;
    *stream = new Stream;
    streams.insert(*stream);
    return cudaSuccess;
}

cudaError_t
cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned flags, int)
{
    return cudaStreamCreateWithFlags(stream, flags);
}

cudaError_t
cudaStreamDestroy(cudaStream_t stream)
{
    STANDIN_LOCK;
    run_all(stream);
    streams.erase(stream);
    delete stream;
    return cudaSuccess;
}

cudaError_t
cudaStreamSynchronize(cudaStream_t stream)
{
    STANDIN_LOCK;
    run_all(stream);
    return result();
}

cudaError_t
cudaEventCreateWithFlags(cudaEvent_t* event, unsigned flags)
{
    *event           = new Event;
    (*event)->timing = !(flags & cudaEventDisableTiming);
    return cudaSuccess;
}

cudaError_t
cudaEventDestroy(cudaEvent_t event)
{
    delete event;
    return cudaSuccess;
}

cudaError_t
cudaEventRecord(cudaEvent_t event, cudaStream_t stream)
{
    STANDIN_LOCK;
    event->stream      = stream;
    int64_t const mark = ++event->recorded;
    stream->push(
            [event, mark]() {
                event->done = mark;
                event->time = std::chrono::steady_clock::now();
            },
            false);
    return cudaSuccess;
}

cudaError_t
cudaEventQuery(cudaEvent_t event)
{
    STANDIN_LOCK;
    /* the real one also leaves this code for cudaGetLastError() */
    return event->done == event->recorded ? cudaSuccess : failed(cudaErrorNotReady);
}

cudaError_t
cudaEventSynchronize(cudaEvent_t event)
{
    STANDIN_LOCK;
    if (event->done < event->recorded) {
        run_until(event->stream, [&]() { return event->done == event->recorded; });
    }
    return result();
}

cudaError_t
cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end)
{
    STANDIN_LOCK;
    if (!start->timing || !end->timing || !start->recorded || !end->recorded) {
        return failed(cudaErrorInvalidResourceHandle);
    }
    if (start->done < start->recorded || end->done < end->recorded) {
        return failed(cudaErrorNotReady);
    }
    *ms = std::chrono::duration<float, std::milli>(end->time - start->time).count();
    return cudaSuccess;
}

cudaError_t
cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned)
{
    STANDIN_LOCK;
    /* the last record before this call counts, later ones do not matter */
    cudaStream_t const other = event->stream;
    int64_t const mark       = event->recorded;
    if (event->done < mark) {
        stream->push([=]() { run_until(other, [&]() { return event->done >= mark; }); });
    }
    return cudaSuccess;
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* cuBLAS */

struct cublasContext
{
    cudaStream_t stream{nullptr};
};

cublasStatus_t
cublasCreate(cublasHandle_t* h)
{
    *h = new cublasContext;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasDestroy(cublasHandle_t h)
{
    delete h;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasSetStream(cublasHandle_t h, cudaStream_t s)
{
    h->stream = s;
    return CUBLAS_STATUS_SUCCESS;
}

namespace {

size_t
matrix_bytes(int64_t m, int64_t n, int64_t ld)
{
    return m && n ? (ld * (n - 1) + m) * sizeof(cuDoubleComplex) : 0;
}

complex_t const*
c(cuDoubleComplex const* p)
{
    return reinterpret_cast<complex_t const*>(p);
}

/// True if two matrices have a common element. Blocks of the same array can have different rows of the same columns.
bool
common_element(cuDoubleComplex const* a__, int m__, int n__, int lda__, cuDoubleComplex const* b__, int k__, int l__,
               int ldb__)
{
    if (!overlap(a__, matrix_bytes(m__, n__, lda__), b__, matrix_bytes(k__, l__, ldb__))) {
        return false;
    }
    auto const d       = static_cast<int64_t>(reinterpret_cast<intptr_t>(a__) - reinterpret_cast<intptr_t>(b__));
    int64_t const size = sizeof(cuDoubleComplex);
    if (lda__ != ldb__ || d % size) {
        return true;
    }
    /* first row of a, counted from the first row of b */
    int64_t const row = ((d / size) % lda__ + lda__) % lda__;
    return row < k__ || row + m__ > lda__;
}

bool
check_gemm(cublasOperation_t oa, cublasOperation_t ob, int m, int n, int k, int lda, int ldb, int ldc)
{
    return m >= 0 && n >= 0 && k >= 0 && lda >= std::max(1, oa == CUBLAS_OP_N ? m : k) &&
           ldb >= std::max(1, ob == CUBLAS_OP_N ? k : n) && ldc >= std::max(1, m);
}

/// Reverse order of the sum for BATCHED: other bits, because the library does not promise the same bits as for one call.
template <bool BATCHED>
void
do_gemm(cublasOperation_t oa, cublasOperation_t ob, int m, int n, int k, complex_t alpha, cuDoubleComplex const* a__,
        int lda, cuDoubleComplex const* b__, int ldb, complex_t beta, cuDoubleComplex* c__, int ldc)
{
    if (!on_device(a__, matrix_bytes(oa == CUBLAS_OP_N ? m : k, oa == CUBLAS_OP_N ? k : m, lda)) ||
        !on_device(b__, matrix_bytes(ob == CUBLAS_OP_N ? k : n, ob == CUBLAS_OP_N ? n : k, ldb)) ||
        !on_device(c__, matrix_bytes(m, n, ldc))) {
        fail(cudaErrorInvalidValue, "gemm: pointer is not on the device");
        return;
    }
    bool const na = oa == CUBLAS_OP_N;
    bool const nb = ob == CUBLAS_OP_N;
    if (common_element(c__, m, n, ldc, a__, na ? m : k, na ? k : m, lda) ||
        common_element(c__, m, n, ldc, b__, nb ? k : n, nb ? n : k, ldb)) {
        fail(cudaErrorInvalidValue, "gemm: the result overlaps with a factor");
        return;
    }
    auto a = c(a__);
    auto b = c(b__);
    auto r = reinterpret_cast<complex_t*>(c__);
    std::vector<complex_t> col(m);
    for (int j = 0; j < n; j++) {
        std::fill(col.begin(), col.end(), 0.0);
        for (int l1 = 0; l1 < k; l1++) {
            int const l       = BATCHED ? k - 1 - l1 : l1;
            complex_t const z = ob == CUBLAS_OP_N ? b[l + int64_t(ldb) * j] : std::conj(b[j + int64_t(ldb) * l]);
            for (int i = 0; i < m; i++) {
                col[i] += (oa == CUBLAS_OP_N ? a[i + int64_t(lda) * l] : std::conj(a[l + int64_t(lda) * i])) * z;
            }
        }
        for (int i = 0; i < m; i++) {
            auto& z = r[i + int64_t(ldc) * j];
            z       = beta == 0.0 ? alpha * col[i] : alpha * col[i] + beta * z;
        }
    }
}

} // namespace

cublasStatus_t
cublasZgemm(cublasHandle_t h, cublasOperation_t oa, cublasOperation_t ob, int m, int n, int k,
            cuDoubleComplex const* alpha, cuDoubleComplex const* a, int lda, cuDoubleComplex const* b, int ldb,
            cuDoubleComplex const* beta, cuDoubleComplex* c__, int ldc)
{
    if (!h || !alpha || !beta || !check_gemm(oa, ob, m, n, k, lda, ldb, ldc)) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    auto al = *c(alpha);
    auto be = *c(beta);
    enqueue(h->stream, [=]() { do_gemm<false>(oa, ob, m, n, k, al, a, lda, b, ldb, be, c__, ldc); });
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasZgemmBatched(cublasHandle_t h, cublasOperation_t oa, cublasOperation_t ob, int m, int n, int k,
                   cuDoubleComplex const* alpha, cuDoubleComplex const* const a[], int lda,
                   cuDoubleComplex const* const b[], int ldb, cuDoubleComplex const* beta, cuDoubleComplex* const c__[],
                   int ldc, int batch)
{
    size_t const bytes = sizeof(void*) * std::max(0, batch);
    if (!h || !alpha || !beta || batch < 0 || !check_gemm(oa, ob, m, n, k, lda, ldb, ldc) || !on_device(a, bytes) ||
        !on_device(b, bytes) || !on_device(c__, bytes)) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    auto al = *c(alpha);
    auto be = *c(beta);
    enqueue(h->stream, [=]() {
        std::map<uintptr_t, int> order;
        for (int i = 0; i < batch; i++) {
            order[reinterpret_cast<uintptr_t>(c__[i])] = i;
        }
        uintptr_t end{0};
        for (auto const& e : order) {
            if (e.first < end || order.size() != static_cast<size_t>(batch)) {
                fail(cudaErrorInvalidValue, "gemm: results of a batch overlap");
                return;
            }
            end = e.first + matrix_bytes(m, n, ldc);
        }
        for (int i = 0; i < batch; i++) {
            do_gemm<true>(oa, ob, m, n, k, al, a[i], lda, b[i], ldb, be, c__[i], ldc);
        }
    });
    return CUBLAS_STATUS_SUCCESS;
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* cuFFT */

namespace {

struct Fft_plan
{
    int n[3];
    int batch{0};
    bool auto_allocation{true};
    size_t work_size{0};
    void* work{nullptr};
    cudaStream_t stream{nullptr};
};

std::map<int, Fft_plan> fft_plans;
int next_plan{1};

/// Recursive transform of a line, all prime factors.
void
fft_line(complex_t const* in__, int stride__, complex_t* out__, int n__, int sign__)
{
    if (n__ == 1) {
        out__[0] = in__[0];
        return;
    }
    int p = 2;
    while (n__ % p) {
        p++;
    }
    int const m = n__ / p;
    std::vector<complex_t> t(n__);
    for (int i = 0; i < p; i++) {
        fft_line(in__ + i * stride__, stride__ * p, &t[i * m], m, sign__);
    }
    double const w = sign__ * 2 * 3.14159265358979323846 / n__;
    for (int k = 0; k < n__; k++) {
        complex_t z{0, 0};
        for (int i = 0; i < p; i++) {
            z += t[i * m + k % m] * std::polar(1.0, w * ((int64_t(i) * k) % n__));
        }
        out__[k] = z;
    }
}

void
fft_box(complex_t* f__, int const n__[3], int sign__)
{
    /* n[2] runs fastest */
    int64_t const stride[3] = {int64_t(n__[1]) * n__[2], n__[2], 1};
    int64_t const total     = stride[0] * n__[0];
    for (int d = 0; d < 3; d++) {
        std::vector<complex_t> line(n__[d]);
        for (int64_t i = 0; i < total; i++) {
            if ((i / stride[d]) % n__[d] == 0) {
                fft_line(f__ + i, stride[d], line.data(), n__[d], sign__);
                for (int k = 0; k < n__[d]; k++) {
                    f__[i + k * stride[d]] = line[k];
                }
            }
        }
    }
}

} // namespace

cufftResult
cufftCreate(cufftHandle* h)
{
    STANDIN_LOCK;
    *h            = next_plan++;
    fft_plans[*h] = Fft_plan();
    return CUFFT_SUCCESS;
}

cufftResult
cufftDestroy(cufftHandle h)
{
    STANDIN_LOCK;
    check_idle("cufftDestroy");
    return fft_plans.erase(h) ? CUFFT_SUCCESS : CUFFT_INVALID_PLAN;
}

cufftResult
cufftSetAutoAllocation(cufftHandle h, int a)
{
    STANDIN_LOCK;
    if (!fft_plans.count(h) || fft_plans[h].batch) {
        return CUFFT_INVALID_PLAN;
    }
    fft_plans[h].auto_allocation = a != 0;
    return CUFFT_SUCCESS;
}

cufftResult
cufftMakePlanMany(cufftHandle h, int rank, int* n, int* inembed, int istride, int idist, int* onembed, int ostride,
                  int odist, cufftType, int batch, size_t* work_size)
{
    STANDIN_LOCK;
    if (!fft_plans.count(h) || fft_plans[h].batch) {
        return CUFFT_INVALID_PLAN;
    }
    /* defaults only: consecutive boxes without gaps */
    if (rank != 3 || inembed || onembed || istride != 1 || ostride != 1 || idist != odist ||
        idist != n[0] * n[1] * n[2] || n[0] < 1 || n[1] < 1 || n[2] < 1 || batch < 1) {
        return CUFFT_INVALID_SIZE;
    }
    auto& p = fft_plans[h];
    std::copy(n, n + 3, p.n);
    p.batch     = batch;
    p.work_size = p.auto_allocation ? 0 : sizeof(cuDoubleComplex) * n[0] * n[1] * n[2] * batch;
    *work_size  = p.work_size;
    return CUFFT_SUCCESS;
}

cufftResult
cufftSetWorkArea(cufftHandle h, void* work)
{
    STANDIN_LOCK;
    if (!fft_plans.count(h) || !on_device(work, fft_plans[h].work_size)) {
        return CUFFT_INVALID_VALUE;
    }
    fft_plans[h].work = work;
    return CUFFT_SUCCESS;
}

cufftResult
cufftSetStream(cufftHandle h, cudaStream_t s)
{
    STANDIN_LOCK;
    fft_plans[h].stream = s;
    return CUFFT_SUCCESS;
}

cufftResult
cufftExecZ2Z(cufftHandle h, cufftDoubleComplex* in, cufftDoubleComplex* out, int direction)
{
    STANDIN_LOCK;
    if (!fft_plans.count(h) || !fft_plans[h].batch) {
        return CUFFT_INVALID_PLAN;
    }
    auto p          = fft_plans[h];
    int64_t const n = int64_t(p.n[0]) * p.n[1] * p.n[2];
    if (!p.auto_allocation && !p.work) {
        return CUFFT_NO_WORKSPACE;
    }
    if (in != out || !on_device(in, n * p.batch * sizeof(cuDoubleComplex)) || std::abs(direction) != 1) {
        return CUFFT_INVALID_VALUE;
    }
    enqueue(p.stream, [=]() {
        if (p.work) {
            std::memset(p.work, 0xff, p.work_size);
        }
        #pragma omp parallel for
        for (int i = 0; i < p.batch; i++) {
            fft_box(reinterpret_cast<complex_t*>(in) + n * i, p.n, direction);
        }
    });
    return CUFFT_SUCCESS;
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* cuSOLVER */

struct cusolverDnContext
{
    cudaStream_t stream{nullptr};
};

struct cusolverDnParams
{
};

struct syevjInfo
{
    int sort{1};
};

cusolverStatus_t
cusolverDnCreate(cusolverDnHandle_t* h)
{
    *h = new cusolverDnContext;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t
cusolverDnDestroy(cusolverDnHandle_t h)
{
    delete h;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t
cusolverDnSetStream(cusolverDnHandle_t h, cudaStream_t s)
{
    h->stream = s;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t
cusolverDnCreateParams(cusolverDnParams_t* p)
{
    *p = new cusolverDnParams;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t
cusolverDnDestroyParams(cusolverDnParams_t p)
{
    delete p;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t
cusolverDnCreateSyevjInfo(syevjInfo_t* p)
{
    *p = new syevjInfo;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t
cusolverDnDestroySyevjInfo(syevjInfo_t p)
{
    delete p;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t
cusolverDnXsyevjSetSortEig(syevjInfo_t p, int s)
{
    p->sort = s;
    return CUSOLVER_STATUS_SUCCESS;
}

namespace {

/* sizes are invented, but not trivial */
size_t
eig_bytes(int64_t n, int64_t batch)
{
    return sizeof(complex_t) * (3 * n * n + 64 * n) * batch;
}

cusolverStatus_t
do_eig(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int64_t n, void* a, int64_t lda, void* w,
       void* work, size_t work_bytes, void* host_work, size_t host_bytes, int* info, int64_t batch, bool batched)
{
    if (!h || n < 0 || lda < std::max<int64_t>(1, n) || batch < 1 || work_bytes < eig_bytes(n, batch) ||
        !on_device(a, sizeof(complex_t) * lda * n * batch) || !on_device(w, sizeof(double) * n * batch) ||
        !on_device(work, work_bytes) || !on_device(info, sizeof(int) * batch) || jobz != CUSOLVER_EIG_MODE_VECTOR ||
        (host_bytes && (!host_work || on_device(host_work, 1)))) {
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    if (batched && env("CUDA_STANDIN_SYEV_REFUSE", 0)) {
        return CUSOLVER_STATUS_INTERNAL_ERROR;
    }
    int const every     = static_cast<int>(env(batched ? "CUDA_STANDIN_SYEV_FAIL" : "CUDA_STANDIN_SYEVD_FAIL", 0));
    bool const disorder = env("CUDA_STANDIN_SYEV_DISORDER", 0) != 0;
    static std::atomic<int64_t> num_calls{0};
    int64_t const call = ++num_calls;
    /* the host work space belongs to this call until it is done: a mark tells if somebody else has used it */
    if (host_bytes) {
        std::memcpy(host_work, &call, sizeof(call));
    }
    enqueue(h->stream, [=]() {
        if (host_bytes && std::memcmp(host_work, &call, sizeof(call))) {
            fail(cudaErrorUnknown, "host work space of a queued eigen-value solver was used by somebody else");
        }
        std::memset(work, 0xff, work_bytes);
        if (host_bytes) {
            std::memset(host_work, 0xff, host_bytes);
        }
        #pragma omp parallel for schedule(dynamic)
        for (int64_t i = 0; i < batch; i++) {
            auto* ai    = static_cast<complex_t*>(a) + lda * n * i;
            auto* wi    = static_cast<double*>(w) + n * i;
            int const m = static_cast<int>(n);
            int const l = static_cast<int>(lda);
            for (int64_t k = 0; k < lda * n; k++) {
                if (!std::isfinite(ai[k].real()) || !std::isfinite(ai[k].imag())) {
                    fail(cudaErrorUnknown, "NaN in the input of an eigen-value solver");
                    break;
                }
            }
            if (every && (batched ? i : call) % every == every - 1) {
                std::fill(ai, ai + lda * n, complex_t(1e10, 1e10));
                info[i] = 1;
                continue;
            }
            int const lwork = 2 * m + m * m, lrwork = 1 + 5 * m + 2 * m * m, liwork = 3 + 5 * m;
            std::vector<complex_t> zw(lwork + 1);
            std::vector<double> rw(lrwork);
            std::vector<int> iw(liwork);
            zheevd_("V", uplo == CUBLAS_FILL_MODE_LOWER ? "L" : "U", &m, ai, &l, wi, zw.data(), &lwork, rw.data(),
                    &lrwork, iw.data(), &liwork, &info[i], 1, 1);
            /* cuSOLVER does this now and then */
            if (disorder && info[i] == 0) {
                for (int k = 1; k < m; k++) {
                    if (wi[k] - wi[k - 1] <= 1e-14 * std::max(std::abs(wi[0]), std::abs(wi[m - 1]))) {
                        wi[k] = std::nextafter(wi[k - 1], -std::numeric_limits<double>::infinity());
                    }
                }
            }
        }
    });
    return CUSOLVER_STATUS_SUCCESS;
}

} // namespace

cusolverStatus_t
cusolverDnZheevjBatched_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t, cublasFillMode_t, int n,
                                   cuDoubleComplex const*, int lda, double const*, int* lwork, syevjInfo_t p, int batch)
{
    if (!h || !p || n < 1 || lda < n || batch < 1) {
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    *lwork = static_cast<int>(eig_bytes(n, batch) / sizeof(complex_t));
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t
cusolverDnZheevjBatched(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, cuDoubleComplex* a,
                        int lda, double* w, cuDoubleComplex* work, int lwork, int* info, syevjInfo_t p, int batch)
{
    if (!p || !p->sort) {
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    return do_eig(h, jobz, uplo, n, a, lda, w, work, sizeof(cuDoubleComplex) * lwork, nullptr, 0, info, batch, true);
}

cusolverStatus_t
cusolverDnXsyevBatched_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t p, cusolverEigMode_t, cublasFillMode_t,
                                  int64_t n, cudaDataType type_a, void const*, int64_t lda, cudaDataType type_w,
                                  void const*, cudaDataType type, size_t* bytes_device, size_t* bytes_host,
                                  int64_t batch)
{
    if (!h || !p || n < 1 || lda < n || batch < 1 || type_a != CUDA_C_64F || type_w != CUDA_R_64F ||
        type != CUDA_C_64F) {
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    *bytes_device = eig_bytes(n, batch);
    *bytes_host   = 64 * batch;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t
cusolverDnXsyevBatched(cusolverDnHandle_t h, cusolverDnParams_t p, cusolverEigMode_t jobz, cublasFillMode_t uplo,
                       int64_t n, cudaDataType type_a, void* a, int64_t lda, cudaDataType type_w, void* w,
                       cudaDataType type, void* work_device, size_t bytes_device, void* work_host, size_t bytes_host,
                       int* info, int64_t batch)
{
    if (!p || type_a != CUDA_C_64F || type_w != CUDA_R_64F || type != CUDA_C_64F ||
        bytes_host < static_cast<size_t>(64 * batch)) {
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    return do_eig(h, jobz, uplo, n, a, lda, w, work_device, bytes_device, work_host, bytes_host, info, batch, true);
}

cusolverStatus_t
cusolverDnXsyevd_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t p, cusolverEigMode_t jobz, cublasFillMode_t uplo,
                            int64_t n, cudaDataType type_a, void const* a, int64_t lda, cudaDataType type_w,
                            void const* w, cudaDataType type, size_t* bytes_device, size_t* bytes_host)
{
    return cusolverDnXsyevBatched_bufferSize(h, p, jobz, uplo, n, type_a, a, lda, type_w, w, type, bytes_device,
                                             bytes_host, 1);
}

cusolverStatus_t
cusolverDnXsyevd(cusolverDnHandle_t h, cusolverDnParams_t p, cusolverEigMode_t jobz, cublasFillMode_t uplo, int64_t n,
                 cudaDataType type_a, void* a, int64_t lda, cudaDataType type_w, void* w, cudaDataType type,
                 void* work_device, size_t bytes_device, void* work_host, size_t bytes_host, int* info)
{
    if (!p || type_a != CUDA_C_64F || type_w != CUDA_R_64F || type != CUDA_C_64F || bytes_host < 64) {
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    return do_eig(h, jobz, uplo, n, a, lda, w, work_device, bytes_device, work_host, bytes_host, info, 1, false);
}
