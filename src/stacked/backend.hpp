/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file backend.hpp
 *
 *  \brief Device-neutral interface to the batched kernels of the stacked engine.
 *
 *  A call receives a list of independent jobs of any sizes. The jobs can come from different bands, k-points and
 *  crystals. The backend is free to reorder, group, split or pad the jobs, but:
 *   - the result of a job depends only on the data of that job (to rounding), never on its neighbours;
 *   - a failure of one job is reported in that job and does not disturb the others.
 *
 *  Conventions: complex numbers are std::complex<double>, matrices are column-major, FFT boxes are stored with the
 *  first dimension running fastest. A pointer called "device" must come from Backend::allocate(). All other pointers
 *  and vectors live in host memory. Calls are synchronous: host output is ready when the call returns.
 */

#ifndef __STACKED_BACKEND_HPP__
#define __STACKED_BACKEND_HPP__

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sirius::stacked {

using complex_t = std::complex<double>;

/// Apply kinetic energy and local potential: hpsi = (T + V) psi.
/** psi(r) = sum_G psi(G) exp(iGr); the way back carries the factor 1 / (n0 * n1 * n2).
 *  In the spinor case (nspin = 2) a column has 2 * ngk elements: first up, then dn. */
struct Local_job
{
    std::array<int, 3> box;
    int ngk{0};
    int nvec{0};
    int nspin{1};
    /* device: position of each G+k vector in the FFT box [ngk] */
    int const* box_index{nullptr};
    /* device: kinetic energy [ngk] */
    double const* ekin{nullptr};
    /* device: potential on the FFT box. nspin = 1: v[0]; nspin = 2: up-up, dn-dn, Bx, By with H_ud = Bx - i By */
    std::array<double const*, 4> v{nullptr, nullptr, nullptr, nullptr};
    /* device */
    complex_t const* psi{nullptr};
    int ld_psi{0};
    /* device, overwritten */
    complex_t* hpsi{nullptr};
    int ld_hpsi{0};
};

/// Add sum_j weight_j |psi_j(r)|^2 to the density on the FFT box.
/** Several jobs may add to the same rho. For spinors: rho[0] += |up|^2, rho[1] += |dn|^2, rho[2] += 2 Re(up dn*),
 *  rho[3] -= 2 Im(up dn*). */
struct Density_job
{
    std::array<int, 3> box;
    int ngk{0};
    int nvec{0};
    int nspin{1};
    int const* box_index{nullptr};
    complex_t const* psi{nullptr};
    int ld_psi{0};
    std::vector<double> weight;
    std::array<double*, 4> rho{nullptr, nullptr, nullptr, nullptr};
};

/// C = alpha * op(A) * op(B) + beta * C. op is 'N' or 'C'. Any of m, n, k can be zero.
struct Gemm_job
{
    char op_a{'N'};
    char op_b{'N'};
    int m{0};
    int n{0};
    int k{0};
    complex_t alpha{1, 0};
    complex_t const* a{nullptr};
    int lda{0};
    complex_t const* b{nullptr};
    int ldb{0};
    complex_t beta{0, 0};
    complex_t* c{nullptr};
    int ldc{0};
};

/// Cholesky factorization A = U^H U; the upper triangle of A is replaced by U.
struct Potrf_job
{
    int n{0};
    complex_t* a{nullptr};
    int lda{0};
    /* out: 0 - success, i > 0 - leading minor of order i is not positive definite (or not finite) */
    int info{0};
};

/// Solve X U = B for the upper triangular U; B [m, n] is replaced by X.
struct Trsm_job
{
    int m{0};
    int n{0};
    complex_t const* u{nullptr};
    int ldu{0};
    complex_t* b{nullptr};
    int ldb{0};
};

/// All eigen-values (ascending) and eigen-vectors of a Hermitian matrix (upper triangle is referenced).
struct Heevd_job
{
    int n{0};
    /* device: on output contains the eigen-vectors */
    complex_t* a{nullptr};
    int lda{0};
    /* out, host [n] */
    std::vector<double> eval;
    /* out: 0 - success, -1 - the matrix contains infinite numbers or NaNs, otherwise the solver has failed */
    int info{0};
    /* out: what is known about a failure; empty after success */
    std::string message;
    /* out: 0 - solved at once, 1 - by the library with its order reversed, 2 - by LAPACK on the host */
    int num_repeated{0};
};

/// Solve one problem with LAPACK; the matrix is in the memory of the host.
void
heevd_host(Heevd_job& job__);

/// Preconditioned, normalized residuals.
/** r_j = hpsi_j - e_j * spsi_j; norm_j = |r_j|; r_j(i) /= p with x = h_diag(i) - o_diag(i) * e_j and
 *  p = 0.5 * (1 + x + sqrt(1 + (x - 1)^2)); r_j /= |r_j| (left as zero if the norm is zero). */
struct Residual_job
{
    int m{0};
    int n{0};
    complex_t const* hpsi{nullptr};
    int ld_hpsi{0};
    complex_t const* spsi{nullptr};
    int ld_spsi{0};
    complex_t* res{nullptr};
    int ld_res{0};
    double const* h_diag{nullptr};
    double const* o_diag{nullptr};
    std::vector<double> eval;
    /* out, host [n]: norms of the raw residuals */
    std::vector<double> norm;
};

/// Copy columns: dst(:, j) = src(:, col[j]). Source and destination do not overlap.
struct Copy_job
{
    int m{0};
    complex_t const* src{nullptr};
    int ld_src{0};
    std::vector<int> col;
    complex_t* dst{nullptr};
    int ld_dst{0};
};

/// Projectors of atoms from the functions of atom types: dst(i, j) = src(i, col[j]) * phase(i, phase_col[j]).
/** All matrices have m rows and are stored without gaps. */
struct Projector_job
{
    int m{0};
    complex_t const* src{nullptr};
    complex_t const* phase{nullptr};
    std::vector<int> col;
    std::vector<int> phase_col;
    complex_t* dst{nullptr};
};

/// Kinds of calls of a backend for the statistics.
enum class work_t
{
    local,
    density,
    /* products with A^H, that is overlaps and projections, and all others */
    overlap,
    rotate,
    potrf,
    trsm,
    heevd,
    residuals,
    copy,
    projectors,
    transfer,
    num
};

inline char const*
to_string(work_t work__)
{
    static char const* const names[] = {"apply_local", "add_density", "gemm A^H B", "gemm A z",   "potrf",    "trsm",
                                        "heevd",       "residuals",   "copy",       "projectors", "transfers"};
    return names[static_cast<int>(work__)];
}

/// All calls of one kind.
struct Work_time
{
    int64_t num_calls{0};
    int64_t num_jobs{0};
    double flops{0};
    /* from the time when the device was ready for the call to the end of its last kernel */
    double seconds{0};
};

/// Counters which show how well the work is stacked.
/// Calls of the eigen-solver library for matrices of similar size.
struct Eig_batches
{
    /* number of calls, of matrices and of calls with a single matrix; largest number of matrices in a call */
    int64_t num_calls{0};
    int64_t num_matrices{0};
    int64_t num_alone{0};
    int64_t largest{0};
};

struct Backend_stats
{
    /* number of jobs received */
    int64_t num_jobs{0};
    /* number of FFTs, individual and as launched calls */
    int64_t num_fft{0};
    int64_t num_fft_calls{0};
    /* number of kernel or library calls launched on the device */
    int64_t num_device_calls{0};
    /* number of times the host waited for the device */
    int64_t num_waits{0};
    size_t bytes_allocated{0};
    size_t bytes_peak{0};
    /* copies of arrays between host and device: number and size */
    int64_t num_copies{0};
    size_t bytes_to_device{0};
    size_t bytes_to_host{0};
    /* eigen-value problems: matrices with NaN; solutions of the batched solver which were rejected and computed again
     * one by one; those which failed again; those of them which LAPACK has solved on the host after that */
    int64_t num_eig_bad_input{0};
    int64_t num_eig_repeated{0};
    int64_t num_eig_failed{0};
    int64_t num_eig_host{0};
    /* why the first solution was rejected */
    std::string first_eig_repeated;
    /* seconds which the host has spent in all calls of the backend and the part of it in which it only waited for the
     * device; what is left is the preparation of launches */
    double seconds{0};
    double seconds_waiting{0};
    /* batches of the eigen-solver by the size of the matrices after padding, up to eig_sizes[i], the last ones are larger;
     * parts of the seconds above: questions for the size of the work space and how many, calls of the library, waiting for
     * the results */
    static constexpr std::array<int, 6> eig_sizes{32, 128, 256, 512, 1024, 1 << 30};
    std::array<Eig_batches, 6> eig;
    int64_t num_eig_queries{0};
    double seconds_eig_queries{0};
    double seconds_eig_library{0};
    double seconds_eig_waiting{0};
    /* time on the device for each kind of calls, and the time between the calls when the queue of this backend was empty;
     * only a backend for a device fills it */
    std::array<Work_time, static_cast<int>(work_t::num)> work;
    double seconds_between{0};
};

class Backend
{
  public:
    virtual ~Backend() = default;

    virtual std::string
    name() const = 0;

    /* memory; allocate() throws std::bad_alloc if the device is full */
    virtual void*
    allocate(size_t bytes__) = 0;
    virtual void
    deallocate(void* ptr__) noexcept = 0;
    /// Bytes that can still be allocated.
    virtual size_t
    available() const = 0;
    virtual void
    copy_to_device(void* dst__, void const* src__, size_t bytes__) = 0;
    virtual void
    copy_to_host(void* dst__, void const* src__, size_t bytes__) = 0;
    virtual void
    zero(void* ptr__, size_t bytes__) = 0;
    /// The contents are not needed any more. A backend which looks for mistakes fills the memory with NaN.
    virtual void
    discard(void*, size_t)
    {
    }

    /* batched kernels */
    virtual void
    apply_local(std::vector<Local_job> const& jobs__) = 0;
    virtual void
    add_density(std::vector<Density_job> const& jobs__) = 0;
    virtual void
    gemm(std::vector<Gemm_job> const& jobs__) = 0;
    virtual void
    potrf(std::vector<Potrf_job>& jobs__) = 0;
    virtual void
    trsm(std::vector<Trsm_job> const& jobs__) = 0;
    virtual void
    heevd(std::vector<Heevd_job>& jobs__) = 0;
    virtual void
    residuals(std::vector<Residual_job>& jobs__) = 0;
    virtual void
    copy(std::vector<Copy_job> const& jobs__) = 0;
    virtual void
    make_projectors(std::vector<Projector_job> const& jobs__) = 0;

    virtual Backend_stats
    stats() const = 0;
    virtual void
    reset_stats() = 0;
};

/// Create a backend: "cpu", "cuda" or "auto" (cuda if it is compiled in and a device is present).
/** \param share__  Part of the device memory which this backend may take if several of them work on the same device. */
std::unique_ptr<Backend>
make_backend(std::string const& name__, double share__ = 1);

/// Typed device array which returns its memory to the backend.
template <typename T>
class Device_array
{
  private:
    Backend* backend_{nullptr};
    T* ptr_{nullptr};
    size_t size_{0};

  public:
    Device_array() = default;
    Device_array(Backend& backend__, size_t size__)
        : backend_{&backend__}
        , size_{size__}
    {
        if (size__) {
            ptr_ = static_cast<T*>(backend__.allocate(size__ * sizeof(T)));
        }
    }
    Device_array(Device_array const&) = delete;
    Device_array&
    operator=(Device_array const&) = delete;
    Device_array(Device_array&& src__) noexcept
    {
        *this = std::move(src__);
    }
    Device_array&
    operator=(Device_array&& src__) noexcept
    {
        if (this != &src__) {
            this->reset();
            std::swap(backend_, src__.backend_);
            std::swap(ptr_, src__.ptr_);
            std::swap(size_, src__.size_);
        }
        return *this;
    }
    ~Device_array()
    {
        this->reset();
    }
    void
    reset() noexcept
    {
        if (ptr_) {
            backend_->deallocate(ptr_);
        }
        ptr_     = nullptr;
        size_    = 0;
        backend_ = nullptr;
    }
    T*
    data() const
    {
        return ptr_;
    }
    size_t
    size() const
    {
        return size_;
    }
    void
    upload(T const* src__)
    {
        if (size_) {
            backend_->copy_to_device(ptr_, src__, size_ * sizeof(T));
        }
    }
    void
    download(T* dst__) const
    {
        if (size_) {
            backend_->copy_to_host(dst__, ptr_, size_ * sizeof(T));
        }
    }
};

} // namespace sirius::stacked

#endif
