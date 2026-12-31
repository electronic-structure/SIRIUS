/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file fft.hpp
 *
 *  \brief Contains helper functions for the interface with SpFFT library.
 */

#ifndef __FFT_HPP__
#define __FFT_HPP__

#include <spfft/spfft.hpp>
#include <spfft/mpi.hpp>
#if defined(SPFFT_GPU)
#include <spfft/gpu.hpp>
#endif
#include <complex>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include "core/splindex.hpp"
#include "core/mpi/communicator.hpp"
#include "core/memory.hpp"
#include "core/typedefs.hpp"

namespace sirius {

/// FFT-related functions and objects.
namespace fft {

/// Type of the transform.
enum class transform_t
{
    /// Complex-to-complex transform.
    c2c,
    /// Real-to-complex transform (for the reduced set of G-vectors).
    r2c
};

/// Space-domain (real-space) buffer of the FFT.
/** In SpFFT 1.x the space-domain buffer was owned by the library and could be shared between transforms created
 *  from the same spfft::Grid. In SpFFT 2.x all buffers are owned by the caller. This class provides the
 *  buffer, which can be shared between several transforms with the same real-space distribution. The host and
 *  device parts are allocated on first use. */
template <typename T>
class Space_domain_buffer
{
  private:
    /// Size of the buffer in number of complex elements.
    size_t size_{0};
    /// Use pinned host memory (when the transforms are executed on a GPU).
    bool pinned_{false};
    /// Host part of the buffer.
    mdarray<std::complex<T>, 1> host_;
    /// Device part of the buffer.
    mdarray<std::complex<T>, 1> device_;
    /// True if the host part is allocated.
    bool host_allocated_{false};
    /// True if the device part is allocated.
    bool device_allocated_{false};

  public:
    /// Constructor.
    /** \param [in] size     Number of complex elements in the local part of the real-space grid.
     *  \param [in] pinned   Allocate pinned host memory. */
    Space_domain_buffer(size_t size__, bool pinned__ = false)
        : size_{size__}
        , pinned_{pinned__}
    {
    }

    /// Size of the buffer in number of complex elements.
    auto
    size() const
    {
        return size_;
    }

    /// Return pointer to the buffer in the given memory location.
    std::complex<T>*
    at(device_t pu__)
    {
        if (size_ == 0) {
            return nullptr;
        }
        switch (pu__) {
            case device_t::CPU: {
                if (!host_allocated_) {
                    host_ = mdarray<std::complex<T>, 1>({size_}, pinned_ ? memory_t::host_pinned : memory_t::host,
                                                        mdarray_label("fft::Space_domain_buffer.host"));
                    host_allocated_ = true;
                }
                return host_.at(memory_t::host);
            }
            case device_t::GPU: {
                if (!device_allocated_) {
                    device_ = mdarray<std::complex<T>, 1>({size_}, memory_t::device,
                                                          mdarray_label("fft::Space_domain_buffer.device"));
                    device_allocated_ = true;
                }
                return device_.at(memory_t::device);
            }
        }
        return nullptr;
    }
};

/// Wrapper for a SpFFT complex-to-complex or real-to-complex plan together with its space-domain buffer.
/** The interface follows the one of spfft::Transform from SpFFT 1.x: the transform from the plane-wave
 *  coefficients to the real-space grid (backward) stores the result in the space-domain buffer, and the transform
 *  to the plane-wave coefficients (forward) takes its input from this buffer.
 *
 *  Frequency-domain input and output pointers may reside in host or device memory if the transform is executed
 *  on a GPU. */
template <typename T>
class Transform
{
  private:
    /// Complex-to-complex plan.
    std::optional<spfft::Plan3DSparseC2C<T>> c2c_;
    /// Real-to-complex plan.
    std::optional<spfft::Plan3DSparseR2C<T>> r2c_;
    /// Type of the transform.
    transform_t type_;
    /// Processing unit of the transform.
    device_t pu_;
    /// FFT communicator.
    MPI_Comm comm_{MPI_COMM_SELF};
    /// Space-domain buffer.
    std::shared_ptr<Space_domain_buffer<T>> buf_;

    std::complex<T>*
    buffer_ptr(device_t pu__)
    {
        if (pu__ == device_t::GPU && pu_ != device_t::GPU) {
            throw std::runtime_error("fft::Transform: GPU space-domain buffer requested for a host transform");
        }
        return buf_->at(pu__);
    }

  public:
    /// Constructor.
    /** \param [in] pu                  Processing unit.
     *  \param [in] type                Type of the transform.
     *  \param [in] dim_x               Size of the FFT grid along x.
     *  \param [in] dim_y               Size of the FFT grid along y.
     *  \param [in] dim_z               Size of the FFT grid along z.
     *  \param [in] local_z_length      Number of local z-planes of the real-space grid.
     *  \param [in] num_local_elements  Number of local frequency-domain elements.
     *  \param [in] indices             Frequency-domain (x,y,z) index triplets.
     *  \param [in] comm                FFT communicator.
     *  \param [in] buf                 Shared space-domain buffer (created if not provided).
     *  \param [in] num_threads         Number of threads (library default if not positive).
     */
    Transform(device_t pu__, transform_t type__, int dim_x__, int dim_y__, int dim_z__, int local_z_length__,
              int num_local_elements__, int const* indices__, mpi::Communicator const& comm__,
              std::shared_ptr<Space_domain_buffer<T>> buf__ = nullptr, int num_threads__ = -1)
        : type_{type__}
        , pu_{pu__}
        , comm_{comm__.native()}
        , buf_{buf__}
    {
        spfft::Options opts;
        opts.set_processing_unit(pu__ == device_t::GPU ? spfft::ProcessingUnit::GPU : spfft::ProcessingUnit::Host);
        if (num_threads__ > 0) {
            opts.set_num_threads(num_threads__);
        }
#if defined(SPFFT_GPU)
        if (pu__ == device_t::GPU) {
            /* enqueue on the legacy default stream: SIRIUS kernels and its (blocking) streams are ordered with it,
               so SpFFT needs no host synchronization for device input and output */
            spfft::gpu::set_stream(opts, nullptr);
        }
#endif

        std::span<int const> indices(indices__, 3 * static_cast<size_t>(num_local_elements__));

        if (comm__.size() == 1) {
            if (type__ == transform_t::c2c) {
                c2c_.emplace(1, dim_x__, dim_y__, dim_z__, indices, opts);
            } else {
                r2c_.emplace(1, dim_x__, dim_y__, dim_z__, indices, opts);
            }
        } else {
            auto comm = spfft::mpi::make_communicator(comm__.native());
            if (type__ == transform_t::c2c) {
                c2c_.emplace(comm, 1, dim_x__, dim_y__, dim_z__, local_z_length__, indices, opts);
            } else {
                r2c_.emplace(comm, 1, dim_x__, dim_y__, dim_z__, local_z_length__, indices, opts);
            }
        }

        if (!buf_) {
            buf_ = std::make_shared<Space_domain_buffer<T>>(this->local_slice_size(), pu__ == device_t::GPU);
        }
        if (buf_->size() < static_cast<size_t>(this->local_slice_size())) {
            throw std::runtime_error("fft::Transform: space-domain buffer is too small");
        }
    }

    /// Type of the transform.
    auto
    type() const
    {
        return type_;
    }

    /// Processing unit of the transform.
    auto
    processing_unit() const
    {
        return pu_;
    }

    /// FFT communicator.
    auto
    communicator() const
    {
        return comm_;
    }

    /// Shared space-domain buffer.
    auto
    space_domain_buffer() const
    {
        return buf_;
    }

    int
    dim_x() const
    {
        return c2c_ ? c2c_->dim_x() : r2c_->dim_x();
    }

    int
    dim_y() const
    {
        return c2c_ ? c2c_->dim_y() : r2c_->dim_y();
    }

    int
    dim_z() const
    {
        return c2c_ ? c2c_->dim_z() : r2c_->dim_z();
    }

    /// Number of local z-planes of the real-space grid.
    int
    local_z_length() const
    {
        return c2c_ ? c2c_->dim_z_local() : r2c_->dim_z_local();
    }

    /// Offset of the local z-planes of the real-space grid.
    int
    local_z_offset() const
    {
        return c2c_ ? c2c_->local_z_offset() : r2c_->local_z_offset();
    }

    /// Number of local real-space points.
    int
    local_slice_size() const
    {
        return this->dim_x() * this->dim_y() * this->local_z_length();
    }

    /// Number of local frequency-domain elements.
    int
    num_local_elements() const
    {
        return c2c_ ? c2c_->num_local_elements() : r2c_->num_local_elements();
    }

    /// Number of global frequency-domain elements.
    long long
    num_global_elements() const
    {
        return c2c_ ? c2c_->num_global_elements() : r2c_->num_global_elements();
    }

    /// Pointer to the space-domain data.
    /** The data is complex for C2C transforms and real for R2C transforms. */
    T*
    space_domain_data(device_t pu__)
    {
        return reinterpret_cast<T*>(this->buffer_ptr(pu__));
    }

    /// Transform from the frequency domain to the space domain.
    /** \param [in] input            Frequency-domain data (complex values, host or device memory).
     *  \param [in] output_location  Location of the space-domain buffer to store the result. */
    void
    backward(std::complex<T> const* input__, device_t output_location__)
    {
        auto out = this->buffer_ptr(output_location__);
        if (c2c_) {
            c2c_->backward(input__, out);
        } else {
            r2c_->backward(input__, reinterpret_cast<T*>(out));
        }
    }

    void
    backward(T const* input__, device_t output_location__)
    {
        this->backward(reinterpret_cast<std::complex<T> const*>(input__), output_location__);
    }

    /// Transform from the frequency domain to a given space-domain array instead of the space-domain buffer.
    /** \param [in]  input   Frequency-domain data (complex values, host or device memory).
     *  \param [out] output  Space-domain data (host or device memory) in the format of space_domain_data(). */
    void
    backward(std::complex<T> const* input__, T* output__)
    {
        if (c2c_) {
            c2c_->backward(input__, reinterpret_cast<std::complex<T>*>(output__));
        } else {
            r2c_->backward(input__, output__);
        }
    }

    /// Transform from the space domain to the frequency domain.
    /** \param [in]  input_location  Location of the space-domain buffer with the input data.
     *  \param [out] output          Frequency-domain data (complex values, host or device memory).
     *  \param [in]  scaling         Scaling of the output. */
    void
    forward(device_t input_location__, std::complex<T>* output__,
            spfft::ScalingType scaling__ = spfft::ScalingType::None)
    {
        auto in = this->buffer_ptr(input_location__);
        if (c2c_) {
            c2c_->forward(in, output__, scaling__);
        } else {
            r2c_->forward(reinterpret_cast<T const*>(in), output__, scaling__);
        }
    }

    void
    forward(device_t input_location__, T* output__, spfft::ScalingType scaling__ = spfft::ScalingType::None)
    {
        this->forward(input_location__, reinterpret_cast<std::complex<T>*>(output__), scaling__);
    }

    /// Transform from a given space-domain array instead of the space-domain buffer to the frequency domain.
    /** \param [in]  input    Space-domain data (host or device memory) in the format of space_domain_data().
     *  \param [out] output   Frequency-domain data (complex values, host or device memory).
     *  \param [in]  scaling  Scaling of the output. */
    void
    forward(T const* input__, std::complex<T>* output__, spfft::ScalingType scaling__ = spfft::ScalingType::None)
    {
        if (c2c_) {
            c2c_->forward(reinterpret_cast<std::complex<T> const*>(input__), output__, scaling__);
        } else {
            r2c_->forward(input__, output__, scaling__);
        }
    }

    /// Transform complex space-domain data from a given array to the frequency domain (C2C transforms only).
    /** \param [in]  input    Space-domain data of local_slice_size() elements (host or device memory).
     *  \param [out] output   Frequency-domain data (complex values, host or device memory).
     *  \param [in]  scaling  Scaling of the output. */
    void
    forward(std::complex<T> const* input__, std::complex<T>* output__,
            spfft::ScalingType scaling__ = spfft::ScalingType::None)
    {
        if (!c2c_) {
            throw std::runtime_error("fft::Transform: complex space-domain input requires a C2C transform");
        }
        c2c_->forward(input__, output__, scaling__);
    }

    /// Fused backward transform, pointwise multiplication by a real field and forward transform.
    /** Equivalent to backward(), multiplication of the space-domain data by \p multiplier and forward(), but the
     *  space-domain buffer is neither used nor modified.
     *  \param [in]  input       Frequency-domain input (complex values, host or device memory).
     *  \param [in]  multiplier  Real field of local_slice_size() elements (host or device memory).
     *  \param [out] output      Frequency-domain output (complex values, host or device memory); must not overlap
     *                           with \p input.
     *  \param [in]  scaling     Scaling of the output. */
    void
    backward_multiply_forward(std::complex<T> const* input__, T const* multiplier__, std::complex<T>* output__,
                              spfft::ScalingType scaling__ = spfft::ScalingType::None)
    {
        if (c2c_) {
            c2c_->backward_multiply_forward(input__, multiplier__, output__, scaling__);
        } else {
            r2c_->backward_multiply_forward(input__, multiplier__, output__, scaling__);
        }
    }

    void
    backward_multiply_forward(T const* input__, T const* multiplier__, T* output__,
                              spfft::ScalingType scaling__ = spfft::ScalingType::None)
    {
        this->backward_multiply_forward(reinterpret_cast<std::complex<T> const*>(input__), multiplier__,
                                        reinterpret_cast<std::complex<T>*>(output__), scaling__);
    }
};

/// Type traits to handle SpFFT transform for different precision type.
template <typename T>
struct SpFFT_Transform
{
};

/// Specialization of SpFFT_Transform for double.
template <>
struct SpFFT_Transform<double>
{
    using type = Transform<double>;
};

/// Specialization of SpFFT_Transform for complex<double>.
template <>
struct SpFFT_Transform<std::complex<double>>
{
    using type = Transform<double>;
};

#ifdef SIRIUS_USE_FP32
/// Specialization of SpFFT_Transform for float.
template <>
struct SpFFT_Transform<float>
{
    using type = Transform<float>;
};

/// Specialization of SpFFT_Transform for complex<float>.
template <>
struct SpFFT_Transform<std::complex<float>>
{
    using type = Transform<float>;
};
#endif

template <typename T>
using spfft_transform_type = typename SpFFT_Transform<T>::type;

/// Space-domain buffer shared between transforms (replaces spfft::Grid of SpFFT 1.x).
template <typename T>
using spfft_grid_type = Space_domain_buffer<real_type<T>>;

/// Mapping between processing unit and SIRIUS memory types.
inline memory_t
spfft_memory_t(device_t pu__)
{
    switch (pu__) {
        case device_t::CPU: {
            return memory_t::host;
        }
        case device_t::GPU: {
            return memory_t::device;
        }
    }
    throw std::runtime_error("spfft_memory_t(): wrong processing unit");
}

template <typename F, typename T, typename... Args>
using enable_return =
        typename std::enable_if<std::is_same<typename std::invoke_result_t<F, Args...>, T>::value, void>::type;

/// Load data from real-valued lambda.
template <typename T, typename F>
inline enable_return<F, T, int>
spfft_input(spfft_transform_type<T>& spfft__, F&& fr__)
{
    switch (spfft__.type()) {
        case transform_t::c2c: {
            auto ptr = reinterpret_cast<std::complex<T>*>(spfft__.space_domain_data(device_t::CPU));
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < spfft__.local_slice_size(); i++) {
                ptr[i] = std::complex<T>(fr__(i), 0.0);
            }
            break;
        }
        case transform_t::r2c: {
            auto ptr = reinterpret_cast<T*>(spfft__.space_domain_data(device_t::CPU));
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < spfft__.local_slice_size(); i++) {
                ptr[i] = fr__(i);
            }
            break;
        }
        default: {
            throw std::runtime_error("wrong spfft type");
        }
    }
}

/// Load data from complex-valued lambda.
template <typename T, typename F>
inline enable_return<F, std::complex<T>, int>
spfft_input(spfft_transform_type<T>& spfft__, F&& fr__)
{
    switch (spfft__.type()) {
        case transform_t::c2c: {
            auto ptr = reinterpret_cast<std::complex<T>*>(spfft__.space_domain_data(device_t::CPU));
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < spfft__.local_slice_size(); i++) {
                ptr[i] = fr__(i);
            }
            break;
        }
        case transform_t::r2c: {
        }
        default: {
            throw std::runtime_error("wrong spfft type");
        }
    }
}

/// Input CPU data to CPU buffer of SpFFT.
template <typename T>
inline void
spfft_input(spfft_transform_type<T>& spfft__, T const* data__)
{
    spfft_input<T>(spfft__, [&](int ir) -> T { return data__[ir]; });
}

template <typename T>
inline void
spfft_input(spfft_transform_type<T>& spfft__, std::complex<T> const* data__)
{
    spfft_input<T>(spfft__, [&](int ir) -> std::complex<T> { return data__[ir]; });
}

template <typename T, typename F>
inline void
spfft_multiply(spfft_transform_type<T>& spfft__, F&& fr__)
{
    switch (spfft__.type()) {
        case transform_t::c2c: {
            auto ptr = reinterpret_cast<std::complex<T>*>(spfft__.space_domain_data(device_t::CPU));
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < spfft__.local_slice_size(); i++) {
                ptr[i] *= fr__(i);
            }
            break;
        }
        case transform_t::r2c: {
            auto ptr = reinterpret_cast<T*>(spfft__.space_domain_data(device_t::CPU));
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < spfft__.local_slice_size(); i++) {
                ptr[i] *= fr__(i);
            }
            break;
        }
        default: {
            throw std::runtime_error("wrong spfft type");
        }
    }
}

/// Output CPU data from the CPU buffer of SpFFT.
template <typename T>
inline void
spfft_output(spfft_transform_type<T>& spfft__, T* data__)
{
    switch (spfft__.type()) {
        case transform_t::c2c: {
            auto ptr = reinterpret_cast<std::complex<T>*>(spfft__.space_domain_data(device_t::CPU));
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < spfft__.local_slice_size(); i++) {
                data__[i] = std::real(ptr[i]);
            }
            break;
        }
        case transform_t::r2c: {
            auto ptr = reinterpret_cast<T*>(spfft__.space_domain_data(device_t::CPU));
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < spfft__.local_slice_size(); i++) {
                data__[i] = ptr[i];
            }
            break;
        }
        default: {
            throw std::runtime_error("wrong spfft type");
        }
    }
}

template <typename T>
inline void
spfft_output(spfft_transform_type<T>& spfft__, std::complex<T>* data__)
{
    switch (spfft__.type()) {
        case transform_t::c2c: {
            auto ptr = reinterpret_cast<std::complex<T>*>(spfft__.space_domain_data(device_t::CPU));
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < spfft__.local_slice_size(); i++) {
                data__[i] = ptr[i];
            }
            break;
        }
        case transform_t::r2c: {
            /* can't be a R2C transform and complex output data */
        }
        default: {
            throw std::runtime_error("wrong spfft type");
        }
    }
}

/// Total size of the SpFFT transformation grid.
template <typename T>
inline size_t
spfft_grid_size(T const& spfft__)
{
    return spfft__.dim_x() * spfft__.dim_y() * spfft__.dim_z();
}

/// Local size of the SpFFT transformation grid.
template <typename T>
inline size_t
spfft_grid_size_local(T const& spfft__)
{
    return spfft__.local_slice_size();
}

/// Split z-dimenstion of size_z between MPI ranks of the FFT communicator.
/** SpFFT works with any z-distribution of the real-space FFT buffer. Here we split the z-dimenstion
 *  using block distribution. */
inline auto
split_z_dimension(int size_z__, mpi::Communicator const& comm_fft__)
{
    return splindex_block<>(size_z__, n_blocks(comm_fft__.size()), block_id(comm_fft__.rank()));
}

} // namespace fft

} // namespace sirius

#endif // __FFT_HPP__

/** \page ft_pw Fourier transform and plane wave normalization
 *
 *  FFT convention:
 *  \f[
 *      f({\bf r}) = \sum_{{\bf G}} e^{i{\bf G}{\bf r}} f({\bf G})
 *  \f]
 *  is a \em backward transformation from a set of pw coefficients to a function.
 *
 *  \f[
 *      f({\bf G}) = \frac{1}{\Omega} \int e^{-i{\bf G}{\bf r}} f({\bf r}) d {\bf r} =
 *          \frac{1}{N} \sum_{{\bf r}_j} e^{-i{\bf G}{\bf r}_j} f({\bf r}_j)
 *  \f]
 *  is a \em forward transformation from a function to a set of coefficients.

 *  We use plane waves in two different cases: a) plane waves (or augmented plane waves in the case of APW+lo method)
 *  as a basis for expanding Kohn-Sham wave functions and b) plane waves are used to expand charge density and
 *  potential. When we are dealing with plane wave basis functions it is convenient to adopt the following
 *  normalization:
 *  \f[
 *      \langle {\bf r} |{\bf G+k} \rangle = \frac{1}{\sqrt \Omega} e^{i{\bf (G+k)r}}
 *  \f]
 *  such that
 *  \f[
 *      \langle {\bf G+k} |{\bf G'+k} \rangle_{\Omega} = \delta_{{\bf GG'}}
 *  \f]
 *  in the unit cell. However, for the expansion of periodic functions such as density or potential, the following
 *  convention is more appropriate:
 *  \f[
 *      \rho({\bf r}) = \sum_{\bf G} e^{i{\bf Gr}} \rho({\bf G})
 *  \f]
 *  where
 *  \f[
 *      \rho({\bf G}) = \frac{1}{\Omega} \int_{\Omega} e^{-i{\bf Gr}} \rho({\bf r}) d{\bf r} =
 *          \frac{1}{\Omega} \sum_{{\bf r}_i} e^{-i{\bf Gr}_i} \rho({\bf r}_i) \frac{\Omega}{N} =
 *          \frac{1}{N} \sum_{{\bf r}_i} e^{-i{\bf Gr}_i} \rho({\bf r}_i)
 *  \f]
 *  i.e. with such convention the plane-wave expansion coefficients are obtained with a normalized FFT.
 */
