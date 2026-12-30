/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>
#include <sirius_init.hpp>
#include <testing.hpp>
#include "core/wf/wave_functions.hpp"

using namespace sirius;

template <typename T, typename F>
int
test_axpby_and_scatter(std::shared_ptr<fft::Gvec> const& gvec, int num_bands, double tol)
{
    std::vector<int> nmt;
    wf::Wave_functions<T> x(gvec, nmt, wf::num_mag_dims(0), wf::num_bands(num_bands), memory_t::host);
    wf::Wave_functions<T> y_host(gvec, nmt, wf::num_mag_dims(0), wf::num_bands(num_bands), memory_t::host);
    wf::Wave_functions<T> y_dev(gvec, nmt, wf::num_mag_dims(0), wf::num_bands(num_bands), memory_t::host);

    sirius::randomize(x);
    sirius::randomize(y_host);
    wf::copy(memory_t::host, y_host, wf::spin_index(0), wf::band_range(0, num_bands), y_dev, wf::spin_index(0),
             wf::band_range(0, num_bands));

    int const ld = y_host.ld();
    std::vector<std::complex<double>> ref(static_cast<size_t>(num_bands) * ld);
    for (int i = 0; i < num_bands; i++) {
        auto py = y_host.at(memory_t::host, 0, wf::spin_index(0), wf::band_index(i));
        for (int j = 0; j < ld; j++) {
            ref[static_cast<size_t>(i) * ld + j] = std::complex<double>(py[j].real(), py[j].imag());
        }
    }

    std::vector<F> alpha(num_bands);
    std::vector<F> beta(num_bands);
    for (int i = 0; i < num_bands; i++) {
        if constexpr (is_real_v<F>) {
            alpha[i] = static_cast<F>(i == 0 ? 0.0 : (0.25 * (i + 1)));
            beta[i]  = static_cast<F>(i == 1 ? 0.0 : (-0.3 * (i + 1)));
        } else {
            using R  = real_type<F>;
            alpha[i] = (i == 0) ? F(0, 0) : F(static_cast<R>(0.25 * (i + 1)), static_cast<R>(-0.15 * (i + 1)));
            beta[i]  = (i == 1) ? F(0, 0) : F(static_cast<R>(-0.3 * (i + 1)), static_cast<R>(0.2 * (i + 1)));
        }
    }

    auto to_cd = [](F v) -> std::complex<double> {
        if constexpr (is_real_v<F>) {
            return std::complex<double>(static_cast<double>(v), 0.0);
        } else {
            return std::complex<double>(static_cast<double>(v.real()), static_cast<double>(v.imag()));
        }
    };

    auto check_against_ref = [&](wf::Wave_functions<T> const& wf_actual, char const* label) -> int {
        double max_err{0.0};
        for (int i = 0; i < num_bands; i++) {
            auto pa = wf_actual.at(memory_t::host, 0, wf::spin_index(0), wf::band_index(i));
            for (int j = 0; j < ld; j++) {
                double err = std::abs(std::complex<double>(pa[j].real(), pa[j].imag()) -
                                      ref[static_cast<size_t>(i) * ld + j]);
                if (!std::isfinite(err)) {
                    std::printf("test_wf_axpby [%s] failed: non-finite error at band=%d row=%d\n", label, i, j);
                    return 1;
                }
                if (err > max_err) {
                    max_err = err;
                }
            }
        }
        if (max_err > tol) {
            std::printf("test_wf_axpby [%s] failed: max_err=%g > tol=%g\n", label, max_err, tol);
            return 1;
        }
        return 0;
    };

    /* 1. General axpby (x != nullptr, including alpha == 0 and beta == 0 lanes) */
    for (int i = 0; i < num_bands; i++) {
        auto px = x.at(memory_t::host, 0, wf::spin_index(0), wf::band_index(i));
        auto a  = to_cd(alpha[i]);
        auto b  = to_cd(beta[i]);
        for (int j = 0; j < ld; j++) {
            auto xv                              = std::complex<double>(px[j].real(), px[j].imag());
            ref[static_cast<size_t>(i) * ld + j] = a * xv + b * ref[static_cast<size_t>(i) * ld + j];
        }
    }
    wf::axpby(memory_t::host, wf::spin_range(0), wf::band_range(0, num_bands), alpha.data(), &x, beta.data(), &y_host);
    if (check_against_ref(y_host, "host_axpby_xy") != 0) {
        return 1;
    }

#if defined(SIRIUS_GPU)
    bool const use_gpu = (acc::num_devices() > 0);
    if (use_gpu) {
        x.allocate(memory_t::device);
        x.copy_to(memory_t::device);
        y_dev.allocate(memory_t::device);
        y_dev.copy_to(memory_t::device);
        wf::axpby(memory_t::device, wf::spin_range(0), wf::band_range(0, num_bands), alpha.data(), &x, beta.data(),
                  &y_dev);
        y_dev.copy_to(memory_t::host);
        if (check_against_ref(y_dev, "gpu_axpby_xy") != 0) {
            return 1;
        }
    }
#endif

    /* 2. In-place scale axpby (x == nullptr) */
    for (int i = 0; i < num_bands; i++) {
        auto b = to_cd(beta[i]);
        for (int j = 0; j < ld; j++) {
            ref[static_cast<size_t>(i) * ld + j] = b * ref[static_cast<size_t>(i) * ld + j];
        }
    }
    wf::axpby(memory_t::host, wf::spin_range(0), wf::band_range(0, num_bands), static_cast<F const*>(nullptr),
              static_cast<wf::Wave_functions<T> const*>(nullptr), beta.data(), &y_host);
    if (check_against_ref(y_host, "host_axpby_scale") != 0) {
        return 1;
    }
#if defined(SIRIUS_GPU)
    if (use_gpu) {
        wf::axpby(memory_t::device, wf::spin_range(0), wf::band_range(0, num_bands), static_cast<F const*>(nullptr),
                  static_cast<wf::Wave_functions<T> const*>(nullptr), beta.data(), &y_dev);
        y_dev.copy_to(memory_t::host);
        if (check_against_ref(y_dev, "gpu_axpby_scale") != 0) {
            return 1;
        }
    }
#endif

    /* 3. axpy_scatter on a non-contiguous unique band subset */
    std::vector<int> idx = {num_bands - 1, 1, num_bands / 2, 0};
    int const n_scat     = static_cast<int>(idx.size());
    for (int i = 0; i < n_scat; i++) {
        auto px = x.at(memory_t::host, 0, wf::spin_index(0), wf::band_index(i));
        auto a  = to_cd(alpha[i]);
        int ii  = idx[i];
        for (int j = 0; j < ld; j++) {
            auto xv = std::complex<double>(px[j].real(), px[j].imag());
            ref[static_cast<size_t>(ii) * ld + j] += a * xv;
        }
    }
    wf::axpy_scatter(memory_t::host, wf::spin_range(0), alpha.data(), &x, idx.data(), &y_host, n_scat);
    if (check_against_ref(y_host, "host_axpy_scatter") != 0) {
        return 1;
    }
#if defined(SIRIUS_GPU)
    if (use_gpu) {
        wf::axpy_scatter(memory_t::device, wf::spin_range(0), alpha.data(), &x, idx.data(), &y_dev, n_scat);
        y_dev.copy_to(memory_t::host);
        if (check_against_ref(y_dev, "gpu_axpy_scatter") != 0) {
            return 1;
        }
    }
#endif

    /* 4. Empty band-range / zero-count edge cases at boundary band_range(num_bands, num_bands) */
    wf::axpby(memory_t::host, wf::spin_range(0), wf::band_range(num_bands, num_bands), alpha.data(), &x, beta.data(),
              &y_host);
    wf::axpy_scatter(memory_t::host, wf::spin_range(0), alpha.data(), &x, idx.data(), &y_host, 0);
    if (check_against_ref(y_host, "host_empty") != 0) {
        return 1;
    }
#if defined(SIRIUS_GPU)
    if (use_gpu) {
        wf::axpby(memory_t::device, wf::spin_range(0), wf::band_range(num_bands, num_bands), alpha.data(), &x,
                  beta.data(), &y_dev);
        wf::axpy_scatter(memory_t::device, wf::spin_range(0), alpha.data(), &x, idx.data(), &y_dev, 0);
        y_dev.copy_to(memory_t::host);
        if (check_against_ref(y_dev, "gpu_empty") != 0) {
            return 1;
        }
    }
#endif
    return 0;
}

int
test_wf_axpby_run(cmd_args const& args)
{
    auto cutoff    = args.value<double>("cutoff", 6.0);
    auto num_bands = args.value<int>("num_bands", 8);
    if (num_bands < 4) {
        std::printf("test_wf_axpby: num_bands must be >= 4 (got %d)\n", num_bands);
        return 1;
    }

    r3::matrix<double> M = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    auto gvec            = std::make_shared<fft::Gvec>(M, cutoff, mpi::Communicator::world(), false);

    int err{0};
    err += test_axpby_and_scatter<double, double>(gvec, num_bands, 1e-12);
    err += test_axpby_and_scatter<double, std::complex<double>>(gvec, num_bands, 1e-12);
    err += test_axpby_and_scatter<float, float>(gvec, num_bands, 1e-5);
    err += test_axpby_and_scatter<float, std::complex<float>>(gvec, num_bands, 1e-5);
    return err;
}

int
main(int argn, char** argv)
{
    cmd_args args(argn, argv, {{"cutoff=", "{double} wave-functions cutoff"}, {"num_bands=", "{int} number of bands"}});

    sirius::initialize(1);
    int result = sirius::call_test(argv[0], test_wf_axpby_run, args);
    sirius::finalize();
    return result;
}
