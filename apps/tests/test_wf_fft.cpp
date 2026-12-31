/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <core/fft/fft.hpp>
#include <sirius_init.hpp>
#include <testing.hpp>
#include "core/wf/wave_functions.hpp"
#include "core/mpi/mpi_grid.hpp"

using namespace sirius;

int
test_wf_fft()
{
    mpi::Grid mpi_grid({2, 2}, mpi::Communicator::world());

    /* creation of simple G+k vector set */
    auto gkvec = fft::gkvec_factory(8.0, mpi_grid.communicator());
    std::cout << "num_gvec=" << gkvec->num_gvec() << std::endl;
    /* creation of G+k set for FFTt */
    auto gkvec_fft =
            std::make_shared<fft::Gvec_fft>(*gkvec, mpi_grid.communicator(1 << 0), mpi_grid.communicator(1 << 1));

    /* get the FFT box boundaries */
    auto fft_grid = fft::get_min_grid(8.0, gkvec->lattice_vectors());

    // std::vector<int> num_mt_coeffs({10, 20, 30, 10, 20});
    std::vector<int> num_mt_coeffs({1});

    wf::Wave_functions<double> wf(gkvec, num_mt_coeffs, wf::num_mag_dims(1), wf::num_bands(10), memory_t::host);
    wf::Wave_functions<double> wf_ref(gkvec, num_mt_coeffs, wf::num_mag_dims(1), wf::num_bands(10), memory_t::host);

    for (int ispn = 0; ispn < 2; ispn++) {
        for (int i = 0; i < 10; i++) {
            for (int ig = 0; ig < gkvec->count(); ig++) {
                wf.pw_coeffs(ig, wf::spin_index(ispn), wf::band_index(i)) =
                        wf_ref.pw_coeffs(ig, wf::spin_index(ispn), wf::band_index(i)) = random<std::complex<double>>();
            }
        }
    }
    // auto mg = wf.memory_guard(memory_t::device, wf::copy_to::device);

    auto pu = device_t::CPU;

    auto spfft_pu = pu;
    auto spl_z    = fft::split_z_dimension(fft_grid[2], gkvec_fft->comm_fft());

    /* create spfft buffer for coarse transform */
    const auto fft_type = gkvec->reduced() ? fft::transform_t::r2c : fft::transform_t::c2c;

    /* create actual transform object */
    auto spfft_transform = std::make_unique<fft::Transform<double>>(
            spfft_pu, fft_type, fft_grid[0], fft_grid[1], fft_grid[2], spl_z.local_size(), gkvec_fft->count(),
            gkvec_fft->gvec_array().at(memory_t::host), gkvec_fft->comm_fft());

    std::array<wf::Wave_functions_fft<double>, 2> wf1;
    for (int ispn = 0; ispn < 2; ispn++) {
        wf1[ispn] = wf::Wave_functions_fft<double>(gkvec_fft, wf, wf::spin_index(ispn), wf::band_range(0, 10),
                                                   wf::shuffle_to::fft_layout);
    }

    for (int ispn = 0; ispn < 2; ispn++) {

        wf::Wave_functions_fft<double> wf_fft(gkvec_fft, wf, wf::spin_index(ispn), wf::band_range(0, 10),
                                              wf::shuffle_to::wf_layout);

        for (int i = 0; i < wf_fft.num_wf_local(); i++) {
            spfft_transform->backward(wf1[ispn].pw_coeffs_spfft(memory_t::host, wf::band_index(i)), spfft_pu);
            spfft_transform->forward(spfft_pu, wf_fft.pw_coeffs_spfft(memory_t::host, wf::band_index(i)),
                                     spfft::ScalingType::Full);
        }
    }

    for (int ispn = 0; ispn < 2; ispn++) {
        for (int i = 0; i < 10; i++) {
            for (int ig = 0; ig < gkvec->count(); ig++) {
                if (std::abs(wf.pw_coeffs(ig, wf::spin_index(ispn), wf::band_index(i)) -
                             wf_ref.pw_coeffs(ig, wf::spin_index(ispn), wf::band_index(i))) > 1e-10) {
                    std::cout << "Error!" << std::endl;
                    return 1;
                }
            }
        }
    }
    return 0;
}

int
main(int argn, char** argv)
{
    sirius::initialize(1);
    int result = call_test("test_wf_fft", test_wf_fft);
    sirius::finalize();
    return result;
}
