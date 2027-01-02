/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich. All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "density.hpp"
#include "core/wf/kinetic_density_operator.hpp"

namespace sirius {

void
Density::initial_kinetic_density()
{
    bool meta = ctx_.meta_gga();
    auto& tau = kinetic_density();
    tau.zero();
    auto guess = [&](double n) {
        return 0.3 * std::pow(3 * pi * pi * ctx_.num_spins(), 2.0 / 3.0) * std::pow(std::max(0.0, n), 5.0 / 3.0);
    };
    for (int ir = 0; ir < ctx_.spfft<double>().local_slice_size(); ir++) {
        if (ctx_.num_mag_dims() == 3) {
            // Form the Thomas-Fermi guess along the local magnetization axis.
            double n = rho().rg().value(ir);
            r3::vector<double> m{mag(0).rg().value(ir), mag(1).rg().value(ir), mag(2).rg().value(ir)};
            double length = m.length();
            double up = guess(0.5 * (n + length)), dn = guess(0.5 * (n - length));
            tau.scalar().rg().value(ir) = up + dn;
            for (int j = 0; j < 3; j++) {
                tau.vector(j).rg().value(ir) = length > 0 ? (up - dn) * m[j] / length : 0;
            }
            continue;
        }
        for (int s = 0; s < ctx_.num_spins(); s++) {
            double n = rho().rg().value(ir);
            if (ctx_.num_spins() == 2) {
                n = 0.5 * (n + (1 - 2 * s) * mag(0).rg().value(ir));
            }
            double t = guess(n);
            tau.scalar().rg().value(ir) += t;
            if (ctx_.num_spins() == 2) {
                tau.vector(0).rg().value(ir) += (1 - 2 * s) * t;
            }
        }
    }
    if (meta) {
        // A Thomas-Fermi guess alone can violate tau >= |grad n|^2/(8 n).
        // Add the von Weizsaecker term only to the initial guess, not orbital tau.
        for (int s = 0; s < ctx_.num_spins(); s++) {
            Smooth_periodic_function<double> n(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
            for (int ir = 0; ir < ctx_.spfft<double>().local_slice_size(); ir++) {
                n.value(ir) = rho().rg().value(ir);
                if (ctx_.num_spins() == 2) {
                    n.value(ir) = 0.5 * (n.value(ir) + (1 - 2 * s) * mag(0).rg().value(ir));
                }
            }
            n.fft_transform(-1);
            auto grad = to_rg(gradient(n));
            for (int ir = 0; ir < ctx_.spfft<double>().local_slice_size(); ir++) {
                double sigma{0};
                for (int x = 0; x < 3; x++) {
                    sigma += std::pow(grad[x].value(ir), 2);
                }
                double tw = n.value(ir) > 0 ? sigma / (8 * n.value(ir)) : 0;
                tau.scalar().rg().value(ir) += tw;
                if (ctx_.num_spins() == 2) {
                    tau.vector(0).rg().value(ir) += (1 - 2 * s) * tw;
                }
            }
        }
    }
    if (ctx_.full_potential()) {
        SHT sht(device_t::CPU, ctx_.lmax_rho());
        for (auto it : unit_cell_.spl_num_atoms()) {
            auto t = transform(sht, rho().mt()[it.i]);
            if (ctx_.num_spins() == 1) {
                for (size_t i = 0; i < t.size(); ++i) {
                    t[i] = guess(t[i]);
                }
            } else {
                auto m = transform(sht, mag(0).mt()[it.i]);
                for (size_t i = 0; i < t.size(); ++i) {
                    double up = guess(0.5 * (t[i] + m[i]));
                    double dn = guess(0.5 * (t[i] - m[i]));
                    t[i]      = up + dn;
                    m[i]      = up - dn;
                }
                transform(sht, m, tau.vector(0).mt()[it.i]);
            }
            transform(sht, t, tau.scalar().mt()[it.i]);
        }
        for (int j = 0; j < ctx_.num_spins(); ++j) {
            tau.component(j).mt().sync(unit_cell_.spl_num_atoms());
        }
    }
    tau.fft_transform(-1);
}

template <typename T>
std::vector<Smooth_periodic_function<double>>
Density::generate_smooth_kinetic_density(K_point_set const& ks__) const
{
    PROFILE("sirius::Density::generate_smooth_kinetic_density");
    bool spinor    = ctx_.num_mag_dims() == 3;
    int components = ctx_.num_mag_dims() + 1;
    std::vector<Smooth_periodic_function<double>> coarse, result;
    for (int ispn = 0; ispn < components; ispn++) {
        coarse.emplace_back(ctx_.spfft_coarse<double>(), ctx_.gvec_coarse_fft_sptr());
        result.emplace_back(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
    }
    int nr = ctx_.spfft_coarse<T>().local_slice_size();
    bool gpu = ctx_.spfft_coarse<T>().processing_unit() == device_t::GPU;
    /* accumulated on the processing unit of the FFT */
    mdarray<T, 1> tau({nr}, get_memory_pool(memory_t::host), mdarray_label("tau"));
    if (gpu && !spinor) {
        tau.allocate(get_memory_pool(memory_t::device));
    }
    for (auto it : ks__.spl_num_kpoints()) {
        auto kp = ks__.get<T>(it.i);
        wf::Kinetic_density_operator<T> op(kp->spfft_transform(), *kp->gkvec_fft_sptr());
        if (spinor) {
            int nbnd = kp->num_occupied_bands();
            if (!nbnd) {
                continue;
            }
            auto spin = [&](int s) {
                return wf::Wave_functions_fft<T>(kp->gkvec_fft_sptr(), kp->spinor_wave_functions(), wf::spin_index(s),
                                                 wf::band_range(0, nbnd), wf::shuffle_to::fft_layout);
            };
            auto up = spin(0), dn = spin(1);
            std::array<double*, 4> t;
            for (int j = 0; j < 4; j++) {
                t[j] = nr ? coarse[j].data_rg() : nullptr;
            }
            for (int ib = 0; ib < up.num_wf_local(); ib++) {
                auto band = up.spl_num_wf().global_index(ib);
                T weight  = kp->weight() * kp->band_occupancy(band, 0) / unit_cell_.omega();
                op.add_spinor_density(
                        weight,
                        {up.at(memory_t::host, 0, wf::band_index(ib)), dn.at(memory_t::host, 0, wf::band_index(ib))},
                        t);
            }
            continue;
        }
        /* redistributed wave-functions are taken from the host memory */
        auto wf_mem = (gpu && kp->gkvec_fft_sptr()->comm_ortho_fft().size() == 1) ? memory_t::device : memory_t::host;
        auto mg     = kp->spinor_wave_functions().memory_guard(wf_mem, wf::copy_to::device);
        for (int ispn = 0; ispn < ctx_.num_spins(); ispn++) {
            int nbnd = kp->num_occupied_bands(ispn);
            if (nbnd == 0) {
                continue;
            }
            wf::Wave_functions_fft<T> psi(kp->gkvec_fft_sptr(), kp->spinor_wave_functions(), wf::spin_index(ispn),
                                          wf::band_range(0, nbnd), wf::shuffle_to::fft_layout);
            auto psi_mem = psi.on_device() ? memory_t::device : memory_t::host;
            auto tau_mem = gpu ? memory_t::device : memory_t::host;
            tau.zero(tau_mem);
            for (int ib = 0; ib < psi.num_wf_local(); ib++) {
                auto band = psi.spl_num_wf().global_index(ib);
                T weight  = kp->weight() * kp->band_occupancy(band, ispn) / unit_cell_.omega();
                op.add_density(weight, psi.at(psi_mem, 0, wf::band_index(ib)), tau.at(tau_mem), psi_mem);
            }
            if (gpu) {
                tau.copy_to(memory_t::host);
            }
            for (int ir = 0; ir < nr; ir++) {
                coarse[ispn].value(ir) += tau[ir];
            }
        }
    }

    // Bands and k-points are distributed orthogonally to the real-space FFT slabs.
    auto const& comm = ctx_.gvec_coarse_fft_sptr()->comm_ortho_fft();
    for (int ispn = 0; ispn < components; ispn++) {
        auto ptr = nr ? &coarse[ispn].value(0) : nullptr;
        comm.allreduce(ptr, nr);
        coarse[ispn].fft_transform(-1);
        for (int ig = 0; ig < ctx_.gvec_coarse().count(); ig++) {
            result[ispn].f_pw_local(ctx_.gvec().gvec_base_mapping(ig)) = coarse[ispn].f_pw_local(ig);
        }
        result[ispn].fft_transform(1);
    }
    return result;
}

template std::vector<Smooth_periodic_function<double>>
Density::generate_smooth_kinetic_density<double>(K_point_set const&) const;
#ifdef SIRIUS_USE_FP32
template std::vector<Smooth_periodic_function<double>>
Density::generate_smooth_kinetic_density<float>(K_point_set const&) const;
#endif

} // namespace sirius
