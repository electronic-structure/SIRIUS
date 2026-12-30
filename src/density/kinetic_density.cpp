/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich. All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "density.hpp"
#include "core/wf/kinetic_density_operator.hpp"
#include <gsl/gsl_spline.h>

namespace sirius {

void
Density::generate_pseudo_core_fields()
{
    int invalid{0};
    std::string error;
    rho_pseudo_core_->zero();
    tau_pseudo_core_->zero();
    auto const& fft = ctx_.spfft<double>();
    std::array<int, 3> dims{fft.dim_x(), fft.dim_y(), fft.dim_z()};
    auto wrap = [](int i, int n) { return (i % n + n) % n; };
    try {
        for (int iat = 0; iat < unit_cell_.num_atom_types(); iat++) {
            auto const& type = unit_cell_.atom_type(iat);
            type.check_ps_core_kinetic_density();
            if (!type.has_ps_core_kinetic_density()) {
                continue;
            }
            auto grid     = type.radial_grid().values();
            auto core_rho = type.ps_core_charge_density();
            if (std::any_of(core_rho.begin(), core_rho.end(), [](double n) { return n < 0; })) {
                RTE_THROW("negative pseudo-core density");
            }
            core_rho.resize(grid.size(), 0);
            std::unique_ptr<gsl_spline, decltype(&gsl_spline_free)> rho(
                    gsl_spline_alloc(gsl_interp_steffen, grid.size()), gsl_spline_free);
            std::unique_ptr<gsl_spline, decltype(&gsl_spline_free)> tau(
                    gsl_spline_alloc(gsl_interp_steffen, grid.size()), gsl_spline_free);
            std::unique_ptr<gsl_interp_accel, decltype(&gsl_interp_accel_free)> accel(gsl_interp_accel_alloc(),
                                                                                      gsl_interp_accel_free);
            if (!rho || !tau || !accel) {
                RTE_THROW("failed to allocate pseudo-core interpolation");
            }
            gsl_spline_init(rho.get(), grid.data(), core_rho.data(), grid.size());
            gsl_spline_init(tau.get(), grid.data(), type.ps_core_kinetic_density().data(), grid.size());
            // Sample the fixed radial fields directly. Fourier truncation of a positive
            // core can produce negative tails; monotone interpolation avoids this without clipping.
            for (int i = 0; i < type.num_atoms(); i++) {
                auto position = unit_cell_.atom(type.atom_id(i)).position();
                std::array<int, 3> first, last;
                for (int j = 0; j < 3; j++) {
                    position[j] -= std::floor(position[j]);
                    double length2{0};
                    for (int k = 0; k < 3; k++) {
                        length2 += std::pow(unit_cell_.inverse_lattice_vectors()(j, k), 2);
                    }
                    double extent = grid.back() * std::sqrt(length2);
                    first[j]      = static_cast<int>(std::floor(dims[j] * (position[j] - extent)));
                    last[j]       = static_cast<int>(std::ceil(dims[j] * (position[j] + extent)));
                }
                // Unwrapped grid indices enumerate every periodic image, including overlapping cores.
                for (int z = first[2]; z <= last[2]; z++) {
                    int iz = wrap(z, dims[2]) - fft.local_z_offset();
                    if (iz < 0 || iz >= fft.local_z_length()) {
                        continue;
                    }
                    for (int y = first[1]; y <= last[1]; y++) {
                        for (int x = first[0]; x <= last[0]; x++) {
                            r3::vector<double> dr(double(x) / dims[0] - position[0], double(y) / dims[1] - position[1],
                                                  double(z) / dims[2] - position[2]);
                            double r = unit_cell_.get_cartesian_coordinates(dr).length();
                            if (r > grid.back()) {
                                continue;
                            }
                            int ir = ctx_.fft_grid().index_by_coord(wrap(x, dims[0]), wrap(y, dims[1]), iz);
                            // The tabulated origin value also defines the unresolved interval below r_min.
                            r = std::max(r, grid.front());
                            // Preserve tabulated endpoints exactly, including a zero at the outer boundary.
                            auto sample = [&](gsl_spline const* spline) {
                                if (r == grid.front()) {
                                    return spline->y[0];
                                }
                                if (r == grid.back()) {
                                    return spline->y[grid.size() - 1];
                                }
                                return gsl_spline_eval(spline, r, accel.get());
                            };
                            rho_pseudo_core_->value(ir) += sample(rho.get());
                            tau_pseudo_core_->value(ir) += sample(tau.get());
                        }
                    }
                }
            }
        }
    } catch (std::exception const& e) {
        invalid = 1;
        error   = e.what();
    }
    ctx_.comm().allreduce<int, mpi::op_t::max>(&invalid, 1);
    if (invalid) {
        RTE_THROW("PAW meta-GGA pseudo-core sampling failed on a context rank: " + error);
    }
    rho_pseudo_core_->fft_transform(-1);
    tau_pseudo_core_->fft_transform(-1);
}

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
    std::vector<T> tau(nr);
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
        for (int ispn = 0; ispn < ctx_.num_spins(); ispn++) {
            int nbnd = kp->num_occupied_bands(ispn);
            if (nbnd == 0) {
                continue;
            }
            wf::Wave_functions_fft<T> psi(kp->gkvec_fft_sptr(), kp->spinor_wave_functions(), wf::spin_index(ispn),
                                          wf::band_range(0, nbnd), wf::shuffle_to::fft_layout);
            if (psi.on_device()) {
                psi.copy_to(memory_t::host);
            }
            std::fill(tau.begin(), tau.end(), T(0));
            for (int ib = 0; ib < psi.num_wf_local(); ib++) {
                auto band = psi.spl_num_wf().global_index(ib);
                T weight  = kp->weight() * kp->band_occupancy(band, ispn) / unit_cell_.omega();
                op.add_density(weight, psi.at(memory_t::host, 0, wf::band_index(ib)), tau.data());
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
