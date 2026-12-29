/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file crystal_bands_host.cpp
 *
 *  \brief Plain implementation of the interface in crystal_bands.hpp: one crystal after another with the present code.
 */

#include "density/density.hpp"
#include "hamiltonian/initialize_subspace.hpp"
#include "hamiltonian/diagonalize.hpp"
#include "stacked/crystal_bands.hpp"

namespace sirius::stacked {

struct Crystal_bands::Impl
{
    Simulation_context& ctx;
    K_point_set& kset;
    /* must exist until diagonalize() returns */
    Hamiltonian0<double> const* H0{nullptr};
};

Crystal_bands::Crystal_bands(Backend&, Simulation_context& ctx__, K_point_set& kset__)
    : impl_(new Impl{ctx__, kset__})
{
}

Crystal_bands::~Crystal_bands() = default;

Crystal_bands::Crystal_bands(Crystal_bands&&) noexcept = default;

std::string
Crystal_bands::unsupported(Simulation_context const& ctx__)
{
    if (ctx__.full_potential()) {
        return "full-potential LAPW";
    }
    if (ctx__.meta_gga()) {
        return "meta-GGA functional";
    }
    return "";
}

size_t
Crystal_bands::device_bytes(Simulation_context const& ctx__, K_point_set const& kset__)
{
    size_t n{0};
    for (int ik = 0; ik < kset__.num_kpoints(); ik++) {
        n += static_cast<size_t>(kset__.get<double>(ik)->num_gkvec()) * ctx__.num_bands() * ctx__.num_spins() *
             (ctx__.num_mag_dims() == 3 ? 2 : 1) * sizeof(std::complex<double>);
    }
    return 8 * n;
}

void
Crystal_bands::update_geometry()
{
}

void
Crystal_bands::set_potential(Hamiltonian0<double> const& H0__)
{
    impl_->H0 = &H0__;
}

void
Crystal_bands::wave_functions_to_host()
{
}

void
Crystal_bands::wave_functions_to_device()
{
}

void
initialize_subspace(Backend&, std::vector<Band_request>& requests__)
{
    for (auto& r : requests__) {
        try {
            auto& p = r.crystal->impl();
            sirius::initialize_subspace(p.kset, const_cast<Hamiltonian0<double>&>(*p.H0));
        } catch (std::exception const& e) {
            r.error = e.what();
        }
    }
}

void
diagonalize(Backend&, std::vector<Band_request>& requests__)
{
    for (auto& r : requests__) {
        try {
            auto& p           = r.crystal->impl();
            auto s            = sirius::diagonalize<double, double>(*p.H0, p.kset, r.tolerance, r.num_steps);
            r.converged       = s.converged;
            r.num_unconverged = s.converged ? 0 : 1;
            r.avg_num_iter    = s.avg_num_iter;
        } catch (std::exception const& e) {
            r.error = e.what();
        }
    }
}

void
generate_valence(Backend&, std::vector<Density_request>& requests__)
{
    for (auto& r : requests__) {
        try {
            r.density->generate_valence<double>(r.crystal->impl().kset, nullptr);
            /* only the coarse grid and the density matrix are the answer */
            r.density->zero();
        } catch (std::exception const& e) {
            r.error = e.what();
        }
    }
}

} // namespace sirius::stacked
