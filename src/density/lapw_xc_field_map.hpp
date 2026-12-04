/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef __LAPW_XC_FIELD_MAP_HPP__
#define __LAPW_XC_FIELD_MAP_HPP__

#include "density/density.hpp"
#include "function3d/lapw_xc_fields.hpp"
#include "function3d/smooth_periodic_function_sampler.hpp"
#include "function3d/spheric_function_interpolator.hpp"
#include "function3d/xc_point_fields.hpp"

namespace sirius {

/// Piecewise LAPW fields on a distributed point set, for one joint XC call.
/** Points inside a muffin-tin (including its surface) use that sphere's AE
 *  expansion; other points use the interstitial Fourier fields. No PAW-style
 *  addition/subtraction or second interstitial characteristic function applies.
 *  Spheres must not overlap. Stored physical rho/tau already include any core
 *  contribution and SCF mixing. They are not rebuilt from density matrices,
 *  whose basis may have changed since the physical fields were generated.
 *  Collinear inputs are spin-resolved.
 */
class LAPW_xc_field_map
{
  private:
    struct source_t
    {
        std::vector<Spheric_function_interpolator> rho, tau;
        std::vector<r3::vector<double>> displacements;
        std::vector<int> targets;

        source_t(Density const& density__, int ia__)
        {
            auto const& grid = density__.ctx().unit_cell().atom(ia__).type().radial_grid();
            int lmmax        = sf::lmmax(density__.ctx().lmax_rho());
            Flm r(lmmax, grid), t(lmmax, grid);
            int ns = density__.ctx().num_spins();
            for (int s = 0; s < ns; s++) {
                for (size_t i = 0; i < r.size(); i++) {
                    r[i] = density__.component(0).mt()[ia__][i];
                    t[i] = density__.kinetic_density().component(0).mt()[ia__][i];
                    if (ns == 2) {
                        r[i] = 0.5 * (r[i] + (1 - 2 * s) * density__.mag(0).mt()[ia__][i]);
                        t[i] = 0.5 * (t[i] + (1 - 2 * s) * density__.kinetic_density().vector(0).mt()[ia__][i]);
                    }
                    if (!std::isfinite(r[i]) || !std::isfinite(t[i])) {
                        RTE_THROW("LAPW XC field map: nonfinite physical muffin-tin field");
                    }
                }
                rho.emplace_back(r, spheric_inner_extension_t::charge);
                tau.emplace_back(t, spheric_inner_extension_t::kinetic);
            }
        }
    };

    Simulation_context const& ctx_;
    int num_points_;
    std::vector<source_t> sources_;
    std::vector<int> interstitial_targets_;
    std::unique_ptr<Smooth_periodic_function_sampler> interstitial_;

    static auto
    point_derivatives(xc_point_fields_t const& d, std::vector<int> const& targets, int spin)
    {
        std::array<std::vector<std::array<double, 4>>, 2> values;
        for (auto p : targets) {
            values[0].push_back(
                    {d.rho(p, spin), d.gradient(p, 0, spin), d.gradient(p, 1, spin), d.gradient(p, 2, spin)});
            values[1].push_back({d.tau(p, spin), 0, 0, 0});
        }
        return values;
    }

  public:
    LAPW_xc_field_map(Density const& density__, std::vector<r3::vector<double>> const& points__)
        : ctx_(density__.ctx())
        , num_points_(static_cast<int>(points__.size()))
    {
        std::vector<r3::vector<double>> interstitial_points;
        ctx_.comm().collective_call([&] {
            auto const& uc = ctx_.unit_cell();
            std::vector<int> owner(num_points_, -1);
            for (int ia = 0; ia < uc.num_atoms(); ia++) {
                auto const& atom = uc.atom(ia);
                sources_.emplace_back(density__, ia);
                auto& source  = sources_.back();
                double radius = atom.type().radial_grid().last();
                auto limits   = r3::find_translations(radius, uc.lattice_vectors());
                auto centre   = r3::dot(uc.lattice_vectors(), atom.position());
                for (int p = 0; p < num_points_; p++) {
                    auto d0          = points__[p] - centre;
                    auto shift       = r3::dot(uc.inverse_lattice_vectors(), d0);
                    double tolerance = 32 * std::numeric_limits<double>::epsilon() *
                                       std::max({1.0, radius, points__[p].length(), centre.length()});
                    for (int x = 0; x < 3; x++) {
                        shift[x] = std::nearbyint(shift[x]);
                    }
                    d0 -= r3::dot(uc.lattice_vectors(), shift);
                    for (int z = -limits[2]; z <= limits[2]; z++) {
                        for (int y = -limits[1]; y <= limits[1]; y++) {
                            for (int x = -limits[0]; x <= limits[0]; x++) {
                                auto d          = d0 - r3::dot(uc.lattice_vectors(), r3::vector<double>(x, y, z));
                                double distance = d.length();
                                if (distance > radius + tolerance) {
                                    continue;
                                }
                                if (owner[p] != -1 || distance < 1e-12) {
                                    RTE_THROW("LAPW XC field map: overlapping spheres or exact-nucleus target");
                                }
                                // Surface quadrature must not change domains after coordinate roundoff.
                                if (distance > radius) {
                                    d = d * (radius / distance);
                                }
                                owner[p] = ia;
                                source.displacements.push_back(d);
                                source.targets.push_back(p);
                            }
                        }
                    }
                }
            }
            for (int p = 0; p < num_points_; p++) {
                if (owner[p] == -1) {
                    interstitial_targets_.push_back(p);
                    interstitial_points.push_back(points__[p]);
                }
            }
        });
        interstitial_ = std::make_unique<Smooth_periodic_function_sampler>(ctx_.gvec(), interstitial_points);
    }

    xc_point_fields_t
    sample(std::vector<Smooth_periodic_function<double>> const& rho__,
           std::vector<Smooth_periodic_function<double>> const& tau__) const
    {
        int ns = ctx_.num_spins();
        xc_point_fields_t result(num_points_, ns);
        for (int s = 0; s < ns; s++) {
            auto r = interstitial_->sample(rho__[s]);
            auto t = interstitial_->sample(tau__[s]);
            for (size_t j = 0; j < interstitial_targets_.size(); j++) {
                int p            = interstitial_targets_[j];
                result.rho(p, s) = r[j][0];
                result.tau(p, s) = t[j][0];
                for (int x = 0; x < 3; x++) {
                    result.gradient(p, x, s) = r[j][x + 1];
                }
            }
        }
        ctx_.comm().collective_call([&] {
            for (auto const& source : sources_) {
                for (size_t j = 0; j < source.targets.size(); j++) {
                    int p = source.targets[j];
                    for (int s = 0; s < ns; s++) {
                        auto r           = source.rho[s].value_gradient(source.displacements[j]);
                        result.rho(p, s) = r[0];
                        result.tau(p, s) = source.tau[s].value_gradient(source.displacements[j])[0];
                        for (int x = 0; x < 3; x++) {
                            result.gradient(p, x, s) = r[x + 1];
                        }
                    }
                }
            }
        });
        return result;
    }

    /// Transpose of fixed-geometry sampling, before contraction with the current radial basis.
    /** Raw MT/core covectors and volume-normalized interstitial potentials.
     *  Gradients use the interpolation transpose, not a separate divergence.
     *  Interstitial covectors must not acquire a second sphere mask.
     */
    lapw_xc_field_adjoint_t
    adjoint(xc_point_fields_t const& d__) const
    {
        int ns = ctx_.num_spins();
        lapw_xc_field_adjoint_t result;
        ctx_.comm().collective_call([&] {
            for (size_t ia = 0; ia < sources_.size(); ia++) {
                auto const& source = sources_[ia];
                auto const& type   = ctx_.unit_cell().atom(static_cast<int>(ia)).type();
                result.local.emplace_back();
                result.core.push_back(
                        {std::vector<double>(type.num_mt_points()), std::vector<double>(type.num_mt_points())});
                for (int s = 0; s < ns; s++) {
                    auto [dr, dt] = point_derivatives(d__, source.targets, s);
                    result.local.back()[0].push_back(source.rho[s].adjoint(source.displacements, dr));
                    result.local.back()[1].push_back(source.tau[s].adjoint(source.displacements, dt));
                }
            }
        });
        for (size_t ia = 0; ia < result.local.size(); ia++) {
            for (auto& part : result.local[ia]) {
                for (auto& field : part) {
                    ctx_.comm().allreduce(field.at(memory_t::host), field.size());
                }
            }
            for (int j = 0; j < 2; ++j) {
                for (auto const& spin : result.local[ia][j]) {
                    for (int ir = 0; ir < spin.radial_grid().num_points(); ++ir) {
                        result.core[ia][j][ir] += spin(0, ir) / (ns * y00);
                    }
                }
            }
        }
        for (int s = 0; s < ns; s++) {
            result.rho.emplace_back(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
            result.tau.emplace_back(ctx_.spfft<double>(), ctx_.gvec_fft_sptr());
            auto [dr, dt] = point_derivatives(d__, interstitial_targets_, s);
            interstitial_->adjoint(dr, result.rho.back());
            interstitial_->adjoint(dt, result.tau.back());
        }
        return result;
    }
};

} // namespace sirius

#endif
