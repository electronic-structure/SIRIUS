/* This file is part of SIRIUS electronic structure library.
 * Copyright (c), ETH Zurich. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "potential.hpp"
#include "density/paw_xc_reconstruction.hpp"
#include "density/lapw_xc_field_map.hpp"
#include "function3d/smooth_periodic_function_sampler.hpp"
#include "radial/spline.hpp"
#include "symmetry/xc_point_symmetry.hpp"
#include <limits>
#include <numeric>
#include <optional>

namespace sirius {

xc_point_set_t::xc_point_set_t(Simulation_context const& ctx__)
{
    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < 3; i++) {
            lattice_[i + 3 * j] = ctx__.unit_cell().lattice_vectors()(i, j);
        }
    }
    for (int ia = 0; ia < ctx__.unit_cell().num_atoms(); ia++) {
        auto p = ctx__.unit_cell().atom(ia).position();
        atoms_.push_back({p[0], p[1], p[2]});
    }
}

void
xc_point_set_t::validate(Simulation_context const& ctx__) const
{
    size_t n   = coordinates.size();
    int failed = n > static_cast<size_t>(std::numeric_limits<int>::max()) || energy_weights.size() != n ||
                 descriptor_weights.size() != n || block_sizes.size() != block_centres.size() ||
                 atoms_.size() != static_cast<size_t>(ctx__.unit_cell().num_atoms());
    int64_t count{0};
    for (int b : block_sizes) {
        failed |= b <= 0;
        count += b;
    }
    failed |= count != static_cast<int64_t>(n);
    for (auto const* a : {&coordinates, &block_centres}) {
        for (auto const& p : *a) {
            for (double x : p) {
                failed |= !std::isfinite(x);
            }
        }
    }
    for (auto const* a : {&energy_weights, &descriptor_weights}) {
        for (double w : *a) {
            failed |= !std::isfinite(w);
        }
    }
    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < 3; i++) {
            failed |= std::abs(lattice_[i + 3 * j] - ctx__.unit_cell().lattice_vectors()(i, j)) > 1e-12;
        }
    }
    if (atoms_.size() == static_cast<size_t>(ctx__.unit_cell().num_atoms())) {
        for (int ia = 0; ia < ctx__.unit_cell().num_atoms(); ia++) {
            for (int x = 0; x < 3; x++) {
                failed |= std::abs(atoms_[ia][x] - ctx__.unit_cell().atom(ia).position()[x]) > 1e-12;
            }
        }
    }
    int any = n != 0;
    ctx__.comm().allreduce<int, mpi::op_t::max>(&any, 1);
    failed |= !any;
    ctx__.comm().allreduce<int, mpi::op_t::max>(&failed, 1);
    if (failed) {
        RTE_THROW("external XC requires a finite, fixed point quadrature with complete atom blocks");
    }
}

lapw_xc_contractions_t
Potential::lapw_xc_contractions(Density const& density, lapw_xc_field_adjoint_t const* covectors) const
{
    auto const& d = covectors ? *covectors : *lapw_xc_;
    std::array<double, 3> sum{};
    int ns = ctx_.num_spins();
    for (int s = 0; s < ns; s++) {
        double sign = 1 - 2 * s;
        for (int ig = 0; ig < ctx_.gvec().count(); ig++) {
            double w = unit_cell_.omega() / ns;
            if (ctx_.gvec().reduced() && ig >= ctx_.gvec().skip_g0()) {
                w *= 2;
            }
            auto v = w * std::conj(d.rho[s].f_pw_local(ig));
            auto t = w * std::conj(d.tau[s].f_pw_local(ig));
            sum[0] += std::real(v * density.rho().rg().f_pw_local(ig));
            sum[2] += std::real(t * density.kinetic_density().scalar().rg().f_pw_local(ig));
            if (ns == 2) {
                sum[1] += sign * std::real(v * density.mag(0).rg().f_pw_local(ig));
                sum[2] += sign * std::real(t * density.kinetic_density().vector(0).rg().f_pw_local(ig));
            }
        }
        for (auto it : unit_cell_.spl_num_atoms()) {
            auto const& local = d.local[it.i];
            for (size_t i = 0; i < local[0][s].size(); i++) {
                double v = local[0][s][i] / ns;
                double t = local[1][s][i] / ns;
                sum[0] += v * density.rho().mt()[it.i][i];
                sum[2] += t * density.kinetic_density().scalar().mt()[it.i][i];
                if (ns == 2) {
                    sum[1] += sign * v * density.mag(0).mt()[it.i][i];
                    sum[2] += sign * t * density.kinetic_density().vector(0).mt()[it.i][i];
                }
            }
        }
    }
    ctx_.comm().allreduce(sum.data(), sum.size());
    return {sum[0], sum[1], sum[2]};
}

void
validate_external_xc_context(Simulation_context const& ctx__)
{
    bool unsupported_gpu = ctx__.processing_unit() == device_t::GPU &&
                           (!ctx__.cb().external_xc_points_ || ctx__.cfg().iterative_solver().type() == "exact");
    bool unsupported_lapw =
            ctx__.full_potential() &&
            (ctx__.processing_unit() != device_t::CPU || ctx__.spfft<double>().processing_unit() != SPFFT_PU_HOST ||
             ctx__.spfft_coarse<double>().processing_unit() != SPFFT_PU_HOST || !ctx__.cb().external_xc_points_ ||
             ctx__.cfg().control().use_second_variation() || ctx__.cfg().iterative_solver().type() != "exact" ||
             ctx__.valence_relativity() != relativity_t::none);
    bool spinor = ctx__.num_mag_dims() == 3;
    int invalid_spinor =
            spinor != ctx__.cb().external_xc_spinor_ ||
            (spinor && (ctx__.full_potential() || !ctx__.cb().external_xc_points_ || ctx__.unit_cell().augment() ||
                        ctx__.unit_cell().num_paw_atoms() || ctx__.use_symmetry() ||
                        ctx__.processing_unit() != device_t::CPU || ctx__.cfg().iterative_solver().type() == "exact"));
    int failed = unsupported_gpu || unsupported_lapw || (ctx__.so_correction() && !spinor) || ctx__.veff_callback() ||
                 ctx__.cfg().parameters().precision_wf() != "fp64" || ctx__.cfg().parameters().veff_pw_cutoff() > 0 ||
                 !ctx__.xc_functionals().empty();
    int invalid_setup{0};
    for (int iat = 0; iat < ctx__.unit_cell().num_atom_types(); iat++) {
        auto const& type = ctx__.unit_cell().atom_type(iat);
        if (ctx__.full_potential()) {
            failed |= type.num_core_electrons() != 0 && ctx__.core_relativity() != relativity_t::none;
            continue;
        }
        failed |= type.spin_orbit_coupling() && !spinor;
        try {
            if (type.is_paw()) {
                invalid_setup |= ctx__.cb().external_xc_points_ && ctx__.use_symmetry() && !type.augment();
                type.paw_ae_core_kinetic_density();
            } else if (type.augment()) {
                type.check_kinetic_augmentation();
            } else {
                type.check_ps_core_kinetic_density();
            }
            invalid_setup |= (type.augment() || type.has_ps_core_kinetic_density()) && !ctx__.cb().external_xc_points_;
        } catch (std::exception const&) {
            invalid_setup = 1;
        }
    }
    int errors[] = {invalid_spinor, failed, invalid_setup};
    ctx__.comm().allreduce<int, mpi::op_t::max>(errors, 3);
    if (errors[0]) {
        RTE_THROW("spinor XC requires explicit four-component point registration, noncollinear norm-conserving "
                  "CPU orbitals, iterative diagonalization and symmetry disabled");
    }
    if (errors[1]) {
        if (ctx__.full_potential()) {
            RTE_THROW("FP-LAPW external XC requires a fixed point grid, nonrelativistic scalar or collinear CPU "
                      "fp64 orbitals and an exact single-variation solve");
        }
        RTE_THROW("external XC requires fp64 pseudopotential calculations without "
                  "other XC functionals or potential callbacks. "
                  "Spin-orbit coupling requires spinor point XC. "
                  "GPU calculations require point XC and iterative diagonalization.");
    }
    if (errors[2]) {
        RTE_THROW("external XC augmentation and frozen cores require a point quadrature and matching kinetic density "
                  "data; PAW point symmetry requires charge augmentation");
    }
    if (ctx__.cb().external_xc_points_) {
        ctx__.cb().external_xc_points_->validate(ctx__);
    }
}

namespace {

/// Value and first two radial derivatives of the same spline.
std::array<double, 3>
core_radial_sample(Spline<double> const& spline, double r)
{
    if (r < spline.first()) {
        // Continue the innermost segment to second order, as for the spherical l=0 field.
        double dr = r - spline.first();
        double d1 = spline.deriv(1, 0), d2 = spline.deriv(2, 0);
        return {spline(0) + dr * (d1 + 0.5 * dr * d2), d1 + dr * d2, d2};
    }
    int i     = spline.index_of(r);
    double dr = r - spline.x(i);
    return {spline(i, dr), spline.deriv(1, i, dr), spline.deriv(2, i, dr)};
}

template <typename F>
void
for_each_core_sample(Simulation_context const& ctx, std::vector<r3::vector<double>> const& points, F&& f)
{
    auto const& cell = ctx.unit_cell();
    auto const& a    = cell.lattice_vectors();
    int failed{0};
    try {
        for (int iat = 0; iat < cell.num_atom_types(); iat++) {
            auto const& type = cell.atom_type(iat);
            if (type.ps_core_kinetic_density().empty() || points.empty()) {
                continue;
            }
            auto const& grid = type.radial_grid();
            Spline<double> rho(grid, type.ps_core_charge_density()), tau(grid, type.ps_core_kinetic_density());
            auto limits = r3::find_translations(grid.last(), a);
            for (int i = 0; i < type.num_atoms(); i++) {
                int ia    = type.atom_id(i);
                auto atom = r3::dot(a, cell.atom(ia).position());
                for (int p = 0; p < static_cast<int>(points.size()); p++) {
                    auto displacement = points[p] - atom;
                    auto image        = r3::dot(cell.inverse_lattice_vectors(), displacement);
                    for (int x = 0; x < 3; x++) {
                        image[x] = std::nearbyint(image[x]);
                    }
                    displacement -= r3::dot(a, image);
                    for (int z = -limits[2]; z <= limits[2]; z++) {
                        for (int y = -limits[1]; y <= limits[1]; y++) {
                            for (int x = -limits[0]; x <= limits[0]; x++) {
                                r3::vector<double> shift{double(x), double(y), double(z)};
                                auto dr  = displacement - r3::dot(a, shift);
                                double r = dr.length();
                                if (r > grid.last()) {
                                    continue;
                                }
                                if (!std::isfinite(r) || r < 1e-12) {
                                    RTE_THROW("invalid pseudo-core sampling point at or near a nucleus");
                                }
                                f(p, ia, image + shift, r, (1 / r) * dr, core_radial_sample(rho, r),
                                  core_radial_sample(tau, r));
                            }
                        }
                    }
                }
            }
        }
    } catch (std::exception const&) {
        failed = 1;
    }
    ctx.comm().allreduce<int, mpi::op_t::max>(&failed, 1);
    if (failed) {
        RTE_THROW("pseudo-core sampling failed on a context rank");
    }
}

void
add_core_fields(Simulation_context const& ctx, std::vector<r3::vector<double>> const& points, mdarray<double, 2>& rho,
                mdarray<double, 3>& gradient, mdarray<double, 2>& tau)
{
    // Frozen cores are unpolarized and contribute only to the trace in spinor mode.
    int ns = ctx.num_spinors();
    for_each_core_sample(ctx, points,
                         [&](auto p, int, auto const&, double, auto const& u, auto const& n, auto const& t) {
                             for (int s = 0; s < ns; s++) {
                                 rho(p, s) += n[0] / ns;
                                 tau(p, s) += t[0] / ns;
                                 for (int x = 0; x < 3; x++) {
                                     gradient(p, x, s) += n[1] * u[x] / ns;
                                 }
                             }
                         });
}

std::array<std::vector<Smooth_periodic_function<double>>, 2>
spin_fields(Simulation_context const& ctx, Field4D const& density, Field4D const& kinetic,
            mdarray<std::complex<double>, 2> const& augmentation = {})
{
    std::array<std::vector<Smooth_periodic_function<double>>, 2> fields;
    int ns = ctx.num_mag_dims() + 1;
    for (auto& component : fields) {
        for (int s = 0; s < ns; s++) {
            component.emplace_back(ctx.spfft<double>(), ctx.gvec_fft_sptr());
        }
    }
    for (int ig = 0; ig < ctx.gvec().count(); ig++) {
        auto n = density.scalar().rg().f_pw_local(ig);
        auto t = kinetic.scalar().rg().f_pw_local(ig);
        if (augmentation.size()) {
            n -= augmentation(ig, 0);
        }
        if (!ctx.full_potential() && ctx.gvec().offset() + ig == 0) {
            n -= ctx.cfg().parameters().extra_charge() / ctx.unit_cell().omega();
        }
        if (ns == 1) {
            fields[0][0].f_pw_local(ig) = n;
            fields[1][0].f_pw_local(ig) = t;
        } else if (ns == 2) { // spin-up and spin-down channels
            auto mz = density.vector(0).rg().f_pw_local(ig);
            if (augmentation.size()) {
                mz -= augmentation(ig, 1);
            }
            auto tz                     = kinetic.vector(0).rg().f_pw_local(ig);
            fields[0][0].f_pw_local(ig) = 0.5 * (n + mz);
            fields[0][1].f_pw_local(ig) = 0.5 * (n - mz);
            fields[1][0].f_pw_local(ig) = 0.5 * (t + tz);
            fields[1][1].f_pw_local(ig) = 0.5 * (t - tz);
        } else {
            fields[0][0].f_pw_local(ig) = n;
            fields[1][0].f_pw_local(ig) = t;
            for (int j = 1; j < 4; j++) {
                fields[0][j].f_pw_local(ig) = density.component(j).rg().f_pw_local(ig);
                fields[1][j].f_pw_local(ig) = kinetic.component(j).rg().f_pw_local(ig);
            }
        }
    }
    return fields;
}

auto
orbital_fields(Simulation_context const& ctx, Density const& density)
{
    if (ctx.unit_cell().augment())
        return spin_fields(ctx, density, density.kinetic_density(), density.generate_rho_aug());
    return spin_fields(ctx, density, density.kinetic_density());
}

void
evaluate(Simulation_context const& ctx, xc_callback_input_t const& in, xc_callback_output_t& out,
         xc_callback_t const& callback)
{
    auto finite = [](double const* p, size_t n) {
        if (n == 0) {
            return true;
        }
        return std::all_of(p, p + n, [](double v) { return std::isfinite(v); });
    };
    size_t n   = static_cast<size_t>(in.num_points) * in.num_spins;
    int failed = !finite(in.rho, n) || !finite(in.gradient, 3 * n) || !finite(in.tau, n);
    ctx.comm().allreduce<int, mpi::op_t::max>(&failed, 1);
    if (failed) {
        RTE_THROW("external XC received nonfinite fields");
    }
    std::string error;
    try {
        callback(ctx, in, out);
    } catch (std::exception const& e) {
        failed = 1;
        error  = e.what();
    }
    failed |=
            !std::isfinite(out.energy) || !finite(out.vrho, n) || !finite(out.vgradient, 3 * n) || !finite(out.vtau, n);
    if (out.geometry) {
        auto const& d = *out.geometry;
        failed |= !in.points || d.coordinates.size() != static_cast<size_t>(in.num_points) ||
                  d.energy_weights.size() != static_cast<size_t>(in.num_points) ||
                  d.descriptor_weights.size() != static_cast<size_t>(in.num_points) ||
                  (in.points && d.block_centres.size() != in.points->block_sizes.size());
        failed |= !finite(d.energy_weights.data(), d.energy_weights.size()) ||
                  !finite(d.descriptor_weights.data(), d.descriptor_weights.size());
        for (auto const* values : {&d.coordinates, &d.block_centres}) {
            for (auto const& row : *values) {
                failed |= !finite(row.data(), row.size());
            }
        }
    }
    ctx.comm().allreduce<int, mpi::op_t::max>(&failed, 1);
    if (failed) {
        RTE_THROW("external XC evaluation failed on a context rank: " + error);
    }
    double lo = out.energy, hi = out.energy;
    ctx.comm().allreduce<double, mpi::op_t::min>(&lo, 1);
    ctx.comm().allreduce<double, mpi::op_t::max>(&hi, 1);
    if (hi - lo > 1e-12 * std::max(1.0, std::max(std::abs(lo), std::abs(hi)))) {
        RTE_THROW("external XC must return the same globally summed energy on every context rank");
    }
}

xc_geometry_derivatives_t
pull_back_geometry(Simulation_context const& ctx, xc_point_set_t const& q, xc_point_derivatives_t const& d,
                   mdarray<double, 2> const& core_atoms, r3::matrix<double> const& lattice)
{
    int nat = ctx.unit_cell().num_atoms(), failed{0};
    xc_geometry_derivatives_t result(nat);
    try {
        ctx.cb().external_xc_pullback_(ctx, q, d, result);
    } catch (std::exception const&) {
        failed = 1;
    }
    failed |= result.atoms.size() != static_cast<size_t>(ctx.unit_cell().num_atoms());
    std::vector<double> values(result.lattice.begin(), result.lattice.end());
    for (auto const& atom : result.atoms) {
        values.insert(values.end(), atom.begin(), atom.end());
    }
    for (double x : values) {
        failed |= !std::isfinite(x);
    }
    ctx.comm().allreduce<int, mpi::op_t::max>(&failed, 1);
    if (failed) {
        RTE_THROW("external XC quadrature pullback returned invalid geometry derivatives");
    }
    auto minimum = values, maximum = values;
    ctx.comm().allreduce<double, mpi::op_t::min>(minimum.data(), minimum.size());
    ctx.comm().allreduce<double, mpi::op_t::max>(maximum.data(), maximum.size());
    for (size_t i = 0; i < values.size(); i++) {
        if (maximum[i] - minimum[i] > 1e-12 * std::max(1.0, std::abs(minimum[i]))) {
            RTE_THROW("external XC quadrature pullback must return globally summed derivatives on every rank");
        }
    }
    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < 3; i++) {
            result.lattice[i + 3 * j] += lattice(i, j);
            failed |= !std::isfinite(result.lattice[i + 3 * j]);
        }
    }
    for (int ia = 0; ia < nat; ia++) {
        for (int x = 0; x < 3; x++) {
            result.atoms[ia][x] += core_atoms(x, ia);
            failed |= !std::isfinite(result.atoms[ia][x]);
        }
    }
    ctx.comm().allreduce<int, mpi::op_t::max>(&failed, 1);
    if (failed) {
        RTE_THROW("external XC geometry returned nonfinite derivatives");
    }
    return result;
}

} // namespace

/// Evaluate the external functional and its variational orbital contribution.
/** FFT derivatives give v_sigma=dE/drho_sigma-div(dE/dgrad rho_sigma) and
 *  v_tau,sigma=dE/dtau_sigma after division by the grid weight. For arbitrary
 *  points the Fourier sampler applies the adjoint to raw discrete derivatives.
 *  Since tau_sigma=1/2 sum_nk w_k f_nk,sigma |grad psi_nk,sigma|^2,
 *  the orbital Hamiltonian receives -1/2 div(v_tau,sigma grad psi).
 *  Store total/up-minus-down potentials with the inverse spin transformation
 *  so SIRIUS applies the same spin-channel operator in exact and Davidson solves.
 */
void
Potential::xc_external(Density const& density__)
{
    validate_external_xc_context(ctx_);
    if (add_delta_rho_xc_ != 0 || add_delta_mag_xc_ != 0) {
        RTE_THROW("external XC does not support scaled-density diagnostic perturbations");
    }
    auto const& points = ctx_.cb().external_xc_points_;
    std::vector<r3::vector<double>> coordinates;
    if (points) {
        for (auto const& p : points->coordinates) {
            coordinates.emplace_back(p);
        }
    }
    std::unique_ptr<Smooth_periodic_function_sampler> sampler;
    if (points && !ctx_.full_potential()) {
        sampler = std::make_unique<Smooth_periodic_function_sampler>(ctx_.gvec(), coordinates);
    }
    auto& fft = ctx_.spfft<double>();
    int nr    = points ? static_cast<int>(coordinates.size()) : fft.local_slice_size();
    int ns    = ctx_.num_mag_dims() + 1;
    xc_point_fields_t derivatives(nr, ns);
    auto& [vrho, vgrad, vtau] = derivatives;
    vrho.zero();
    vtau.zero();
    vgrad.zero();
    auto fields = orbital_fields(ctx_, density__);
    // Apply symmetry to the reconstructed fields and its transpose before the basis-specific adjoint.
    auto evaluate_fields = [&](xc_point_fields_t& input) {
        std::optional<XC_point_symmetry> symmetry;
        if (points && ctx_.use_symmetry()) {
            symmetry.emplace(ctx_, *points);
            input = symmetry->apply(input);
        }
        xc_callback_input_t in{nr,
                               ns,
                               unit_cell_.omega() / ctx_.fft_grid().num_points(),
                               input.rho.at(memory_t::host),
                               input.gradient.at(memory_t::host),
                               input.tau.at(memory_t::host),
                               points.get()};
        xc_callback_output_t out{0, vrho.at(memory_t::host), vgrad.at(memory_t::host), vtau.at(memory_t::host)};
        evaluate(ctx_, in, out, ctx_.cb().external_xc_);
        if (symmetry) {
            derivatives = symmetry->apply(derivatives, true);
        }
        external_xc_energy_ = out.energy;
    };
    if (ctx_.full_potential()) {
        LAPW_xc_field_map map(density__, coordinates);
        auto input = map.sample(fields[0], fields[1]);
        evaluate_fields(input);
        lapw_xc_ = std::make_shared<lapw_xc_field_adjoint_t>(map.adjoint(derivatives));
        return;
    }
    xc_point_fields_t input(nr, ns);
    auto& [rho, grad, tau] = input;
    for (int s = 0; s < ns; s++) {
        auto& r = fields[0][s];
        auto& t = fields[1][s];
        if (sampler) {
            auto sampled_r = sampler->sample(r), sampled_t = sampler->sample(t);
            for (int p = 0; p < nr; p++) {
                rho(p, s) = sampled_r[p][0];
                tau(p, s) = sampled_t[p][0];
                for (int x = 0; x < 3; x++) {
                    grad(p, x, s) = sampled_r[p][x + 1];
                }
            }
        } else {
            auto g = to_rg(gradient(r));
            r.fft_transform(1);
            t.fft_transform(1);
            for (int p = 0; p < nr; p++) {
                rho(p, s) = r.value(p);
                tau(p, s) = t.value(p);
                for (int x = 0; x < 3; x++) {
                    grad(p, x, s) = g[x].value(p);
                }
            }
        }
    }
    std::unique_ptr<PAW_xc_reconstruction> reconstruction;
    if (ctx_.unit_cell().augment()) {
        reconstruction = std::make_unique<PAW_xc_reconstruction>(density__, coordinates);
        reconstruction->add_to(rho, grad, tau);
    } else if (points) {
        add_core_fields(ctx_, coordinates, rho, grad, tau);
    }
    evaluate_fields(input);
    if (reconstruction) {
        external_projector_d_mtrx_ = reconstruction->projector_matrices(vrho, vgrad, vtau);
    }
    kinetic_potential_->zero();
    // Reuse sampled-field buffers for the spin-channel potentials.
    auto potentials = std::move(fields);
    for (int s = 0; s < ns; s++) {
        auto& v = potentials[0][s];
        auto& t = potentials[1][s];
        if (sampler) {
            std::vector<std::array<double, 4>> dr(nr), dt(nr);
            for (int p = 0; p < nr; p++) {
                dr[p] = {vrho(p, s), vgrad(p, 0, s), vgrad(p, 1, s), vgrad(p, 2, s)};
                dt[p] = {vtau(p, s), 0, 0, 0};
            }
            sampler->adjoint(dr, v);
            sampler->adjoint(dt, t);
            v.fft_transform(1);
            t.fft_transform(1);
        } else {
            Smooth_periodic_vector_function<double> g(fft, ctx_.gvec_fft_sptr());
            for (int x = 0; x < 3; x++) {
                for (int p = 0; p < nr; p++) {
                    g[x].value(p) = vgrad(p, x, s);
                }
                g[x].fft_transform(-1);
            }
            auto div = to_rg(divergence(g));
            for (int p = 0; p < nr; p++) {
                v.value(p) = vrho(p, s) - div.value(p);
                t.value(p) = vtau(p, s);
            }
        }
    }
    for (int p = 0; p < fft.local_slice_size(); p++) {
        if (ns == 1) {
            xc_potential_->rg().value(p) += potentials[0][0].value(p);
            kinetic_potential_->scalar().rg().value(p) += potentials[1][0].value(p);
        } else if (ns == 2) { // transform spin channels to scalar and magnetic potentials
            auto v_up = potentials[0][0].value(p), v_dn = potentials[0][1].value(p);
            auto t_up = potentials[1][0].value(p), t_dn = potentials[1][1].value(p);
            xc_potential_->rg().value(p) += 0.5 * (v_up + v_dn);
            effective_magnetic_field(0).rg().value(p) += 0.5 * (v_up - v_dn);
            kinetic_potential_->scalar().rg().value(p) += 0.5 * (t_up + t_dn);
            kinetic_potential_->vector(0).rg().value(p) += 0.5 * (t_up - t_dn);
        } else {
            xc_potential_->rg().value(p) += potentials[0][0].value(p);
            for (int j = 1; j < 4; j++) {
                effective_magnetic_field(j - 1).rg().value(p) += potentials[0][j].value(p);
            }
            for (int j = 0; j < 4; j++) {
                kinetic_potential_->component(j).rg().value(p) = potentials[1][j].value(p);
            }
        }
    }
    kinetic_potential_->fft_transform(-1);
}

lapw_xc_field_adjoint_t
Potential::lapw_xc_response(Density const& density, Field4D const* drho, Field4D const* dtau,
                            xc_geometry_direction_t const* direction) const
{
    auto const& cb = ctx_.cb();
    if (!ctx_.full_potential() || !cb.external_xc_response_ || !cb.external_xc_points_ || bool(drho) != bool(dtau) ||
        (!drho && !direction) || (direction && !cb.external_xc_quadrature_direction_))
        RTE_THROW("LAPW XC response requires point fields, their Hessian and a quadrature direction for geometry "
                  "changes");
    auto const& q = *cb.external_xc_points_;
    q.validate(ctx_);
    int nr = q.coordinates.size(), ns = ctx_.num_spins();
    std::vector<r3::vector<double>> points(q.coordinates.begin(), q.coordinates.end());
    LAPW_xc_field_map map(density, points);
    auto fields = orbital_fields(ctx_, density);
    auto base   = map.sample(fields[0], fields[1]);
    xc_point_fields_t delta(nr, ns);
    delta.rho.zero();
    delta.gradient.zero();
    delta.tau.zero();
    if (drho) {
        auto df = spin_fields(ctx_, *drho, *dtau);
        delta   = LAPW_xc_field_map(*drho, *dtau, points).sample(df[0], df[1]);
    }
    xc_point_derivatives_t dq(q);
    LAPW_xc_field_map::motion_t motion;
    if (direction) {
        ctx_.comm().collective_call([&] {
            if (direction->atoms.size() != static_cast<size_t>(unit_cell_.num_atoms()))
                RTE_THROW("Invalid atom count in point XC geometry direction");
        });
        ctx_.comm().collective_call([&] { cb.external_xc_quadrature_direction_(ctx_, q, *direction, dq); });
        ctx_.comm().collective_call([&] {
            if (dq.coordinates.size() != q.coordinates.size() || dq.block_centres.size() != q.block_centres.size() ||
                dq.energy_weights.size() != q.energy_weights.size() ||
                dq.descriptor_weights.size() != q.descriptor_weights.size())
                RTE_THROW("XC quadrature direction does not match the point set");
            motion = map.motion(*direction, dq);
        });
        auto moving = map.geometry_response(fields[0], fields[1], motion);
        for (size_t i = 0; i < delta.rho.size(); ++i) {
            delta.rho[i] += moving.rho[i];
            delta.tau[i] += moving.tau[i];
        }
        for (size_t i = 0; i < delta.gradient.size(); ++i)
            delta.gradient[i] += moving.gradient[i];
    }
    auto ptr = [](auto& f) { return f.at(memory_t::host); };
    xc_callback_input_t in{
            nr, ns, unit_cell_.omega() / ctx_.fft_grid().num_points(), ptr(base.rho), ptr(base.gradient), ptr(base.tau),
            &q};
    xc_callback_direction_t d{ptr(delta.rho), ptr(delta.gradient), ptr(delta.tau), direction ? &dq : nullptr};
    xc_point_fields_t hv(nr, ns);
    hv.rho.zero();
    hv.gradient.zero();
    hv.tau.zero();
    xc_callback_response_t out{ptr(hv.rho), ptr(hv.gradient), ptr(hv.tau)};
    ctx_.comm().collective_call([&] {
        cb.external_xc_response_(ctx_, in, d, out);
        for (auto const* v : {&hv.rho, &hv.tau})
            for (size_t i = 0; i < v->size(); ++i)
                if (!std::isfinite((*v)[i]))
                    RTE_THROW("Nonfinite point XC Hessian response");
        for (size_t i = 0; i < hv.gradient.size(); ++i)
            if (!std::isfinite(hv.gradient[i]))
                RTE_THROW("Nonfinite point XC gradient response");
    });
    auto result = map.adjoint(hv);
    if (direction) {
        // d(A^T v) = A^T H d(input) + dA^T v, where A samples physical fields.
        xc_point_fields_t v(nr, ns);
        v.rho.zero();
        v.gradient.zero();
        v.tau.zero();
        xc_callback_output_t raw{0, ptr(v.rho), ptr(v.gradient), ptr(v.tau)};
        evaluate(ctx_, in, raw, cb.external_xc_);
        auto m = map.adjoint(v, &motion);
        for (size_t ia = 0; ia < m.local.size(); ++ia)
            for (int part = 0; part < 2; ++part) {
                for (int s = 0; s < ns; ++s)
                    result.local[ia][part][s] += m.local[ia][part][s];
                for (size_t i = 0; i < m.core[ia][part].size(); ++i)
                    result.core[ia][part][i] += m.core[ia][part][i];
            }
        for (int s = 0; s < ns; ++s)
            for (int ig = 0; ig < ctx_.gvec().count(); ++ig) {
                result.rho[s].f_pw_local(ig) += m.rho[s].f_pw_local(ig);
                result.tau[s].f_pw_local(ig) += m.tau[s].f_pw_local(ig);
            }
    }
    return result;
}

xc_geometry_derivatives_t
Potential::external_xc_geometry(Density const& density__) const
{
    if (ctx_.num_mag_dims() == 3) {
        RTE_THROW("spinor point XC does not support forces or stress");
    }
    if (ctx_.processing_unit() == device_t::GPU) {
        RTE_THROW("GPU external XC does not yet support forces or stress");
    }
    int failed = !ctx_.cb().external_xc_ || !ctx_.cb().external_xc_points_ || !ctx_.cb().external_xc_geometry_ ||
                 !ctx_.cb().external_xc_pullback_ || !density__.has_kinetic_density() || add_delta_rho_xc_ != 0 ||
                 add_delta_mag_xc_ != 0;
    ctx_.comm().allreduce<int, mpi::op_t::max>(&failed, 1);
    if (failed) {
        RTE_THROW("external XC geometry requires point, field-geometry and quadrature-pullback callbacks");
    }
    validate_external_xc_context(ctx_);
    auto const& q = *ctx_.cb().external_xc_points_;
    std::vector<r3::vector<double>> points;
    for (auto const& r : q.coordinates) {
        points.emplace_back(r);
    }
    auto fields = orbital_fields(ctx_, density__);
    int nr = static_cast<int>(points.size()), ns = ctx_.num_spins();
    if (ctx_.full_potential()) {
        LAPW_xc_field_map map(density__, points);
        auto input = map.sample(fields[0], fields[1]);
        xc_point_fields_t adj(nr, ns);
        adj.rho.zero();
        adj.gradient.zero();
        adj.tau.zero();
        xc_point_derivatives_t d(q);
        xc_callback_input_t in{nr,
                               ns,
                               unit_cell_.omega() / ctx_.fft_grid().num_points(),
                               input.rho.at(memory_t::host),
                               input.gradient.at(memory_t::host),
                               input.tau.at(memory_t::host),
                               &q};
        xc_callback_output_t out{0, adj.rho.at(memory_t::host), adj.gradient.at(memory_t::host),
                                 adj.tau.at(memory_t::host), &d};
        evaluate(ctx_, in, out, ctx_.cb().external_xc_geometry_);
        auto local = map.geometry_adjoint(fields[0], fields[1], adj);
        for (int p = 0; p < nr; ++p) {
            for (int x = 0; x < 3; ++x) {
                d.coordinates[p][x] += local.points[p][x];
            }
        }
        return pull_back_geometry(ctx_, q, d, local.atoms, local.lattice);
    }
    Smooth_periodic_function_sampler sampler(ctx_.gvec(), points);
    xc_point_fields_t input(nr, ns);
    auto& [rho, grad, tau] = input;
    xc_point_fields_t derivatives(nr, ns);
    auto& [vrho, vgrad, vtau] = derivatives;
    vrho.zero();
    vtau.zero();
    vgrad.zero();
    for (int s = 0; s < ns; s++) {
        auto n = sampler.sample(fields[0][s]), t = sampler.sample(fields[1][s]);
        for (int p = 0; p < nr; p++) {
            rho(p, s) = n[p][0];
            tau(p, s) = t[p][0];
            for (int x = 0; x < 3; x++) {
                grad(p, x, s) = n[p][x + 1];
            }
        }
    }
    std::unique_ptr<PAW_xc_reconstruction> reconstruction;
    if (ctx_.unit_cell().augment()) {
        reconstruction = std::make_unique<PAW_xc_reconstruction>(density__, points);
        reconstruction->add_to(rho, grad, tau);
    } else {
        add_core_fields(ctx_, points, rho, grad, tau);
    }
    xc_point_derivatives_t d(q);
    std::optional<XC_point_symmetry> symmetry;
    xc_point_fields_t raw(0, ns);
    if (ctx_.use_symmetry()) {
        symmetry.emplace(ctx_, q);
        raw   = std::move(input);
        input = symmetry->apply(raw);
    }
    xc_callback_input_t in{nr, ns, 0, rho.at(memory_t::host), grad.at(memory_t::host), tau.at(memory_t::host), &q};
    xc_callback_output_t out{0, vrho.at(memory_t::host), vgrad.at(memory_t::host), vtau.at(memory_t::host), &d};
    evaluate(ctx_, in, out, ctx_.cb().external_xc_geometry_);
    r3::matrix<double> lattice;
    if (symmetry) {
        lattice     = symmetry->geometry_adjoint(raw, derivatives);
        derivatives = symmetry->apply(derivatives, true);
    }
    for (int s = 0; s < ns; s++) {
        std::vector<std::array<double, 4>> dn(nr), dt(nr);
        for (int p = 0; p < nr; p++) {
            dn[p] = {vrho(p, s), vgrad(p, 0, s), vgrad(p, 1, s), vgrad(p, 2, s)};
            dt[p] = {vtau(p, s), 0, 0, 0};
        }
        auto n = sampler.geometry_adjoint(fields[0][s], dn), t = sampler.geometry_adjoint(fields[1][s], dt);
        lattice += n.lattice + t.lattice;
        for (int p = 0; p < nr; p++) {
            for (int x = 0; x < 3; x++) {
                d.coordinates[p][x] += n.points[p][x] + t.points[p][x];
            }
        }
    }
    int nat = unit_cell_.num_atoms();
    mdarray<double, 2> core_atoms({3, nat});
    core_atoms.zero();
    r3::matrix<double> core_lattice;
    // For d = r_p - R_a - A n, the point derivative is the radial gradient
    // contraction plus H(rho_core) times the gradient covector. The atom
    // derivative has the opposite sign, and the cell derivative is -dE/dd * n^T.
    if (reconstruction) {
        auto local = reconstruction->geometry_adjoint(derivatives);
        core_atoms = std::move(local.atoms);
        lattice += local.lattice;
        for (int p = 0; p < nr; p++) {
            for (int x = 0; x < 3; x++) {
                d.coordinates[p][x] += local.points[p][x];
            }
        }
    } else {
        for_each_core_sample(
                ctx_, points,
                [&](auto p, int ia, auto const& image, double r, auto const& u, auto const& n, auto const& t) {
                    r3::vector<double> v{0, 0, 0};
                    double transverse = n[1] / r;
                    for (int s = 0; s < ns; s++) {
                        r3::vector<double> g{vgrad(p, 0, s), vgrad(p, 1, s), vgrad(p, 2, s)};
                        double radial = vrho(p, s) * n[1] + vtau(p, s) * t[1] + (n[2] - transverse) * r3::dot(g, u);
                        v += (1.0 / ns) * (radial * u + transverse * g);
                    }
                    for (int x = 0; x < 3; x++) {
                        d.coordinates[p][x] += v[x];
                        core_atoms(x, ia) -= v[x];
                        for (int y = 0; y < 3; y++) {
                            core_lattice(x, y) -= v[x] * image[y];
                        }
                    }
                });
        ctx_.comm().allreduce(core_atoms.at(memory_t::host), core_atoms.size());
        ctx_.comm().allreduce(&core_lattice(0, 0), 9);
        lattice += core_lattice;
    }
    return pull_back_geometry(ctx_, q, d, core_atoms, lattice);
}

} // namespace sirius
