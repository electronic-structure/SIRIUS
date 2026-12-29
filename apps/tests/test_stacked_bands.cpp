/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file test_stacked_bands.cpp
 *
 *  \brief Compare the band solver and the valence density of the stacked engine with the normal code.
 *
 *  For each input: application of H and S, band energies, density and density matrix from the same wave-functions.
 *  With --scf a self-consistent loop is run for each crystal alone and for all of them together and is compared with
 *  DFT_ground_state::find().
 */

#include <chrono>
#include <cstdio>
#include <filesystem>
#include "sirius.hpp"
#include "beta_projectors/beta_projectors.hpp"
#include "density/occupation_matrix.hpp"
#include "dft/dft_ground_state.hpp"
#include "dft/energy.hpp"
#include "core/json.hpp"
#include "hamiltonian/diagonalize.hpp"
#include "hamiltonian/hamiltonian.hpp"
#include "stacked/crystal_bands.hpp"
#include "stacked/crystal_bands_impl.hpp"

using namespace sirius;
using stacked::Backend;
using stacked::Band_request;
using stacked::complex_t;
using stacked::Crystal_bands;
using stacked::Density_request;

static int num_failed{0};

static void
report(std::string const& label__, double diff__, double tol__)
{
    bool ok = diff__ <= tol__;
    num_failed += !ok;
    std::printf("  %-52s %10.2e  %s\n", label__.c_str(), diff__, ok ? "OK" : "FAILED");
    std::fflush(stdout);
}

static double
now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// A crystal with its normal serial objects.
struct Crystal
{
    std::string label;
    std::unique_ptr<Simulation_context> ctx;
    std::unique_ptr<K_point_set> kset;
    std::unique_ptr<DFT_ground_state> dft;

    Crystal(std::string const& fname__, json const& change__, bool gamma__ = false)
    {
        auto dict = read_json_from_file(fname__);
        dict.merge_patch(change__);
        auto path = std::filesystem::path(fname__).parent_path();
        for (auto& e : dict["unit_cell"]["atom_files"].items()) {
            e.value() = (path / e.value().get<std::string>()).string();
        }
        label                              = path.filename().string();
        dict["control"]["verbosity"]       = 0;
        dict["control"]["processing_unit"] = "cpu";
        if (!gamma__) {
            dict["parameters"]["gamma_point"] = false;
        }
        ctx = std::make_unique<Simulation_context>(dict, mpi::Communicator::self());
        ctx->initialize();
        auto& p = ctx->cfg().parameters();
        kset    = std::make_unique<K_point_set>(*ctx, p.ngridk(), p.shiftk(), ctx->use_symmetry() && p.use_ibz());
        dft     = std::make_unique<DFT_ground_state>(*kset);
    }

    /// Density and potential of free atoms, wave-functions are not touched.
    void
    initial_potential()
    {
        dft->density().initial_density();
        dft->potential().generate(dft->density(), ctx->use_symmetry(), true);
    }

    double
    empty_tolerance(double tol__) const
    {
        auto& itso = ctx->cfg().iterative_solver();
        return std::max(tol__ * itso.tolerance_ratio(), itso.empty_states_tolerance());
    }

    std::vector<double>
    band_energies() const
    {
        std::vector<double> e;
        for (int ik = 0; ik < kset->num_kpoints(); ik++) {
            for (int ispn = 0; ispn < ctx->num_spinors(); ispn++) {
                for (int j = 0; j < ctx->num_bands(); j++) {
                    e.push_back(kset->get<double>(ik)->band_energy(j, ispn));
                }
            }
        }
        return e;
    }
};

static double
max_diff(std::vector<double> const& a__, std::vector<double> const& b__)
{
    double d{0};
    for (size_t i = 0; i < a__.size(); i++) {
        double x = std::abs(a__[i] - b__[i]);
        d        = std::isfinite(x) ? std::max(d, x) : 1e100;
    }
    return d;
}

/// Apply H and S with both codes to the present wave-functions; compare the preconditioner.
static void
test_h_s(Crystal& c__, Backend& backend__, Crystal_bands& bands__, Hamiltonian0<double> const& H0__)
{
    auto& ctx = *c__.ctx;
    int nsc   = (ctx.num_mag_dims() == 3) ? 2 : 1;
    int nb    = ctx.num_bands();
    double diff_h{0}, diff_s{0}, max_h{0}, diff_d{0};
    auto& impl = bands__.impl();
    std::vector<double> hd(impl.h_diag.size()), od(impl.o_diag.size());
    impl.h_diag.download(hd.data());
    impl.o_diag.download(od.data());

    for (int ik = 0; ik < c__.kset->num_kpoints(); ik++) {
        auto& kp = *c__.kset->get<double>(ik);
        auto Hk  = H0__(kp);
        int ngk  = kp.num_gkvec();
        auto hod = Hk.get_h_o_diag_pw<double, 3>();
        for (int s = 0; s < ctx.num_spins(); s++) {
            for (int ig = 0; ig < ngk; ig++) {
                size_t i = impl.k[ik].gk_offset * ctx.num_spins() + static_cast<size_t>(ngk) * s + ig;
                diff_d   = std::max(diff_d, std::abs(hd[i] - hod.first(ig, s)));
                diff_d   = std::max(diff_d, std::abs(od[i] - hod.second(ig, s)));
            }
        }
        auto wf = [&](int nmd) {
            return wf::Wave_functions<double>(kp.gkvec_sptr(), wf::num_mag_dims(nmd), wf::num_bands(nb),
                                              memory_t::host);
        };
        int nmd = (nsc == 2) ? 3 : 0;
        for (int ispn = 0; ispn < ctx.num_spinors(); ispn++) {
            auto phi  = wf(nmd);
            auto hphi = wf(nmd);
            auto sphi = wf(nmd);
            size_t n  = static_cast<size_t>(ngk) * nsc * nb;
            std::vector<complex_t> x(n), hx(n), sx(n);
            for (int j = 0; j < nb; j++) {
                for (int s = 0; s < nsc; s++) {
                    for (int ig = 0; ig < ngk; ig++) {
                        auto z = random<complex_t>() / (1.0 + kp.gkvec().gkvec_cart(gvec_index_t::local(ig)).length2());
                        phi.pw_coeffs(ig, wf::spin_index(s), wf::band_index(j)) = z;
                        x[ig + static_cast<size_t>(ngk) * (s + nsc * j)]        = z;
                    }
                }
            }
            auto sr = (nsc == 2) ? wf::spin_range(0, 2) : wf::spin_range(ispn);
            Hk.apply_h_s<complex_t>(sr, wf::band_range(0, nb), phi, &hphi, &sphi);
            stacked::apply_h_s(bands__, ik, ispn, nb, x.data(), hx.data(), sx.data());
            for (int j = 0; j < nb; j++) {
                for (int s = 0; s < nsc; s++) {
                    for (int ig = 0; ig < ngk; ig++) {
                        size_t i = ig + static_cast<size_t>(ngk) * (s + nsc * j);
                        auto h   = hphi.pw_coeffs(ig, wf::spin_index(s), wf::band_index(j));
                        diff_h   = std::max(diff_h, std::abs(hx[i] - h));
                        max_h    = std::max(max_h, std::abs(h));
                        diff_s   = std::max(diff_s,
                                            std::abs(sx[i] - sphi.pw_coeffs(ig, wf::spin_index(s), wf::band_index(j))));
                    }
                }
            }
        }
    }
    report("H|phi>, relative to the largest element", diff_h / max_h, 1e-12);
    report("S|phi>", diff_s, 1e-12);
    report("diagonal of H and S", diff_d, 1e-10);
}

/// Run the solver of the stacked engine for one crystal.
static Band_request
stacked_diagonalize(Crystal& c__, Backend& backend__, Crystal_bands& bands__, double tol__, double empty_tol__,
                    int num_steps__)
{
    std::vector<Band_request> req(1);
    req[0].crystal         = &bands__;
    req[0].tolerance       = tol__;
    req[0].empty_tolerance = empty_tol__;
    req[0].num_steps       = num_steps__;
    stacked::diagonalize(backend__, req);
    if (!req[0].error.empty()) {
        std::printf("  error: %s\n", req[0].error.c_str());
        num_failed++;
    }
    return req[0];
}

static double
pw_diff(Density const& a__, Density const& b__, Simulation_context const& ctx__)
{
    double d{0};
    for (int j = 0; j < ctx__.num_mag_dims() + 1; j++) {
        for (int ig = 0; ig < ctx__.gvec().count(); ig++) {
            d = std::max(d, std::abs(a__.component(j).rg().f_pw_local(ig) - b__.component(j).rg().f_pw_local(ig)));
        }
    }
    return d;
}

static void
test_density(Crystal& c__, Backend& backend__, Crystal_bands& bands__)
{
    auto& ctx = *c__.ctx;
    c__.kset->find_band_occupancies<double>();

    Density a(ctx), b(ctx);
    a.generate<double>(*c__.kset, nullptr, false, false, false);

    for (int from_host : {0, 1}) {
        if (from_host) {
            /* projections <beta|psi> have to be computed again */
            bands__.wave_functions_to_device();
        }
        std::vector<Density_request> req(1);
        req[0].crystal = &bands__;
        req[0].density = &b;
        stacked::generate_valence(backend__, req);
        if (!req[0].error.empty()) {
            std::printf("  error: %s\n", req[0].error.c_str());
            num_failed++;
        }
        double diff_dm{0};
        for (int ia = 0; ia < ctx.unit_cell().num_atoms(); ia++) {
            for (size_t i = 0; i < a.density_matrix(ia).size(); i++) {
                diff_dm = std::max(diff_dm, std::abs(a.density_matrix(ia)[i] - b.density_matrix(ia)[i]));
            }
        }
        report("density matrix", diff_dm, 1e-10);
        if (ctx.hubbard_correction()) {
            double d{0};
            auto& oa = a.occupation_matrix();
            auto& ob = b.occupation_matrix();
            for (int i = 0; i < oa.num_atomic_levels(); i++) {
                for (size_t l = 0; l < oa.local(i).size(); l++) {
                    d = std::max(d, std::abs(oa.local(i)[l] - ob.local(i)[l]));
                }
            }
            report("occupation matrix", d, 1e-10);
        }
        b.generate_from_smooth_valence(*c__.kset, false);
        a.generate<double>(*c__.kset, nullptr, false, true, true);
        report("density and magnetization", pw_diff(a, b, ctx), 1e-10);
    }
}

static void
test_bands(std::string const& fname__, json const& change__, Backend& backend__, double tol__)
{
    Crystal c(fname__, change__);
    auto& ctx = *c.ctx;
    std::printf("%s: %i atoms, %i k-points, %i bands, %i spins, box %i %i %i\n", c.label.c_str(),
                ctx.unit_cell().num_atoms(), c.kset->num_kpoints(), ctx.num_bands(), ctx.num_spins(),
                ctx.fft_coarse_grid()[0], ctx.fft_coarse_grid()[1], ctx.fft_coarse_grid()[2]);

    c.initial_potential();
    Hamiltonian0<double> H0(c.dft->potential());
    Crystal_bands bands(backend__, ctx, *c.kset);
    bands.set_potential(H0);

    test_h_s(c, backend__, bands, H0);

    /* the same starting wave-functions for both solvers */
    initialize_subspace(*c.kset, H0);
    bands.wave_functions_to_device();
    std::vector<Band_request> init(1);

    int num_steps = 60;
    for (double tol : {1e-2, 1e-5, tol__}) {
        double etol = (tol == tol__) ? 0 : c.empty_tolerance(tol);
        initialize_subspace(*c.kset, H0);
        bands.wave_functions_to_device();

        int n0                 = ctx.num_loc_op_applied();
        double t0              = now();
        auto r                 = sirius::diagonalize<double, double>(H0, *c.kset, tol, num_steps);
        double t1              = now();
        int n1                 = ctx.num_loc_op_applied() - n0;
        auto e0                = c.band_energies();
        auto psi_ref_converged = r.converged;
        for (int ik = 0; ik < c.kset->num_kpoints(); ik++) {
            for (int ispn = 0; ispn < ctx.num_spinors(); ispn++) {
                for (int j = 0; j < ctx.num_bands(); j++) {
                    c.kset->get<double>(ik)->band_occupancy(j, ispn, ctx.max_occupancy());
                }
            }
        }
        double t2 = now();
        auto req  = stacked_diagonalize(c, backend__, bands, tol, etol, num_steps);
        double t3 = now();
        auto e1   = c.band_energies();
        std::printf("  tolerance %.0e: H applied %6i (normal) %6li (stacked), iterations %.2f %.2f, seconds %.3f %.3f, "
                    "converged %i %i\n",
                    tol, n1, static_cast<long>(req.num_h_applied), r.avg_num_iter, req.avg_num_iter, t1 - t0, t3 - t2,
                    static_cast<int>(psi_ref_converged), static_cast<int>(req.converged));
        if (tol == tol__) {
            report("band energies", max_diff(e0, e1), 1e-8);
        } else {
            std::printf("  largest difference of band energies %.2e\n", max_diff(e0, e1));
        }
    }

    /* starting wave-functions */
    init[0].crystal = &bands;
    stacked::initialize_subspace(backend__, init);
    if (!init[0].error.empty()) {
        std::printf("  error: %s\n", init[0].error.c_str());
        num_failed++;
    }
    auto req = stacked_diagonalize(c, backend__, bands, tol__, 0, 1);
    auto e1  = c.band_energies();
    initialize_subspace(*c.kset, H0);
    sirius::diagonalize<double, double>(H0, *c.kset, tol__, 1);
    report("band energies of starting functions", max_diff(c.band_energies(), e1), 1e-8);

    req = stacked_diagonalize(c, backend__, bands, 1e-6, 1e-6, 20);
    bands.wave_functions_to_host();
    test_density(c, backend__, bands);
}

/// Self-consistent loop of one crystal, same as in DFT_ground_state::find().
struct Scf
{
    Crystal c;
    std::unique_ptr<Crystal_bands> bands;
    double tol{0};
    double eold{0};
    double etot{0};
    int num_iter{0};
    bool converged{false};
    int64_t num_h{0};
    std::string error;

    Scf(std::string const& fname__, json const& change__, Backend& backend__)
        : c(fname__, change__)
    {
        c.initial_potential();
        bands = std::make_unique<Crystal_bands>(backend__, *c.ctx, *c.kset);
        tol   = c.ctx->cfg().iterative_solver().energy_tolerance();
        c.dft->density().mixer_init(c.ctx->cfg().mixer());
    }

    void
    update(int max_iter__)
    {
        auto& ctx  = *c.ctx;
        auto& itso = ctx.cfg().iterative_solver();
        auto& rho  = c.dft->density();
        rho.generate_from_smooth_valence(*c.kset, ctx.use_symmetry());
        double e1 = energy_potential(rho, c.dft->potential());
        Density rho1(ctx);
        copy(rho, rho1);
        double rms = rho.mix();
        double t   = ctx.cfg().mixer().use_hartree() ? rms * rms / std::max(1.0, ctx.unit_cell().num_electrons()) : rms;
        t          = std::min(itso.tolerance_scale()[0] * t, itso.tolerance_scale()[1] * tol);
        tol        = std::max(itso.min_tolerance(), t);
        c.dft->potential().generate(rho, ctx.use_symmetry(), true);
        double corr{0};
        if (ctx.cfg().parameters().use_scf_correction()) {
            corr = energy_potential(rho1, c.dft->potential()) - e1;
        }
        etot = total_energy(ctx, *c.kset, rho, c.dft->potential()) + corr;
        num_iter++;
        auto& p   = ctx.cfg().parameters();
        converged = (std::abs(eold - etot) < p.energy_tol() && rms < p.density_tol()) || num_iter == max_iter__;
        eold      = etot;
    }
};

/// Returns the time of band problems and of the density.
static std::array<double, 2>
run_scf(std::vector<std::unique_ptr<Scf>>& scf__, Backend& backend__)
{
    std::array<double, 2> t{0, 0};
    bool start{true};
    while (true) {
        std::vector<Scf*> active;
        std::vector<Band_request> req;
        std::vector<std::unique_ptr<Hamiltonian0<double>>> H0;
        double t0 = now();
        for (auto& s : scf__) {
            if (!s->converged && s->error.empty()) {
                H0.push_back(std::make_unique<Hamiltonian0<double>>(s->c.dft->potential()));
                s->bands->set_potential(*H0.back());
                Band_request r;
                r.crystal         = s->bands.get();
                r.tolerance       = s->tol;
                r.empty_tolerance = s->c.empty_tolerance(s->tol);
                r.num_steps       = s->c.ctx->cfg().iterative_solver().num_steps();
                req.push_back(r);
                active.push_back(s.get());
            }
        }
        if (active.empty()) {
            return t;
        }
        if (start) {
            stacked::initialize_subspace(backend__, req);
            start = false;
            for (size_t i = 0; i < req.size(); i++) {
                active[i]->num_h += req[i].num_h_applied;
            }
        }
        stacked::diagonalize(backend__, req);
        double t1 = now();
        std::vector<Density_request> dreq;
        for (size_t i = 0; i < req.size(); i++) {
            active[i]->num_h += req[i].num_h_applied;
            active[i]->error = req[i].error;
            active[i]->c.kset->find_band_occupancies<double>();
            Density_request d;
            d.crystal = active[i]->bands.get();
            d.density = &active[i]->c.dft->density();
            dreq.push_back(d);
        }
        double t2 = now();
        stacked::generate_valence(backend__, dreq);
        double t3 = now();
        t[0] += t1 - t0;
        t[1] += t3 - t2;
        for (size_t i = 0; i < req.size(); i++) {
            if (!dreq[i].error.empty()) {
                active[i]->error = dreq[i].error;
            }
            if (active[i]->error.empty()) {
                active[i]->update(active[i]->c.ctx->cfg().parameters().num_dft_iter());
            }
        }
    }
}

static void
test_scf(std::vector<std::string> const& fname__, json const& change__, Backend& backend__, bool skip_normal__)
{
    std::vector<std::unique_ptr<Scf>> together;
    std::vector<double> alone;
    std::vector<int> alone_iter;
    for (auto& f : fname__) {
        std::vector<std::unique_ptr<Scf>> one;
        one.push_back(std::make_unique<Scf>(f, change__, backend__));
        auto t  = run_scf(one, backend__);
        auto& s = *one[0];
        std::printf("%s stacked: energy %.10f, SCF steps %3i, H applied %7li, seconds: bands %.2f density %.2f %s\n",
                    s.c.label.c_str(), s.etot, s.num_iter, static_cast<long>(s.num_h), t[0], t[1], s.error.c_str());
        std::fflush(stdout);
        alone.push_back(s.etot);
        alone_iter.push_back(s.num_iter);
        num_failed += !s.error.empty();
        if (!skip_normal__) {
            Crystal c(f, change__, true);
            auto& p = c.ctx->cfg().parameters();
            c.dft->initial_state();
            auto r = c.dft->find(p.density_tol(), p.energy_tol(), c.ctx->cfg().iterative_solver().energy_tolerance(),
                                 p.num_dft_iter(), false);
            int n  = r.contains("num_scf_iterations") ? r["num_scf_iterations"].get<int>() : -1;
            std::printf("%s normal : energy %.10f, SCF steps %3i, H applied %7i\n", c.label.c_str(),
                        c.dft->total_energy(), n, c.ctx->num_loc_op_applied());
            report("total energy", std::abs(c.dft->total_energy() - s.etot), std::max(1e-6, 10 * p.energy_tol()));
        }
    }
    if (fname__.size() > 1) {
        /* another order */
        for (size_t i = fname__.size(); i-- > 0;) {
            together.push_back(std::make_unique<Scf>(fname__[i], change__, backend__));
        }
        auto t = run_scf(together, backend__);
        std::printf("all together, seconds: bands %.2f density %.2f\n", t[0], t[1]);
        for (size_t i = 0; i < fname__.size(); i++) {
            auto& s = *together[fname__.size() - 1 - i];
            num_failed += (s.num_iter != alone_iter[i]);
            report(s.c.label + ": energy alone and in a batch", std::abs(s.etot - alone[i]),
                   backend__.name() == "cpu" ? 0 : 1e-10);
        }
    }
}

int
main(int argn, char** argv)
{
    cmd_args args(argn, argv,
                  {{"input=", "{string} comma separated list of input files"},
                   {"change=", "{string} JSON patch for all inputs"},
                   {"backend=", "{string} name of the backend"},
                   {"tol=", "{double} tight tolerance of band energies"},
                   {"scf", "run self-consistent loops"},
                   {"skip_normal", "do not run the normal code in self-consistent loops"}});
    auto input  = split(args.value<std::string>("input"), ',');
    auto change = json::parse(args.value<std::string>("change", "{}"));

    sirius::initialize(1);
    {
        auto backend = stacked::make_backend(args.value<std::string>("backend", "cpu"));
        if (args.exist("scf")) {
            test_scf(input, change, *backend, args.exist("skip_normal"));
        } else {
            for (auto& f : input) {
                test_bands(f, change, *backend, args.value<double>("tol", 1e-12));
            }
        }
        report("device memory is returned", backend->stats().bytes_allocated, 0);
    }
    sirius::finalize(1);
    std::printf("%s\n", num_failed ? "FAILED" : "PASSED");
    return num_failed ? 1 : 0;
}
