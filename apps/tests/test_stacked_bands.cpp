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
#include <limits>
#include <map>
#include <random>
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

/// Passes everything to another backend; measures time of kernels and can pretend that the device is small.
class Test_backend : public Backend
{
  private:
    Backend& b_;
    std::map<std::string, std::pair<double, int>> time_;

    template <typename F>
    void
    measure(char const* label__, F&& f__)
    {
        double t = now();
        f__();
        auto& e = time_[label__];
        e.first += now() - t;
        e.second++;
    }

  public:
    size_t limit{std::numeric_limits<size_t>::max()};

    explicit Test_backend(Backend& b__)
        : b_{b__}
    {
    }

    void
    print_time() const
    {
        std::printf("  time of kernels:");
        for (auto& e : time_) {
            std::printf(" %s %.3f (%i)", e.first.c_str(), e.second.first, e.second.second);
        }
        std::printf("\n");
    }

    std::string
    name() const override
    {
        return b_.name();
    }
    void*
    allocate(size_t bytes__) override
    {
        if (b_.stats().bytes_allocated + bytes__ > limit) {
            throw std::bad_alloc();
        }
        return b_.allocate(bytes__);
    }
    void
    deallocate(void* ptr__) noexcept override
    {
        b_.deallocate(ptr__);
    }
    size_t
    available() const override
    {
        size_t used = b_.stats().bytes_allocated;
        return std::min(b_.available(), limit > used ? limit - used : 0);
    }
    void
    copy_to_device(void* dst__, void const* src__, size_t bytes__) override
    {
        measure("copy_to_device", [&]() { b_.copy_to_device(dst__, src__, bytes__); });
    }
    void
    copy_to_host(void* dst__, void const* src__, size_t bytes__) override
    {
        measure("copy_to_host", [&]() { b_.copy_to_host(dst__, src__, bytes__); });
    }
    void
    zero(void* ptr__, size_t bytes__) override
    {
        measure("zero", [&]() { b_.zero(ptr__, bytes__); });
    }
    void
    discard(void* ptr__, size_t bytes__) override
    {
        b_.discard(ptr__, bytes__);
    }
    void
    apply_local(std::vector<stacked::Local_job> const& jobs__) override
    {
        measure("apply_local", [&]() { b_.apply_local(jobs__); });
    }
    void
    add_density(std::vector<stacked::Density_job> const& jobs__) override
    {
        measure("add_density", [&]() { b_.add_density(jobs__); });
    }
    void
    gemm(std::vector<stacked::Gemm_job> const& jobs__) override
    {
        measure("gemm", [&]() { b_.gemm(jobs__); });
    }
    void
    potrf(std::vector<stacked::Potrf_job>& jobs__) override
    {
        measure("potrf", [&]() { b_.potrf(jobs__); });
    }
    void
    trsm(std::vector<stacked::Trsm_job> const& jobs__) override
    {
        measure("trsm", [&]() { b_.trsm(jobs__); });
    }
    void
    heevd(std::vector<stacked::Heevd_job>& jobs__) override
    {
        measure("heevd", [&]() { b_.heevd(jobs__); });
    }
    void
    residuals(std::vector<stacked::Residual_job>& jobs__) override
    {
        measure("residuals", [&]() { b_.residuals(jobs__); });
    }
    void
    copy(std::vector<stacked::Copy_job> const& jobs__) override
    {
        measure("copy", [&]() { b_.copy(jobs__); });
    }
    void
    make_projectors(std::vector<stacked::Projector_job> const& jobs__) override
    {
        measure("make_projectors", [&]() { b_.make_projectors(jobs__); });
    }
    stacked::Backend_stats
    stats() const override
    {
        return b_.stats();
    }
    void
    reset_stats() override
    {
        b_.reset_stats();
    }
};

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

    /// Otherwise the normal solver uses a larger tolerance for empty bands.
    void
    occupy_all_bands()
    {
        for (int ik = 0; ik < kset->num_kpoints(); ik++) {
            for (int ispn = 0; ispn < ctx->num_spinors(); ispn++) {
                for (int j = 0; j < ctx->num_bands(); j++) {
                    kset->get<double>(ik)->band_occupancy(j, ispn, ctx->max_occupancy());
                }
            }
        }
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
        auto hod = Hk.get_h_o_diag_pw<complex_t, 3>();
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

    /* <G|H|G> and <G|S|G> of the normal code, one plane-wave at a time. The preconditioner of the normal solver uses
       get_h_o_diag_pw<double, 3>, which drops the imaginary part of D and Q; it matters only for spin-orbit. */
    {
        auto& kp = *c__.kset->get<double>(c__.kset->num_kpoints() - 1);
        auto Hk  = H0__(kp);
        auto hor = Hk.get_h_o_diag_pw<double, 3>();
        int ngk  = kp.num_gkvec();
        int n    = std::min(ngk, 200);
        double diff{0}, diff_real{0};
        for (int s = 0; s < ctx.num_spins(); s++) {
            auto wf = [&]() {
                return wf::Wave_functions<double>(kp.gkvec_sptr(), wf::num_mag_dims(nsc == 2 ? 3 : 0), wf::num_bands(n),
                                                  memory_t::host);
            };
            auto phi  = wf();
            auto hphi = wf();
            auto sphi = wf();
            auto sp   = wf::spin_index(nsc == 2 ? s : 0);
            for (int i = 0; i < nsc; i++) {
                phi.zero(memory_t::host, wf::spin_index(i), wf::band_range(0, n));
            }
            for (int ig = 0; ig < n; ig++) {
                phi.pw_coeffs(ig, sp, wf::band_index(ig)) = 1;
            }
            auto sr = (nsc == 2) ? wf::spin_range(0, 2) : wf::spin_range(s);
            Hk.apply_h_s<complex_t>(sr, wf::band_range(0, n), phi, &hphi, &sphi);
            size_t offs = impl.k.back().gk_offset * ctx.num_spins() + static_cast<size_t>(ngk) * s;
            for (int ig = 0; ig < n; ig++) {
                double h = hphi.pw_coeffs(ig, sp, wf::band_index(ig)).real();
                double o = sphi.pw_coeffs(ig, sp, wf::band_index(ig)).real();
                /* Hubbard correction is not a part of the preconditioner */
                if (!ctx.hubbard_correction()) {
                    diff      = std::max(diff, std::abs(hd[offs + ig] - h));
                    diff_real = std::max(diff_real, std::abs(hor.first(ig, s) - h));
                }
                diff      = std::max(diff, std::abs(od[offs + ig] - o));
                diff_real = std::max(diff_real, std::abs(hor.second(ig, s) - o));
            }
        }
        report("diagonal of H and S against <G|H|G> and <G|S|G>", diff, 1e-10);
        std::printf("  %-52s %10.2e\n", "same for the preconditioner of the normal solver", diff_real);
    }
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
    std::printf("%s: %i atoms, %i k-points, %i bands, %i spins, box %i %i %i%s\n", c.label.c_str(),
                ctx.unit_cell().num_atoms(), c.kset->num_kpoints(), ctx.num_bands(), ctx.num_spins(),
                ctx.fft_coarse_grid()[0], ctx.fft_coarse_grid()[1], ctx.fft_coarse_grid()[2],
                ctx.unit_cell().augment() ? ", augmentation charge" : "");

    c.initial_potential();
    Hamiltonian0<double> H0(c.dft->potential());
    Crystal_bands bands(backend__, ctx, *c.kset);
    bands.set_potential(H0);

    test_h_s(c, backend__, bands, H0);

    /* the same starting wave-functions for both solvers */
    initialize_subspace(*c.kset, H0);
    bands.wave_functions_to_device();
    std::vector<Band_request> init(1);

    for (double tol : {1e-2, 1e-5, tol__}) {
        /* the last empty bands converge slowly */
        int num_steps = (tol == tol__) ? 200 : 60;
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
        c.occupy_all_bands();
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

    /* move an atom and deform the lattice; wave-functions stay on the device */
    auto& uc = ctx.unit_cell();
    auto pos = uc.atom(0).position();
    pos[0] += 0.01;
    pos[2] -= 0.02;
    uc.atom(0).set_position(pos);
    auto lv = uc.lattice_vectors();
    lv(0, 0) *= 1.01;
    lv(1, 2) += 0.02;
    uc.set_lattice_vectors(lv);
    c.dft->update();
    c.initial_potential();
    Hamiltonian0<double> H1(c.dft->potential());
    bands.update_geometry();
    bands.set_potential(H1);
    std::printf("  after a change of geometry:\n");
    test_h_s(c, backend__, bands, H1);
    c.occupy_all_bands();
    req    = stacked_diagonalize(c, backend__, bands, 1e-10, 0, 200);
    e1     = c.band_energies();
    auto r = sirius::diagonalize<double, double>(H1, *c.kset, 1e-10, 200);
    std::printf("  converged %i (normal) %i (stacked)\n", static_cast<int>(r.converged),
                static_cast<int>(req.converged));
    report("band energies", max_diff(c.band_energies(), e1), 1e-8);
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
    update(int max_iter__, bool stacked__ = true)
    {
        auto& ctx  = *c.ctx;
        auto& itso = ctx.cfg().iterative_solver();
        auto& rho  = c.dft->density();
        if (stacked__) {
            rho.generate_from_smooth_valence(*c.kset, ctx.use_symmetry());
        } else {
            rho.generate<double>(*c.kset, nullptr, ctx.use_symmetry(), true, true);
        }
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

/// Time of the band problems in the same loop with the normal solver.
static double
time_normal_scf(Scf& s__)
{
    double t{0};
    auto& ctx = *s__.c.ctx;
    while (!s__.converged) {
        double t0 = now();
        Hamiltonian0<double> H0(s__.c.dft->potential());
        if (s__.num_iter == 0) {
            initialize_subspace(*s__.c.kset, H0);
        }
        sirius::diagonalize<double, double>(H0, *s__.c.kset, s__.tol, ctx.cfg().iterative_solver().num_steps());
        t += now() - t0;
        s__.c.kset->find_band_occupancies<double>();
        s__.update(ctx.cfg().parameters().num_dft_iter(), false);
    }
    return t;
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
        /* orthogonality of wave-functions is reused between the steps, check that errors do not grow */
        double diff{0};
        auto& c = s.bands->impl();
        for (int ik = 0; ik < static_cast<int>(c.k.size()); ik++) {
            for (int ispn = 0; ispn < c.num_spin_steps; ispn++) {
                int m = c.problem_size(ik).m;
                int n = c.num_bands;
                std::vector<complex_t> psi(m * n), hpsi(m * n), spsi(m * n);
                backend__.copy_to_host(psi.data(), c.psi_ptr(ik, ispn), psi.size() * sizeof(complex_t));
                stacked::apply_h_s(*s.bands, ik, ispn, n, psi.data(), hpsi.data(), spsi.data());
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j < n; j++) {
                        complex_t z{i == j ? -1.0 : 0.0, 0};
                        for (int l = 0; l < m; l++) {
                            z += std::conj(psi[l + m * i]) * spsi[l + m * j];
                        }
                        diff = std::max(diff, std::abs(z));
                    }
                }
            }
        }
        report("orthogonality of wave-functions", diff, 1e-10);
        alone.push_back(s.etot);
        alone_iter.push_back(s.num_iter);
        num_failed += !s.error.empty();
        if (!skip_normal__) {
            Crystal c(f, change__, true);
            auto& p = c.ctx->cfg().parameters();
            c.dft->initial_state();
            auto r = c.dft->find(p.density_tol(), p.energy_tol(), c.ctx->cfg().iterative_solver().energy_tolerance(),
                                 p.num_dft_iter(), false);
            int n  = r.contains("num_scf_iterations") ? r["num_scf_iterations"].get<int>() + 1 : -1;
            std::printf("%s normal : energy %.10f, SCF steps %3i, H applied %7i\n", c.label.c_str(),
                        c.dft->total_energy(), n, c.ctx->num_loc_op_applied());
            Scf n1(f, change__, backend__);
            double tn = time_normal_scf(n1);
            std::printf("  seconds for band problems: %.2f normal, %.2f stacked\n", tn, t[0]);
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

/// Solve band problems of all crystals, each with its first potential.
static std::vector<std::vector<double>>
solve_all(std::vector<Crystal*> const& crystal__, std::vector<Crystal_bands>& bands__, Backend& backend__,
          std::vector<std::string>& error__)
{
    std::vector<Band_request> req(crystal__.size());
    for (size_t i = 0; i < req.size(); i++) {
        req[i].crystal         = &bands__[i];
        req[i].tolerance       = 1e-9;
        req[i].empty_tolerance = 1e-6;
        req[i].num_steps       = 40;
    }
    stacked::diagonalize(backend__, req);
    std::vector<std::vector<double>> e;
    error__.clear();
    for (size_t i = 0; i < req.size(); i++) {
        e.push_back(crystal__[i]->band_energies());
        error__.push_back(req[i].error);
    }
    return e;
}

/// The same with a stack which crystals enter one after another, every_th__ steps apart.
static std::vector<std::vector<double>>
solve_all_open(std::vector<Crystal*> const& crystal__, std::vector<Crystal_bands>& bands__, Backend& backend__,
               std::vector<std::string>& error__, int every_th__)
{
    std::vector<Band_request> req(crystal__.size());
    stacked::Open_band_solver solver(backend__);
    size_t num_added{0};
    size_t num_finished{0};
    for (int step = 0; num_finished < req.size(); step++) {
        /* somebody must be there, or nothing happens */
        while (num_added < req.size() && (solver.empty() || step >= static_cast<int>(num_added) * every_th__)) {
            auto& r           = req[num_added];
            r.crystal         = &bands__[num_added++];
            r.tolerance       = 1e-9;
            r.empty_tolerance = 1e-6;
            r.num_steps       = 40;
            solver.add(r, false);
        }
        num_finished += solver.step(std::numeric_limits<size_t>::max()).size();
    }
    std::vector<std::vector<double>> e;
    error__.clear();
    for (size_t i = 0; i < req.size(); i++) {
        e.push_back(crystal__[i]->band_energies());
        error__.push_back(req[i].error);
    }
    return e;
}

/// Little memory, linearly dependent functions, NaNs, a very small basis.
static void
test_hard_cases(std::vector<std::string> const& fname__, json const& change__, Backend& backend__)
{
    Test_backend backend(backend__);
    double exact = backend.name() == "cpu" ? 0 : 1e-10;

    std::vector<std::unique_ptr<Crystal>> crystals;
    std::vector<Crystal*> ptr;
    std::vector<std::unique_ptr<Hamiltonian0<double>>> H0;
    std::vector<Crystal_bands> bands;
    std::vector<Band_request> init;
    size_t max_bytes{0};
    for (auto& f : fname__) {
        crystals.push_back(std::make_unique<Crystal>(f, change__));
        auto& c = *crystals.back();
        c.initial_potential();
        H0.push_back(std::make_unique<Hamiltonian0<double>>(c.dft->potential()));
        ptr.push_back(&c);
        max_bytes = std::max(max_bytes, Crystal_bands::device_bytes(*c.ctx, *c.kset));
    }
    bands.reserve(crystals.size());
    for (size_t i = 0; i < crystals.size(); i++) {
        bands.emplace_back(backend, *crystals[i]->ctx, *crystals[i]->kset);
        bands[i].set_potential(*H0[i]);
        init.emplace_back();
        init[i].crystal = &bands[i];
    }
    stacked::initialize_subspace(backend, init);
    std::vector<std::vector<complex_t>> start;
    for (auto& b : bands) {
        start.emplace_back(b.impl().psi.size());
        b.impl().psi.download(start.back().data());
    }
    auto reset = [&]() {
        for (size_t i = 0; i < bands.size(); i++) {
            bands[i].impl().psi.upload(start[i].data());
            bands[i].impl().invalidate_projections();
        }
    };
    std::vector<std::string> error;
    reset();
    size_t persistent = backend.stats().bytes_allocated;
    backend.reset_stats();
    auto e0     = solve_all(ptr, bands, backend, error);
    size_t peak = backend.stats().bytes_peak;
    std::printf("device memory: %.1f MB for wave-functions, %.1f MB at most\n", persistent / 1048576.0,
                peak / 1048576.0);
    size_t estimate{0};
    for (auto c : ptr) {
        estimate += Crystal_bands::device_bytes(*c->ctx, *c->kset);
    }
    std::printf("device_bytes() of all crystals: %.1f MB\n", estimate / 1048576.0);
    report("memory stays below the estimate", peak <= estimate ? 0 : 1, 0);

    /* bands which are locked early keep their place even if a lower one is found later: the order can depend on the
     * starting functions */
    auto sorted = [&](size_t i, std::vector<double> e) {
        size_t n = crystals[i]->ctx->num_bands();
        for (size_t j = 0; j + n <= e.size(); j += n) {
            std::sort(e.begin() + j, e.begin() + j + n);
        }
        return e;
    };
    auto compare = [&](std::string const& label, std::vector<std::vector<double>> const& e, size_t skip, double tol) {
        double d{0};
        for (size_t i = 0; i < e.size(); i++) {
            if (i != skip) {
                d = std::max(d, max_diff(sorted(i, e0[i]), sorted(i, e[i])));
                if (!error[i].empty()) {
                    std::printf("  error: %s\n", error[i].c_str());
                    d = 1e100;
                }
            }
        }
        report(label, d, tol);
    };
    const size_t none = std::numeric_limits<size_t>::max();

    for (double x : {0.5, 0.15}) {
        reset();
        backend.limit = persistent + static_cast<size_t>((peak - persistent) * x);
        auto e        = solve_all(ptr, bands, backend, error);
        bool memory   = std::any_of(error.begin(), error.end(),
                                    [](std::string const& s) { return s.find("memory") != std::string::npos; });
        if (memory) {
            std::printf("  one k-point does not fit into %.0f%% of the memory\n", x * 100);
        } else {
            compare("energies with " + std::to_string(static_cast<int>(x * 100)) + "% of memory", e, none, exact);
            reset();
            e = solve_all_open(ptr, bands, backend, error, 2);
            compare("the same, crystals enter one after another", e, none, exact);
        }
    }
    backend.limit = std::numeric_limits<size_t>::max();
    for (int i : {1, 3}) {
        reset();
        compare("a crystal enters every " + std::to_string(i) + " steps", solve_all_open(ptr, bands, backend, error, i),
                none, exact);
    }

    /* first crystal: zero and equal functions, nearly equal functions */
    {
        reset();
        auto x   = start[0];
        auto& c  = bands[0].impl();
        int m    = c.problem_size(0).m;
        size_t n = c.num_bands;
        for (int i = 0; i < m; i++) {
            x[i + m * 0]       = 0;
            x[i + m * (n - 1)] = x[i + m * 1];
            x[i + m * (n - 2)] = x[i + m * 2] + 1e-9 * x[i + m * (n - 2)];
        }
        c.psi.upload(x.data());
        auto e = solve_all(ptr, bands, backend, error);
        compare("dependent starting functions in the first crystal", e, none, 1e-6);
        compare("the other crystals", e, 0, exact);
    }
    /* first crystal: NaN in wave-functions, then in the potential */
    for (int i : {0, 1}) {
        reset();
        double nan = std::numeric_limits<double>::quiet_NaN();
        auto& c    = bands[0].impl();
        if (i == 0) {
            auto x = start[0];
            x[5]   = nan;
            c.psi.upload(x.data());
        } else {
            std::vector<double> v(c.potential.size());
            c.potential.download(v.data());
            v[10] = nan;
            c.potential.upload(v.data());
        }
        auto e = solve_all(ptr, bands, backend, error);
        std::printf("  error text: %s\n", error[0].c_str());
        report("NaN is reported", error[0].empty(), 0);
        compare("the other crystals", e, 0, exact);
        if (i) {
            /* the potential is still wrong */
            reset();
            e = solve_all_open(ptr, bands, backend, error, 1);
            report("NaN is reported, crystals enter one after another", error[0].empty(), 0);
            compare("the other crystals", e, 0, exact);
        }
    }
    /* recovers when the numbers are good again */
    reset();
    bands[0].set_potential(*H0[0]);
    compare("after the errors", solve_all(ptr, bands, backend, error), none, exact);
}

/// The number of plane-waves is only slightly larger than the number of bands: compare with full diagonalization.
static void
test_small_basis(std::string const& fname__, Backend& backend__)
{
    for (double cutoff : {1.6, 2.2, 2.8, 3.4}) {
        Crystal c(fname__, json{{"parameters", {{"gk_cutoff", cutoff}, {"num_bands", 8}, {"ngridk", {1, 1, 1}}}}});
        c.initial_potential();
        Hamiltonian0<double> H0(c.dft->potential());
        Crystal_bands bands(backend__, *c.ctx, *c.kset);
        bands.set_potential(H0);
        std::vector<Band_request> req(1);
        req[0].crystal   = &bands;
        req[0].tolerance = 1e-12;
        req[0].num_steps = 100;
        stacked::initialize_subspace(backend__, req);
        stacked::diagonalize(backend__, req);
        int ngk = c.kset->get<double>(0)->num_gkvec();
        std::printf("  %i plane-waves, %i bands: converged %i, H applied %li %s\n", ngk, c.ctx->num_bands(),
                    static_cast<int>(req[0].converged), static_cast<long>(req[0].num_h_applied), req[0].error.c_str());
        if (ngk < c.ctx->num_bands()) {
            report("too small basis is reported", req[0].error.empty(), 0);
            continue;
        }
        std::vector<complex_t> one(ngk * ngk), h(ngk * ngk), o(ngk * ngk);
        for (int i = 0; i < ngk; i++) {
            one[i + ngk * i] = 1;
        }
        stacked::apply_h_s(bands, 0, 0, ngk, one.data(), h.data(), o.data());
        la::dmatrix<complex_t> hm(ngk, ngk), om(ngk, ngk), z(ngk, ngk);
        std::copy(h.begin(), h.end(), &hm(0, 0));
        std::copy(o.begin(), o.end(), &om(0, 0));
        std::vector<double> e(ngk);
        la::Eigensolver_lapack solver;
        solver.solve(ngk, ngk, hm, om, e.data(), z);
        e.resize(c.ctx->num_bands());
        report("band energies, exact and iterative", max_diff(e, c.band_energies()), 1e-8);
    }
}

/// Large stacks of random size and order: every number must be the same as for the crystal alone.
/** Several slightly different copies of each input are used. Crystals leave the device and come back to other addresses,
 *  the memory of the solver is sometimes too small for all of them. */
static void
test_stress(std::vector<std::string> const& fname__, json const& change__, Backend& backend__, int num_copies__,
            double max_seconds__, int seed__)
{
    struct Answer
    {
        std::vector<std::vector<double>> energies;
        std::vector<complex_t> psi;
        std::vector<double> rho;
        std::vector<complex_t> becp;
    };
    struct Member
    {
        std::unique_ptr<Crystal> c;
        std::unique_ptr<Hamiltonian0<double>> H0;
        std::unique_ptr<Crystal_bands> bands;
        Answer alone;
    };
    std::mt19937 rnd(seed__);
    std::vector<Member> list;
    for (int i = 0; i < num_copies__; i++) {
        for (auto& f : fname__) {
            auto change = change__;
            auto dict   = read_json_from_file(f);
            /* another cell for each copy: numbers of plane-waves are different */
            change["unit_cell"]["lattice_vectors_scale"] =
                    dict["unit_cell"].value("lattice_vectors_scale", 1.0) * (1 + 0.002 * i);
            Member m;
            m.c = std::make_unique<Crystal>(f, change);
            m.c->initial_potential();
            m.H0    = std::make_unique<Hamiltonian0<double>>(m.c->dft->potential());
            m.bands = std::make_unique<Crystal_bands>(*m.c->ctx, *m.c->kset);
            list.push_back(std::move(m));
        }
    }

    /* three solutions one after another like in a self-consistent loop, then the density */
    auto solve = [&](std::vector<int> const& set, size_t max_work, std::vector<Answer>& answer) {
        answer.assign(set.size(), Answer());
        std::vector<Band_request> req(set.size());
        std::vector<Density_request> rho(set.size());
        for (size_t i = 0; i < set.size(); i++) {
            auto& m = list[set[i]];
            m.c->occupy_all_bands();
            m.bands->release_device();
            m.bands->prepare_geometry();
            m.bands->prepare_potential(*m.H0);
            m.bands->to_device(backend__);
            req[i].crystal = m.bands.get();
            rho[i].crystal = m.bands.get();
            rho[i].density = &m.c->dft->density();
            rho[i].split   = true;
        }
        std::string error;
        auto check = [&](auto const& r) {
            for (size_t i = 0; i < r.size(); i++) {
                if (!r[i].error.empty()) {
                    error = list[set[i]].c->label + ": " + r[i].error;
                    std::printf("  %s\n", error.c_str());
                }
            }
        };
        stacked::initialize_subspace(backend__, req, max_work);
        check(req);
        for (double tol : {1e-2, 1e-5, 1e-8}) {
            for (size_t i = 0; i < set.size(); i++) {
                req[i].tolerance       = tol;
                req[i].empty_tolerance = tol;
                req[i].num_steps       = 6 + set[i] % 5;
            }
            stacked::diagonalize(backend__, req, max_work);
            check(req);
            for (size_t i = 0; i < set.size(); i++) {
                answer[i].energies.push_back(list[set[i]].c->band_energies());
            }
        }
        stacked::generate_valence(backend__, rho);
        check(rho);
        for (size_t i = 0; i < set.size(); i++) {
            auto& c = list[set[i]].bands->impl();
            answer[i].psi.resize(c.psi.size());
            c.psi.download(answer[i].psi.data());
            answer[i].rho  = c.rho_host;
            answer[i].becp = c.becp_host;
        }
        return error.empty();
    };
    auto same = [](auto const& a, auto const& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
    };

    std::vector<Answer> answer;
    int num_problems{0};
    int num_bad{0};
    for (int i = 0; i < static_cast<int>(list.size()); i++) {
        num_bad += !solve({i}, 0, answer);
        list[i].alone = answer[0];
        /* the next ones find other addresses */
        if (rnd() % 2) {
            list[i].bands->release_device();
        }
        num_problems += list[i].c->kset->num_kpoints() * list[i].c->ctx->num_spinors();
    }
    std::printf("%zu crystals, %i band problems\n", list.size(), num_problems);
    report("each crystal alone", num_bad, 0);

    double const start = now();
    int num_stacks{0};
    int64_t num_solved{0};
    int num_different{0};
    while (now() - start < max_seconds__) {
        std::vector<int> set(list.size());
        std::iota(set.begin(), set.end(), 0);
        std::shuffle(set.begin(), set.end(), rnd);
        /* large groups more often than small ones */
        set.resize(rnd() % 3 ? set.size() : 1 + rnd() % set.size());
        for (auto& m : list) {
            if (rnd() % 3 == 0) {
                m.bands->release_device();
            }
        }
        size_t max_work{0};
        if (rnd() % 3 == 0) {
            size_t total{0};
            size_t largest{0};
            for (int i : set) {
                auto m  = Crystal_bands::device_memory(*list[i].c->ctx, *list[i].c->kset);
                largest = std::max(largest, m.largest_work);
                total += m.work;
            }
            max_work = std::max(2 * largest + (size_t(8) << 20), total / (2 + rnd() % 6));
        }
        num_bad += !solve(set, max_work, answer);
        for (size_t i = 0; i < set.size(); i++) {
            auto& a = list[set[i]].alone;
            bool ok = same(a.psi, answer[i].psi) && same(a.rho, answer[i].rho) && same(a.becp, answer[i].becp);
            for (size_t j = 0; j < a.energies.size(); j++) {
                ok = ok && same(a.energies[j], answer[i].energies[j]);
            }
            if (!ok) {
                num_different++;
                std::printf("  stack %i of %zu crystals: %s (%i) is different, energies %.2e\n", num_stacks, set.size(),
                            list[set[i]].c->label.c_str(), set[i],
                            max_diff(a.energies.back(), answer[i].energies.back()));
            }
            num_solved++;
        }
        num_stacks++;
    }
    std::printf("  %i stacks, %li crystals\n", num_stacks, static_cast<long>(num_solved));
    report("number of errors", num_bad, 0);
    report("number of different answers", num_different, 0);
    auto st = backend__.stats();
    std::printf("  eigen-solver: %li bad matrices, %li repeated, %li failed again, %li solved on the host %s\n",
                static_cast<long>(st.num_eig_bad_input), static_cast<long>(st.num_eig_repeated),
                static_cast<long>(st.num_eig_failed), static_cast<long>(st.num_eig_host),
                st.first_eig_repeated.c_str());
}

/// Print what a crystal stores on the device, check it against real allocations and tell how many crystals fit.
static void
test_memory(std::string const& fname__, json const& change__, Backend& backend__, double device_gb__)
{
    Crystal c(fname__, change__);
    c.initial_potential();
    Hamiltonian0<double> H0(c.dft->potential());
    auto m = Crystal_bands::device_memory(*c.ctx, *c.kset);

    size_t np{0};
    size_t ngk{0};
    size_t start = backend__.stats().bytes_allocated;
    {
        Crystal_bands bands(backend__, *c.ctx, *c.kset);
        bands.set_potential(H0);
        for (int ik = 0; ik < c.kset->num_kpoints(); ik++) {
            np += bands.impl().projectors_size(ik) * sizeof(complex_t);
            ngk += bands.impl().k[ik].ngk;
        }
        size_t stored = backend__.stats().bytes_allocated - start;
        backend__.reset_stats();
        std::vector<Band_request> req(1);
        req[0].crystal   = &bands;
        req[0].tolerance = 1e-6;
        req[0].num_steps = 3;
        stacked::initialize_subspace(backend__, req);
        size_t moved = backend__.stats().bytes_to_device;
        stacked::diagonalize(backend__, req);
        moved       = backend__.stats().bytes_to_device - moved;
        size_t work = backend__.stats().bytes_peak - start - stored;

        auto mb = [](size_t x) { return x / 1048576.0; };
        std::printf("%i atoms, %i k-points, %i bands, %zu plane-waves, %i projectors made from %i functions\n",
                    c.ctx->unit_cell().num_atoms(), c.kset->num_kpoints(), c.ctx->num_bands(),
                    ngk / c.kset->num_kpoints(), bands.impl().num_projectors(), bands.impl().num_beta_type);
        std::printf("  MB: wave-functions %.1f, for projectors %.1f (complete projectors would be %.1f), other %.1f\n",
                    mb(m.wave_functions), mb(m.projectors), mb(np), mb(m.other));
        std::printf("  MB: stored %.1f, measured %.1f; work space %.1f, measured %.1f, for one k-point %.1f\n",
                    mb(m.stored()), mb(stored), mb(m.work), mb(work), mb(m.largest_work));
        std::printf("  MB sent to the device in one call of the band solver: %.2f\n", mb(moved));
        report("stored memory stays below the estimate", stored > m.stored(), 0);
        report("work space stays below the estimate", work > m.work, 0);
    }
    if (device_gb__ > 0) {
        /* the same rule as in the stream */
        size_t limit = static_cast<size_t>(device_gb__ * 1e9);
        size_t n{0};
        while (m.stored() * (n + 1) + stacked::shared_work_bytes(limit, m.work * (n + 1), m.largest_work) <= limit) {
            n++;
        }
        size_t full = m.stored() - m.projectors + np + m.work;
        std::printf("  %zu crystals fit into %.1f GB, %zu if each has complete projectors and its own work space\n", n,
                    device_gb__, limit / full);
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
                   {"hard_cases", "little memory, dependent functions, NaNs, very small basis"},
                   {"memory=", "{double} print memory of each crystal and how many of them fit into so many GB"},
                   {"stress=", "{double} seconds of large random stacks, compared bit by bit with each crystal alone"},
                   {"copies=", "{int} number of different copies of each input in the stress test"},
                   {"seed=", "{int} random numbers of the stress test"},
                   {"skip_normal", "do not run the normal code in self-consistent loops"}});
    auto input  = split(args.value<std::string>("input"), ',');
    auto change = json::parse(args.value<std::string>("change", "{}"));

    sirius::initialize(1);
    {
        auto backend_ptr = stacked::make_backend(args.value<std::string>("backend", "cpu"));
        auto backend     = std::make_unique<Test_backend>(*backend_ptr);
        if (args.exist("memory")) {
            for (auto& f : input) {
                test_memory(f, change, *backend, args.value<double>("memory"));
            }
        } else if (args.exist("stress")) {
            test_stress(input, change, *backend, args.value<int>("copies", 8), args.value<double>("stress"),
                        args.value<int>("seed", 1));
        } else if (args.exist("hard_cases")) {
            test_hard_cases(input, change, *backend);
            test_small_basis(input[0], *backend);
        } else if (args.exist("scf")) {
            test_scf(input, change, *backend, args.exist("skip_normal"));
        } else {
            for (auto& f : input) {
                test_bands(f, change, *backend, args.value<double>("tol", 1e-12));
            }
        }
        backend->print_time();
        report("device memory is returned", backend->stats().bytes_allocated, 0);
    }
    sirius::finalize(1);
    std::printf("%s\n", num_failed ? "FAILED" : "PASSED");
    return num_failed ? 1 : 0;
}
