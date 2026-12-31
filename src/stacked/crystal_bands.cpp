/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file crystal_bands.cpp
 *
 *  \brief Device data of one crystal.
 */

#include <sys/mman.h>
#include <unistd.h>
#include "context/simulation_context.hpp"
#include "hamiltonian/hamiltonian.hpp"
#include "hamiltonian/local_operator.hpp"
#include "hamiltonian/non_local_operator.hpp"
#include "potential/potential.hpp"
#include "beta_projectors/beta_projectors.hpp"
#include "function3d/smooth_periodic_function.hpp"
#include "stacked/crystal_bands_impl.hpp"

namespace sirius::stacked {

namespace {

/* small blocks waste time in calls, large ones in multiplication by zeros */
const int min_block_size{64};

int
num_beta_projectors(Simulation_context const& ctx__)
{
    int n{0};
    for (int ia = 0; ia < ctx__.unit_cell().num_atoms(); ia++) {
        n += ctx__.unit_cell().atom(ia).mt_basis_size();
    }
    return n;
}

int
num_hubbard_projectors(Simulation_context const& ctx__)
{
    return ctx__.hubbard_correction() ? ctx__.unit_cell().num_hubbard_wf().first : 0;
}

int
num_type_projectors(Simulation_context const& ctx__)
{
    int n{0};
    for (int iat = 0; iat < ctx__.unit_cell().num_atom_types(); iat++) {
        n += ctx__.unit_cell().atom_type(iat).mt_basis_size();
    }
    return n;
}

} // namespace

std::string
Crystal_bands::unsupported(Simulation_context const& ctx__)
{
    if (ctx__.full_potential()) {
        return "full-potential methods are not supported";
    }
    if (ctx__.meta_gga()) {
        return "meta-GGA functionals are not supported";
    }
    if (ctx__.cfg().iterative_solver().type() != "davidson") {
        return "iterative_solver.type = \"" + ctx__.cfg().iterative_solver().type() +
               "\" is not supported, only \"davidson\" is";
    }
    if (ctx__.gamma_point()) {
        return "real wave-functions are not supported, set parameters.gamma_point = false";
    }
    if (ctx__.hubbard_correction() && ctx__.num_mag_dims() == 3) {
        return "Hubbard correction is not supported for non-collinear magnetism";
    }
    if (ctx__.comm().size() > 1) {
        return "the context of a crystal must be created with one MPI rank";
    }
    if (ctx__.processing_unit() != device_t::CPU) {
        return "the context of a crystal must be created with control.processing_unit = \"cpu\"";
    }
    return "";
}

Device_memory
Crystal_bands::device_memory(Simulation_context const& ctx__, K_point_set const& kset__)
{
    auto& uc  = ctx__.unit_cell();
    size_t nr = ctx__.fft_coarse_grid().num_points();
    size_t nh = num_hubbard_projectors(ctx__);
    size_t np = num_beta_projectors(ctx__) + nh;
    size_t ns = ctx__.num_spins();
    size_t nt = num_type_projectors(ctx__);
    size_t na{0};
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        na += (uc.atom(ia).mt_basis_size() > 0);
    }
    int nsc = (ctx__.num_mag_dims() == 3) ? 2 : 1;

    Device_memory r;
    /* potential and density */
    r.other = 2 * nr * (ctx__.num_mag_dims() + 1) * sizeof(double);
    /* D and Q; at most dense */
    r.other += 2 * np * (min_block_size + 32) * ns * ns * sizeof(complex_t);
    /* rounding of sizes by the backend */
    r.other += size_t(1) << 14;
    /* small exchange buffers of the solver */
    r.work = (size_t(1) << 22) + 5 * kset__.num_kpoints() * ctx__.num_bands() * ns * sizeof(complex_t);
    for (int ik = 0; ik < kset__.num_kpoints(); ik++) {
        size_t ngk = kset__.get<double>(ik)->num_gkvec();
        r.other += ngk * (sizeof(int) + sizeof(double) * (1 + 2 * ns)) + nh * nh * ns * sizeof(complex_t);
        r.wave_functions += (ngk + np) * ctx__.num_bands() * ns * sizeof(complex_t);
        r.projectors += ngk * (nt + na + nh) * sizeof(complex_t);
        size_t work =
                solver_work_bytes(ctx__, {static_cast<int>(ngk) * nsc, static_cast<int>(np) * nsc, ctx__.num_bands()});
        r.work += work;
        r.largest_work = std::max(r.largest_work, work);
    }
    return r;
}

size_t
Crystal_bands::device_bytes(Simulation_context const& ctx__, K_point_set const& kset__)
{
    auto r = device_memory(ctx__, kset__);
    return r.stored() + r.work;
}

Crystal_bands::Impl::Impl(Simulation_context& ctx__, K_point_set& kset__)
    : ctx{ctx__}
    , kset{kset__}
{
    auto s = unsupported(ctx__);
    if (!s.empty()) {
        throw std::runtime_error("stacked engine: " + s);
    }
    num_bands      = ctx.num_bands();
    num_sc         = (ctx.num_mag_dims() == 3) ? 2 : 1;
    num_spin_steps = ctx.num_spinors();
    num_beta       = num_beta_projectors(ctx);
    num_hub        = num_hubbard_projectors(ctx);
    num_beta_type  = num_type_projectors(ctx);
    has_q          = ctx.unit_cell().augment();

    auto const& itso = ctx.cfg().iterative_solver();

    settings.num_starting_orbitals = itso.init_subspace() == "lcao" ? ctx.unit_cell().num_ps_atomic_wf().first : 0;
    settings.num_spins             = ctx.num_spins();
    settings.min_num_res           = itso.min_num_res();
    settings.early_restart         = itso.early_restart();
    settings.residual_tolerance    = itso.residual_tolerance();
    settings.max_occupancy         = ctx.max_occupancy();
    settings.min_occupancy         = ctx.min_occupancy() * ctx.max_occupancy();
    settings.converge_by_energy    = itso.converge_by_energy();
    settings.extra_ortho           = itso.extra_ortho();
    settings.locking               = itso.locking();

    for (int x : {0, 1, 2}) {
        box[x] = ctx.fft_coarse_grid()[x];
    }

    size_t num_gk{0};
    size_t num_psi{0};
    size_t num_becp{0};
    k.resize(kset.num_kpoints());
    for (int ik = 0; ik < kset.num_kpoints(); ik++) {
        k[ik].kp          = kset.get<double>(ik);
        k[ik].ngk         = k[ik].kp->num_gkvec();
        k[ik].gk_offset   = num_gk;
        k[ik].psi_offset  = num_psi;
        k[ik].becp_offset = num_becp;
        auto size         = problem_size(ik);
        num_gk += k[ik].ngk;
        num_psi += static_cast<size_t>(size.m) * size.nb * num_spin_steps;
        num_becp += static_cast<size_t>(size.np) * size.nb * num_spin_steps;
    }
    this->prepare_geometry();
}

void
Crystal_bands::Impl::allocate(Backend& backend__)
{
    /* release_device() is right also if one of the next lines throws */
    backend = &backend__;

    size_t num_gk{0};
    size_t num_psi{0};
    size_t num_becp{0};
    for (int ik = 0; ik < static_cast<int>(k.size()); ik++) {
        num_gk += k[ik].ngk;
        num_psi  = psi_offset(ik, num_spin_steps);
        num_becp = becp_offset(ik, num_spin_steps);
    }
    beta_type = Device_array<complex_t>(backend__, num_gk * num_beta_type);
    phase     = Device_array<complex_t>(backend__, num_gk * atom_beta.size());
    hubbard   = Device_array<complex_t>(backend__, num_gk * num_hub);
    box_index = Device_array<int>(backend__, num_gk);
    ekin      = Device_array<double>(backend__, num_gk);
    h_diag    = Device_array<double>(backend__, num_gk * ctx.num_spins());
    o_diag    = Device_array<double>(backend__, num_gk * ctx.num_spins());
    potential = Device_array<double>(backend__, num_coarse_points() * (ctx.num_mag_dims() + 1));
    psi       = Device_array<complex_t>(backend__, num_psi);
    becp      = Device_array<complex_t>(backend__, num_becp);
}

void
Crystal_bands::Impl::release_device()
{
    beta_type.reset();
    phase.reset();
    hubbard.reset();
    box_index.reset();
    ekin.reset();
    h_diag.reset();
    o_diag.reset();
    potential.reset();
    coupling.reset();
    psi.reset();
    becp.reset();
    backend            = nullptr;
    has_potential      = false;
    has_wave_functions = false;
}

void
Crystal_bands::Impl::upload()
{
    if (!backend) {
        throw std::runtime_error("stacked engine: the crystal is not on the device");
    }
    if (new_geometry) {
        box_index.upload(box_index_host.data());
        ekin.upload(ekin_host.data());
        for (auto& kd : k) {
            if (num_beta_type) {
                auto beta = kd.kp->beta_projectors().pw_coeffs_t(0);
                backend->copy_to_device(beta_type.data() + kd.gk_offset * num_beta_type, &beta(0, 0),
                                        static_cast<size_t>(kd.ngk) * num_beta_type * sizeof(complex_t));
            }
        }
        phase.upload(phase_host.data());
        hubbard.upload(hubbard_host.data());
        new_geometry = false;
    }
    if (new_potential) {
        potential.upload(potential_host.data());
        /* zero blocks are not stored, so the size can change */
        if (coupling.size() != coupling_host.size()) {
            coupling.reset();
            coupling = Device_array<complex_t>(*backend, coupling_host.size());
        }
        coupling.upload(coupling_host.data());
        h_diag.upload(h_diag_host.data());
        o_diag.upload(o_diag_host.data());
        has_potential = true;
        new_potential = false;
    }
    if (new_wave_functions) {
        psi.upload(psi_host.data());
        psi_host.clear();
        psi_host.shrink_to_fit();
        invalidate_projections();
        has_wave_functions = true;
        new_wave_functions = false;
    }
}

void
Crystal_bands::Impl::projector_jobs(int ik__, complex_t* dst__, std::vector<Projector_job>& beta__,
                                    std::vector<Copy_job>& hubbard__) const
{
    auto& kd = k[ik__];
    if (num_beta) {
        Projector_job j;
        j.m         = kd.ngk;
        j.src       = beta_type.data() + kd.gk_offset * num_beta_type;
        j.phase     = phase.data() + kd.gk_offset * atom_beta.size();
        j.col       = beta_col;
        j.phase_col = phase_col;
        j.dst       = dst__;
        beta__.push_back(j);
    }
    if (num_hub) {
        Copy_job j;
        j.m      = kd.ngk;
        j.src    = hubbard.data() + kd.gk_offset * num_hub;
        j.ld_src = kd.ngk;
        j.col.resize(num_hub);
        std::iota(j.col.begin(), j.col.end(), 0);
        j.dst    = dst__ + static_cast<size_t>(kd.ngk) * num_beta;
        j.ld_dst = kd.ngk;
        hubbard__.push_back(j);
    }
}

Device_array<complex_t>
make_projectors(Crystal_bands::Impl const& crystal__, int ik__)
{
    auto& b = *crystal__.backend;
    Device_array<complex_t> p(b, crystal__.projectors_size(ik__));
    std::vector<Projector_job> beta;
    std::vector<Copy_job> hubbard;
    crystal__.projector_jobs(ik__, p.data(), beta, hubbard);
    b.make_projectors(beta);
    b.copy(hubbard);
    return p;
}

Local_job
Crystal_bands::Impl::local_job(int ik__, int ispn__) const
{
    Local_job j;
    j.box       = box;
    j.ngk       = k[ik__].ngk;
    j.nspin     = num_sc;
    j.box_index = box_index.data() + k[ik__].gk_offset;
    j.ekin      = ekin.data() + k[ik__].gk_offset;
    if (num_sc == 1) {
        j.v[0] = potential.data() + num_coarse_points() * ispn__;
    } else {
        for (int i = 0; i < 4; i++) {
            j.v[i] = potential.data() + num_coarse_points() * i;
        }
    }
    return j;
}

void
Crystal_bands::Impl::prepare_geometry()
{
    auto& idx = box_index_host;
    auto& e   = ekin_host;
    idx.clear();
    e.clear();

    atom_beta.clear();
    beta_col.clear();
    phase_col.clear();
    auto& uc = ctx.unit_cell();
    std::vector<int> type_offset(uc.num_atom_types() + 1, 0);
    for (int iat = 0; iat < uc.num_atom_types(); iat++) {
        type_offset[iat + 1] = type_offset[iat] + uc.atom_type(iat).mt_basis_size();
    }
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        int nbf = uc.atom(ia).mt_basis_size();
        if (nbf) {
            atom_beta.push_back({ia, static_cast<int>(beta_col.size()), nbf});
        }
        for (int xi = 0; xi < nbf; xi++) {
            beta_col.push_back(type_offset[uc.atom(ia).type().id()] + xi);
            phase_col.push_back(static_cast<int>(atom_beta.size()) - 1);
        }
    }
    phase_host.clear();
    hubbard_host.clear();

    for (auto& kd : k) {
        auto& gk = kd.kp->gkvec();
        if (gk.count() != kd.ngk) {
            throw std::runtime_error("stacked engine: the number of G+k vectors has changed");
        }
        for (int ig = 0; ig < kd.ngk; ig++) {
            auto igloc = gvec_index_t::local(ig);
            auto G     = gk.gvec(igloc);
            idx.push_back(ctx.fft_coarse_grid().index_by_freq(G[0], G[1], G[2]));
            e.push_back(0.5 * gk.gkvec_cart(igloc).length2());
        }
        /* the same numbers as in beta_projectors_generate_cpu() */
        for (auto& a : atom_beta) {
            complex_t phase_k = std::exp(complex_t(0.0, twopi * dot(gk.vk(), uc.atom(a[0]).position())));
            for (int ig = 0; ig < kd.ngk; ig++) {
                phase_host.push_back(
                        std::conj(ctx.gvec_phase_factor(gk.gvec(gvec_index_t::local(ig)), a[0]) * phase_k));
            }
        }
        for (int i = 0; i < num_hub; i++) {
            auto src = kd.kp->hubbard_wave_functions_S().at(memory_t::host, 0, wf::spin_index(0), wf::band_index(i));
            hubbard_host.insert(hubbard_host.end(), src, src + kd.ngk);
        }
    }
    new_geometry = true;

    beta_block.clear();
    for (auto& a : atom_beta) {
        if (beta_block.empty() || beta_block.back().second >= min_block_size) {
            beta_block.push_back({a[1], 0});
        }
        beta_block.back().second += a[2];
    }
    invalidate_projections();
    /* the preconditioner depends on it */
    has_potential = false;
}

void
Crystal_bands::Impl::prepare_potential(Hamiltonian0<double> const& H0__)
{
    auto& uc = ctx.unit_cell();

    /* local potential */
    size_t nr = num_coarse_points();
    auto& v   = potential_host;
    v.resize(nr * (ctx.num_mag_dims() + 1));
    for (int j = 0; j < ctx.num_mag_dims() + 1; j++) {
        auto& f = H0__.local_op().veff(j);
        #pragma omp parallel for schedule(static)
        for (size_t ir = 0; ir < nr; ir++) {
            v[ir + nr * j] = f.value(static_cast<int>(ir));
        }
    }

    /* coupling matrices */
    auto& c = coupling_host;
    c.clear();
    auto add = [&](int size__) {
        size_t offset = c.size();
        c.resize(offset + static_cast<size_t>(size__) * size__, complex_t(0, 0));
        return offset;
    };
    auto is_zero = [&](size_t offset__) {
        return std::all_of(c.begin() + offset__, c.end(), [](complex_t z) { return z == complex_t(0, 0); });
    };
    int num_ops = (ctx.num_mag_dims() == 3) ? 4 : ctx.num_spins();
    /* position of spin blocks: H = ((0, 2), (3, 1)) */
    const std::array<int, 4> spin_row{0, 1, 0, 1};
    const std::array<int, 4> spin_col{0, 1, 1, 0};
    std::array<std::vector<Block>, 4> beta_blocks;
    auto fill = [&](int iop, int begin, int size, auto const& op) -> long {
        if (iop >= 2 && op.is_diag()) {
            return -1;
        }
        long offset = add(size);
        for (auto& a : atom_beta) {
            int o = a[1] - begin;
            if (o >= 0 && o < size) {
                for (int xi2 = 0; xi2 < a[2]; xi2++) {
                    for (int xi1 = 0; xi1 < a[2]; xi1++) {
                        c[offset + o + xi1 + static_cast<size_t>(size) * (o + xi2)] =
                                op.template value<complex_t>(xi1, xi2, iop, a[0]);
                    }
                }
            }
        }
        if (is_zero(offset)) {
            c.resize(offset);
            return -1;
        }
        return offset;
    };
    for (int iop = 0; iop < num_ops; iop++) {
        for (auto& b : beta_block) {
            Block bo;
            bo.row = b.first;
            bo.col = b.first;
            if (num_ops == 4) {
                bo.row += num_projectors() * spin_row[iop];
                bo.col += num_projectors() * spin_col[iop];
            }
            bo.n        = b.second;
            bo.d_offset = fill(iop, b.first, b.second, H0__.D());
            bo.q_offset = has_q ? fill(iop, b.first, b.second, H0__.Q()) : -1;
            beta_blocks[iop].push_back(bo);
        }
    }
    std::vector<std::array<long, 2>> u_offset(k.size(), {-1, -1});
    if (num_hub) {
        for (size_t ik = 0; ik < k.size(); ik++) {
            U_operator<double> u(ctx, H0__.potential().hubbard_potential(), k[ik].kp->vk());
            for (int ispn = 0; ispn < num_spin_steps; ispn++) {
                u_offset[ik][ispn] = add(num_hub);
                for (int i = 0; i < num_hub; i++) {
                    for (int j = 0; j < num_hub; j++) {
                        c[u_offset[ik][ispn] + j + static_cast<size_t>(num_hub) * i] = u(j, i, ispn);
                    }
                }
            }
        }
    }
    for (size_t ik = 0; ik < k.size(); ik++) {
        for (int ispn = 0; ispn < num_spin_steps; ispn++) {
            auto& p1 = k[ik].pass1[ispn];
            auto& p2 = k[ik].pass2[ispn];
            p1.clear();
            p2.clear();
            for (int iop = 0; iop < num_ops; iop++) {
                if (num_ops == 4 || iop == ispn) {
                    for (auto& b : beta_blocks[iop]) {
                        (iop < 2 ? p1 : p2).push_back(b);
                    }
                }
            }
            if (num_hub) {
                p1.push_back({num_beta, num_beta, num_hub, u_offset[ik][ispn], -1});
            }
        }
    }

    /* diagonal of H and S for the preconditioner; phase factors of atoms cancel, so atoms of a type are summed first */
    auto& hd = h_diag_host;
    auto& od = o_diag_host;
    hd.resize(ekin_host.size() * ctx.num_spins());
    od.resize(ekin_host.size() * ctx.num_spins());
    /* for each type of atoms: first projector and the matrices for the spins */
    struct Type_op
    {
        int offset;
        int nbf;
        bool is_real{true};
        std::array<std::vector<complex_t>, 2> d;
        std::array<std::vector<complex_t>, 2> q;
    };
    std::vector<Type_op> type_op;
    for (int iat = 0, offs = 0; iat < uc.num_atom_types(); iat++) {
        auto& type = uc.atom_type(iat);
        Type_op t;
        t.offset = offs;
        t.nbf    = type.mt_basis_size();
        offs += t.nbf;
        if (!t.nbf || !type.num_atoms()) {
            continue;
        }
        auto sum = [&](auto const& op, int ispn) {
            std::vector<complex_t> result;
            for (int xi2 = 0; xi2 < t.nbf; xi2++) {
                for (int xi1 = 0; xi1 < t.nbf; xi1++) {
                    complex_t z{0, 0};
                    for (int i = 0; i < type.num_atoms(); i++) {
                        z += op.template value<complex_t>(xi1, xi2, ispn, type.atom_id(i));
                    }
                    t.is_real = t.is_real && z.imag() == 0;
                    result.push_back(z);
                }
            }
            return result;
        };
        for (int ispn = 0; ispn < ctx.num_spins(); ispn++) {
            t.d[ispn] = sum(H0__.D(), ispn);
            if (type.augment()) {
                t.q[ispn] = sum(H0__.Q(), ispn);
            }
        }
        type_op.push_back(std::move(t));
    }
    /* blocks of G-vectors for all k-points: matrix products of this size are for one thread */
    int const block_size{512};
    std::vector<std::pair<int, int>> blocks;
    for (int ik = 0; ik < static_cast<int>(k.size()); ik++) {
        for (int ig = 0; ig < k[ik].ngk; ig += block_size) {
            blocks.push_back({ik, ig});
        }
    }
    #pragma omp parallel
    {
        std::vector<complex_t> tmp;
        std::vector<double> re;
        #pragma omp for schedule(dynamic, 1)
        for (size_t ib = 0; ib < blocks.size(); ib++) {
            auto& kd      = k[blocks[ib].first];
            auto& gk      = kd.kp->gkvec();
            int const ig0 = blocks[ib].second;
            int const n   = std::min(block_size, kd.ngk - ig0);
            matrix<complex_t> beta;
            if (!type_op.empty()) {
                /* there is no array if no atom has projectors */
                beta = kd.kp->beta_projectors().pw_coeffs_t(0);
            }
            for (int ispn = 0; ispn < ctx.num_spins(); ispn++) {
                size_t const offs = kd.gk_offset * ctx.num_spins() + static_cast<size_t>(kd.ngk) * ispn + ig0;
                for (int ig = 0; ig < n; ig++) {
                    hd[offs + ig] = 0.5 * gk.gkvec_cart(gvec_index_t::local(ig0 + ig)).length2() +
                                    H0__.local_op().v0(ispn);
                    od[offs + ig] = 1;
                }
                for (auto const& t : type_op) {
                    auto add_op = [&](std::vector<complex_t> const& op, double* diag) {
                        tmp.resize(static_cast<size_t>(n) * t.nbf);
                        if (t.is_real) {
                            /* rows are the real and imaginary parts of the projectors */
                            re.resize(op.size());
                            std::transform(op.begin(), op.end(), re.begin(), [](complex_t z) { return z.real(); });
                            la::wrap(la::lib_t::blas)
                                    .gemm('N', 'N', 2 * n, t.nbf, t.nbf, &la::constant<double>::one(),
                                          reinterpret_cast<double const*>(&beta(ig0, t.offset)), 2 * beta.ld(),
                                          re.data(), t.nbf, &la::constant<double>::zero(),
                                          reinterpret_cast<double*>(tmp.data()), 2 * n);
                        } else {
                            la::wrap(la::lib_t::blas)
                                    .gemm('N', 'N', n, t.nbf, t.nbf, &la::constant<complex_t>::one(),
                                          &beta(ig0, t.offset), beta.ld(), op.data(), t.nbf,
                                          &la::constant<complex_t>::zero(), tmp.data(), n);
                        }
                        for (int xi = 0; xi < t.nbf; xi++) {
                            auto a = tmp.data() + static_cast<size_t>(n) * xi;
                            auto b = &beta(ig0, t.offset + xi);
                            for (int ig = 0; ig < n; ig++) {
                                diag[ig] += a[ig].real() * b[ig].real() + a[ig].imag() * b[ig].imag();
                            }
                        }
                    };
                    add_op(t.d[ispn], &hd[offs]);
                    if (!t.q[ispn].empty()) {
                        add_op(t.q[ispn], &od[offs]);
                    }
                }
            }
        }
    }
    new_potential = true;
}

void
coupling_jobs(Crystal_bands::Impl const& crystal__, int ik__, int ispn__, bool overlap__, int n__, complex_t const* b__,
              int ldb__, complex_t* c__, int ldc__, std::vector<Gemm_job>& pass1__, std::vector<Gemm_job>& pass2__)
{
    auto make_jobs = [&](std::vector<Crystal_bands::Impl::Block> const& blocks, bool first,
                         std::vector<Gemm_job>& jobs) {
        for (auto& b : blocks) {
            auto offset = overlap__ ? b.q_offset : b.d_offset;
            auto m      = (offset < 0) ? nullptr : crystal__.coupling.data() + offset;
            if (!m && !first) {
                continue;
            }
            Gemm_job j;
            j.m = b.n;
            j.n = n__;
            /* without a matrix the output is set to zero */
            j.k    = m ? b.n : 0;
            j.a    = m;
            j.lda  = b.n;
            j.b    = b__ + b.col;
            j.ldb  = ldb__;
            j.beta = first ? 0.0 : 1.0;
            j.c    = c__ + b.row;
            j.ldc  = ldc__;
            jobs.push_back(j);
        }
    };
    auto& kd = crystal__.k[ik__];
    make_jobs(kd.pass1[ispn__], true, pass1__);
    make_jobs(kd.pass2[ispn__], false, pass2__);
}

void
projection_jobs(Crystal_bands::Impl const& crystal__, int ik__, complex_t const* p__, int n__, complex_t const* phi__,
                complex_t* b__, int ldb__, std::vector<Gemm_job>& jobs__)
{
    int ngk = crystal__.k[ik__].ngk;
    for (int s = 0; s < crystal__.num_sc; s++) {
        Gemm_job j;
        j.op_a = 'C';
        j.m    = crystal__.num_projectors();
        j.n    = n__;
        j.k    = ngk;
        j.a    = p__;
        j.lda  = ngk;
        j.b    = phi__ + ngk * s;
        j.ldb  = ngk * crystal__.num_sc;
        j.c    = b__ + j.m * s;
        j.ldc  = ldb__;
        if (j.m) {
            jobs__.push_back(j);
        }
    }
}

void
expansion_jobs(Crystal_bands::Impl const& crystal__, int ik__, complex_t const* p__, int n__, complex_t const* c__,
               int ldc__, complex_t* phi__, std::vector<Gemm_job>& jobs__)
{
    int ngk = crystal__.k[ik__].ngk;
    for (int s = 0; s < crystal__.num_sc; s++) {
        Gemm_job j;
        j.m    = ngk;
        j.n    = n__;
        j.k    = crystal__.num_projectors();
        j.a    = p__;
        j.lda  = ngk;
        j.b    = c__ + j.k * s;
        j.ldb  = ldc__;
        j.beta = 1.0;
        j.c    = phi__ + ngk * s;
        j.ldc  = ngk * crystal__.num_sc;
        if (j.k) {
            jobs__.push_back(j);
        }
    }
}

void
apply_h_s(Crystal_bands& crystal__, int ik__, int ispn__, int n__, complex_t const* phi__, complex_t* hphi__,
          complex_t* sphi__)
{
    auto& c  = crystal__.impl();
    auto& b  = *c.backend;
    auto sz  = c.problem_size(ik__);
    size_t n = static_cast<size_t>(sz.m) * n__;

    auto p = make_projectors(c, ik__);
    Device_array<complex_t> phi(b, n), hphi(b, n), sphi(b, n);
    Device_array<complex_t> bphi(b, static_cast<size_t>(sz.np) * n__), dphi(b, bphi.size()), qphi(b, bphi.size());
    phi.upload(phi__);
    sphi.upload(phi__);

    auto job    = c.local_job(ik__, ispn__);
    job.nvec    = n__;
    job.psi     = phi.data();
    job.ld_psi  = sz.m;
    job.hpsi    = hphi.data();
    job.ld_hpsi = sz.m;
    b.apply_local({job});

    std::vector<Gemm_job> project, pass1, pass2, expand;
    projection_jobs(c, ik__, p.data(), n__, phi.data(), bphi.data(), sz.np, project);
    coupling_jobs(c, ik__, ispn__, false, n__, bphi.data(), sz.np, dphi.data(), sz.np, pass1, pass2);
    coupling_jobs(c, ik__, ispn__, true, n__, bphi.data(), sz.np, qphi.data(), sz.np, pass1, pass2);
    expansion_jobs(c, ik__, p.data(), n__, dphi.data(), sz.np, hphi.data(), expand);
    expansion_jobs(c, ik__, p.data(), n__, qphi.data(), sz.np, sphi.data(), expand);
    b.gemm(project);
    b.gemm(pass1);
    b.gemm(pass2);
    b.gemm(expand);
    hphi.download(hphi__);
    sphi.download(sphi__);
}

Crystal_bands::Crystal_bands(Simulation_context& ctx__, K_point_set& kset__)
    : impl_{std::make_unique<Impl>(ctx__, kset__)}
{
}

Crystal_bands::Crystal_bands(Backend& backend__, Simulation_context& ctx__, K_point_set& kset__)
    : Crystal_bands(ctx__, kset__)
{
    this->to_device(backend__);
}

Crystal_bands::~Crystal_bands() = default;

Crystal_bands::Crystal_bands(Crystal_bands&&) noexcept = default;

void
Crystal_bands::to_device(Backend& backend__)
{
    impl_->allocate(backend__);
    impl_->upload();
}

void
Crystal_bands::release_device()
{
    impl_->release_device();
}

bool
Crystal_bands::on_device() const
{
    return impl_->backend != nullptr;
}

void
Crystal_bands::upload()
{
    impl_->upload();
}

void
Crystal_bands::prepare_geometry()
{
    impl_->prepare_geometry();
}

void
Crystal_bands::prepare_potential(Hamiltonian0<double> const& H0__)
{
    impl_->prepare_potential(H0__);
}

void
Crystal_bands::prepare_starting_functions()
{
    for (int ik = 0; ik < static_cast<int>(impl_->k.size()); ik++) {
        impl_->k[ik].start = starting_functions(*impl_, ik);
    }
}

void
Crystal_bands::finish_valence(Density& density__)
{
    stacked::finish_valence(*this, density__);
}

void
Crystal_bands::update_geometry()
{
    this->prepare_geometry();
    this->upload();
}

void
Crystal_bands::set_potential(Hamiltonian0<double> const& H0__)
{
    this->prepare_potential(H0__);
    this->upload();
}

void
Crystal_bands::prepare_fetch()
{
    auto& c = *impl_;
    if (c.num_sc != 1) {
        c.psi_host.resize(c.psi_offset(static_cast<int>(c.k.size()) - 1, c.num_spin_steps));
        return;
    }
    /* the thread of the device must not wait for the system, which gives the memory when it is written */
    for (auto& e : c.k) {
        for (int ispn = 0; ispn < c.num_spin_steps; ispn++) {
            auto dst = e.host_wave_functions(ispn);
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < c.num_bands; j++) {
                std::fill_n(dst + static_cast<size_t>(e.ngk) * j, e.ngk, complex_t(0));
            }
        }
    }
}

void
Crystal_bands::fetch_wave_functions()
{
    auto& c = *impl_;
    if (c.num_sc != 1) {
        this->prepare_fetch();
        c.psi.download(c.psi_host.data());
        c.fetched = true;
        return;
    }
    /* same order in both arrays, no second copy on the host is needed */
    for (int ik = 0; ik < static_cast<int>(c.k.size()); ik++) {
        for (int ispn = 0; ispn < c.num_spin_steps; ispn++) {
            c.backend->copy_to_host(c.k[ik].host_wave_functions(ispn), c.psi_ptr(ik, ispn),
                                    static_cast<size_t>(c.k[ik].ngk) * c.num_bands * sizeof(complex_t));
        }
    }
}

void
Crystal_bands::wave_functions_to_host()
{
    this->fetch_wave_functions();
    this->unpack_wave_functions();
}

void
Crystal_bands::unpack_wave_functions()
{
    auto& c = *impl_;
    if (!c.fetched) {
        return;
    }
    auto& buf = c.psi_host;
    for (int ik = 0; ik < static_cast<int>(c.k.size()); ik++) {
        auto& wf = c.k[ik].kp->spinor_wave_functions();
        int ngk  = c.k[ik].ngk;
        for (int ispn = 0; ispn < c.num_spin_steps; ispn++) {
            auto src = buf.data() + c.psi_offset(ik, ispn);
            for (int j = 0; j < c.num_bands; j++) {
                for (int s = 0; s < c.num_sc; s++, src += ngk) {
                    std::copy(src, src + ngk, wf.at(memory_t::host, 0, wf::spin_index(ispn + s), wf::band_index(j)));
                }
            }
        }
    }
    buf.clear();
    buf.shrink_to_fit();
    c.fetched = false;
}

void
Crystal_bands::release_host_wave_functions()
{
#if defined(__linux__)
    /* The arrays belong to the k-points and stay valid. The system takes back whole pages inside of them, which then read as
     * zeros and get memory again when they are written. The context works on the host only, so this is ordinary memory. */
    auto& c           = *impl_;
    auto const page   = static_cast<uintptr_t>(sysconf(_SC_PAGE_SIZE));
    auto const last_j = wf::band_index(c.num_bands - 1);
    if (c.ctx.processing_unit() != device_t::CPU) {
        return;
    }
    for (auto& e : c.k) {
        auto& wf = e.kp->spinor_wave_functions();
        for (int is = 0; is < c.settings.num_spins; is++) {
            auto a = reinterpret_cast<uintptr_t>(wf.at(memory_t::host, 0, wf::spin_index(is), wf::band_index(0)));
            auto b = reinterpret_cast<uintptr_t>(wf.at(memory_t::host, 0, wf::spin_index(is), last_j) + e.ngk);
            a      = (a + page - 1) / page * page;
            b      = b / page * page;
            if (b > a) {
                madvise(reinterpret_cast<void*>(a), b - a, MADV_DONTNEED);
            }
        }
    }
#endif
}

void
Crystal_bands::wave_functions_to_device()
{
    this->prepare_wave_functions();
    this->upload();
}

void
Crystal_bands::prepare_wave_functions()
{
    auto& c = *impl_;
    c.psi_host.resize(c.psi_offset(static_cast<int>(c.k.size()) - 1, c.num_spin_steps));
    auto& buf = c.psi_host;
    for (int ik = 0; ik < static_cast<int>(c.k.size()); ik++) {
        auto& wf = c.k[ik].kp->spinor_wave_functions();
        int ngk  = c.k[ik].ngk;
        for (int ispn = 0; ispn < c.num_spin_steps; ispn++) {
            auto dst = buf.data() + c.psi_offset(ik, ispn);
            for (int j = 0; j < c.num_bands; j++) {
                for (int s = 0; s < c.num_sc; s++, dst += ngk) {
                    auto src = wf.at(memory_t::host, 0, wf::spin_index(ispn + s), wf::band_index(j));
                    std::copy(src, src + ngk, dst);
                }
            }
        }
    }
    c.new_wave_functions = true;
}

} // namespace sirius::stacked
