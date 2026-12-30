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

size_t
Crystal_bands::device_bytes(Simulation_context const& ctx__, K_point_set const& kset__)
{
    size_t nr = ctx__.fft_coarse_grid().num_points();
    size_t np = num_beta_projectors(ctx__) + num_hubbard_projectors(ctx__);
    size_t ns = ctx__.num_spins();
    int nsc   = (ctx__.num_mag_dims() == 3) ? 2 : 1;

    /* potential and density */
    size_t result = 2 * nr * (ctx__.num_mag_dims() + 1) * sizeof(double);
    /* small exchange buffers and rounding of sizes by the backend */
    result += (size_t(1) << 22) + 5 * kset__.num_kpoints() * ctx__.num_bands() * ns * sizeof(complex_t);
    /* D and Q; at most dense */
    result += 2 * np * (min_block_size + 32) * ns * ns * sizeof(complex_t);
    for (int ik = 0; ik < kset__.num_kpoints(); ik++) {
        size_t ngk = kset__.get<double>(ik)->num_gkvec();
        result += ngk * (sizeof(int) + sizeof(double) * (1 + 2 * ns));
        result += (ngk + np) * ctx__.num_bands() * ns * sizeof(complex_t);
        if (ctx__.hubbard_correction()) {
            size_t nh = num_hubbard_projectors(ctx__);
            result += nh * nh * ns * sizeof(complex_t);
        }
        result +=
                solver_work_bytes(ctx__, {static_cast<int>(ngk) * nsc, static_cast<int>(np) * nsc, ctx__.num_bands()});
    }
    return result;
}

Crystal_bands::Impl::Impl(Backend& backend__, Simulation_context& ctx__, K_point_set& kset__)
    : backend{backend__}
    , ctx{ctx__}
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
    has_q          = ctx.unit_cell().augment();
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
    box_index = Device_array<int>(backend, num_gk);
    ekin      = Device_array<double>(backend, num_gk);
    h_diag    = Device_array<double>(backend, num_gk * ctx.num_spins());
    o_diag    = Device_array<double>(backend, num_gk * ctx.num_spins());
    potential = Device_array<double>(backend, num_coarse_points() * (ctx.num_mag_dims() + 1));
    psi       = Device_array<complex_t>(backend, num_psi);
    becp      = Device_array<complex_t>(backend, num_becp);

    update_geometry();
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
Crystal_bands::Impl::update_geometry()
{
    std::vector<int> idx;
    std::vector<double> e;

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

        /* projectors stay in the host memory and are copied to the device only when they are needed */
        kd.projectors.resize(static_cast<size_t>(kd.ngk) * num_projectors());
        kd.becp_valid = {{false, false}};
        atom_beta.clear();
        if (num_beta) {
            auto gen    = kd.kp->beta_projectors().make_generator();
            auto coeffs = gen.prepare();
            for (int ichunk = 0; ichunk < gen.num_chunks(); ichunk++) {
                gen.generate(coeffs, ichunk);
                auto& chunk = *coeffs.beta_chunk_;
                for (int i = 0; i < chunk.num_beta_; i++) {
                    auto src = coeffs.at(memory_t::host, 0, wf::spin_index(0), wf::band_index(i));
                    std::copy(src, src + kd.ngk,
                              kd.projectors.data() + static_cast<size_t>(kd.ngk) * (chunk.offset_ + i));
                }
                for (int i = 0; i < chunk.num_atoms_; i++) {
                    int nbf = chunk.desc_(beta_desc_idx::nbf, i);
                    if (nbf) {
                        atom_beta.push_back({chunk.desc_(beta_desc_idx::ia, i),
                                             chunk.offset_ + chunk.desc_(beta_desc_idx::offset, i), nbf});
                    }
                }
            }
        }
        for (int i = 0; i < num_hub; i++) {
            auto src = kd.kp->hubbard_wave_functions_S().at(memory_t::host, 0, wf::spin_index(0), wf::band_index(i));
            std::copy(src, src + kd.ngk, kd.projectors.data() + static_cast<size_t>(kd.ngk) * (num_beta + i));
        }
    }
    box_index.upload(idx.data());
    ekin.upload(e.data());

    beta_block.clear();
    for (auto& a : atom_beta) {
        if (beta_block.empty() || beta_block.back().second >= min_block_size) {
            beta_block.push_back({a[1], 0});
        }
        beta_block.back().second += a[2];
    }
    /* the preconditioner depends on it */
    has_potential = false;
}

void
Crystal_bands::Impl::set_potential(Hamiltonian0<double> const& H0__)
{
    auto& uc = ctx.unit_cell();

    /* local potential */
    size_t nr = num_coarse_points();
    std::vector<double> v(nr * (ctx.num_mag_dims() + 1));
    for (int j = 0; j < ctx.num_mag_dims() + 1; j++) {
        auto& f = H0__.local_op().veff(j);
        for (size_t ir = 0; ir < nr; ir++) {
            v[ir + nr * j] = f.value(static_cast<int>(ir));
        }
    }
    potential.upload(v.data());

    /* coupling matrices: first compute offsets, then set pointers when the address on the device is known */
    std::vector<complex_t> c;
    auto add = [&](int size__) {
        size_t offset = c.size();
        c.resize(offset + static_cast<size_t>(size__) * size__, complex_t(0, 0));
        return offset;
    };
    struct Block_offset
    {
        int row, col, n;
        long d, q;
    };
    auto is_zero = [&](size_t offset__) {
        return std::all_of(c.begin() + offset__, c.end(), [](complex_t z) { return z == complex_t(0, 0); });
    };
    int num_ops = (ctx.num_mag_dims() == 3) ? 4 : ctx.num_spins();
    /* position of spin blocks: H = ((0, 2), (3, 1)) */
    const std::array<int, 4> spin_row{0, 1, 0, 1};
    const std::array<int, 4> spin_col{0, 1, 1, 0};
    std::array<std::vector<Block_offset>, 4> beta_blocks;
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
            Block_offset bo;
            bo.row = b.first;
            bo.col = b.first;
            if (num_ops == 4) {
                bo.row += num_projectors() * spin_row[iop];
                bo.col += num_projectors() * spin_col[iop];
            }
            bo.n = b.second;
            bo.d = fill(iop, b.first, b.second, H0__.D());
            bo.q = has_q ? fill(iop, b.first, b.second, H0__.Q()) : -1;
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
    coupling_host = std::move(c);
    if (coupling.size() != coupling_host.size()) {
        coupling.reset();
        coupling = Device_array<complex_t>(backend, coupling_host.size());
    }
    coupling.upload(coupling_host.data());

    auto make_block = [&](Block_offset const& b) {
        Block r;
        r.row    = b.row;
        r.col    = b.col;
        r.n      = b.n;
        r.d      = (b.d >= 0) ? coupling.data() + b.d : nullptr;
        r.q      = (b.q >= 0) ? coupling.data() + b.q : nullptr;
        r.d_host = (b.d >= 0) ? coupling_host.data() + b.d : nullptr;
        r.q_host = (b.q >= 0) ? coupling_host.data() + b.q : nullptr;
        return r;
    };
    for (size_t ik = 0; ik < k.size(); ik++) {
        for (int ispn = 0; ispn < num_spin_steps; ispn++) {
            auto& p1 = k[ik].pass1[ispn];
            auto& p2 = k[ik].pass2[ispn];
            p1.clear();
            p2.clear();
            for (int iop = 0; iop < num_ops; iop++) {
                if (num_ops == 4 || iop == ispn) {
                    for (auto& b : beta_blocks[iop]) {
                        (iop < 2 ? p1 : p2).push_back(make_block(b));
                    }
                }
            }
            if (num_hub) {
                p1.push_back(make_block({num_beta, num_beta, num_hub, u_offset[ik][ispn], -1}));
            }
        }
    }

    /* diagonal of H and S for the preconditioner; phase factors of atoms cancel, so atoms of a type are summed first */
    std::vector<double> hd(h_diag.size());
    std::vector<double> od(o_diag.size());
    for (auto& kd : k) {
        auto& gk = kd.kp->gkvec();
        for (int ispn = 0; ispn < ctx.num_spins(); ispn++) {
            auto h = hd.data() + kd.gk_offset * ctx.num_spins() + static_cast<size_t>(kd.ngk) * ispn;
            auto o = od.data() + kd.gk_offset * ctx.num_spins() + static_cast<size_t>(kd.ngk) * ispn;
            for (int ig = 0; ig < kd.ngk; ig++) {
                h[ig] = 0.5 * gk.gkvec_cart(gvec_index_t::local(ig)).length2() + H0__.local_op().v0(ispn);
                o[ig] = 1;
            }
            int offs{0};
            for (int iat = 0; iat < uc.num_atom_types(); iat++) {
                auto& type = uc.atom_type(iat);
                int nbf    = type.mt_basis_size();
                if (nbf && type.num_atoms()) {
                    auto beta = kd.kp->beta_projectors().pw_coeffs_t(0);
                    la::dmatrix<complex_t> tmp(kd.ngk, nbf);
                    auto add_op = [&](auto const& op, double* diag) {
                        la::dmatrix<complex_t> sum(nbf, nbf);
                        for (int xi2 = 0; xi2 < nbf; xi2++) {
                            for (int xi1 = 0; xi1 < nbf; xi1++) {
                                complex_t z{0, 0};
                                for (int i = 0; i < type.num_atoms(); i++) {
                                    z += op.template value<complex_t>(xi1, xi2, ispn, type.atom_id(i));
                                }
                                sum(xi1, xi2) = z;
                            }
                        }
                        la::wrap(la::lib_t::blas)
                                .gemm('N', 'N', kd.ngk, nbf, nbf, &la::constant<complex_t>::one(), &beta(0, offs),
                                      beta.ld(), &sum(0, 0), sum.ld(), &la::constant<complex_t>::zero(), &tmp(0, 0),
                                      tmp.ld());
                        for (int xi = 0; xi < nbf; xi++) {
                            for (int ig = 0; ig < kd.ngk; ig++) {
                                auto a = tmp(ig, xi);
                                auto b = beta(ig, offs + xi);
                                diag[ig] += a.real() * b.real() + a.imag() * b.imag();
                            }
                        }
                    };
                    add_op(H0__.D(), h);
                    if (type.augment()) {
                        add_op(H0__.Q(), o);
                    }
                }
                offs += nbf;
            }
        }
    }
    h_diag.upload(hd.data());
    o_diag.upload(od.data());
    has_potential = true;
}

void
coupling_jobs(Crystal_bands::Impl const& crystal__, int ik__, int ispn__, bool overlap__, int n__, complex_t const* b__,
              int ldb__, complex_t* c__, int ldc__, std::vector<Gemm_job>& pass1__, std::vector<Gemm_job>& pass2__)
{
    auto make_jobs = [&](std::vector<Crystal_bands::Impl::Block> const& blocks, bool first,
                         std::vector<Gemm_job>& jobs) {
        for (auto& b : blocks) {
            auto m = overlap__ ? b.q : b.d;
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
    auto& b  = c.backend;
    auto sz  = c.problem_size(ik__);
    size_t n = static_cast<size_t>(sz.m) * n__;

    Device_array<complex_t> p(b, c.k[ik__].projectors.size());
    Device_array<complex_t> phi(b, n), hphi(b, n), sphi(b, n);
    Device_array<complex_t> bphi(b, static_cast<size_t>(sz.np) * n__), dphi(b, bphi.size()), qphi(b, bphi.size());
    p.upload(c.k[ik__].projectors.data());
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

Crystal_bands::Crystal_bands(Backend& backend__, Simulation_context& ctx__, K_point_set& kset__)
    : impl_{std::make_unique<Impl>(backend__, ctx__, kset__)}
{
}

Crystal_bands::~Crystal_bands() = default;

Crystal_bands::Crystal_bands(Crystal_bands&&) noexcept = default;

void
Crystal_bands::update_geometry()
{
    impl_->update_geometry();
}

void
Crystal_bands::set_potential(Hamiltonian0<double> const& H0__)
{
    impl_->set_potential(H0__);
}

void
Crystal_bands::wave_functions_to_host()
{
    auto& c = *impl_;
    std::vector<complex_t> buf(c.psi.size());
    c.psi.download(buf.data());
    for (int ik = 0; ik < static_cast<int>(c.k.size()); ik++) {
        auto& wf = c.k[ik].kp->spinor_wave_functions();
        int ngk  = c.k[ik].ngk;
        for (int ispn = 0; ispn < c.num_spin_steps; ispn++) {
            auto src = buf.data() + (c.psi_ptr(ik, ispn) - c.psi.data());
            for (int j = 0; j < c.num_bands; j++) {
                for (int s = 0; s < c.num_sc; s++, src += ngk) {
                    std::copy(src, src + ngk, wf.at(memory_t::host, 0, wf::spin_index(ispn + s), wf::band_index(j)));
                }
            }
        }
    }
}

void
Crystal_bands::wave_functions_to_device()
{
    auto& c = *impl_;
    std::vector<complex_t> buf(c.psi.size());
    for (int ik = 0; ik < static_cast<int>(c.k.size()); ik++) {
        auto& wf = c.k[ik].kp->spinor_wave_functions();
        int ngk  = c.k[ik].ngk;
        for (int ispn = 0; ispn < c.num_spin_steps; ispn++) {
            auto dst = buf.data() + (c.psi_ptr(ik, ispn) - c.psi.data());
            for (int j = 0; j < c.num_bands; j++) {
                for (int s = 0; s < c.num_sc; s++, dst += ngk) {
                    auto src = wf.at(memory_t::host, 0, wf::spin_index(ispn + s), wf::band_index(j));
                    std::copy(src, src + ngk, dst);
                }
            }
        }
        c.k[ik].becp_valid = {{false, false}};
    }
    c.psi.upload(buf.data());
    c.has_wave_functions = true;
}

} // namespace sirius::stacked
