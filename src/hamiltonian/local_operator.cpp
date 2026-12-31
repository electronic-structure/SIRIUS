/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file local_operator.cpp
 *
 *  \brief Implementation of sirius::Local_operator class.
 */

#include "local_operator.hpp"
#include "potential/potential.hpp"
#include "function3d/smooth_periodic_function.hpp"
#include "core/profiler.hpp"
#include "core/wf/wave_functions.hpp"
#include "core/wf/kinetic_density_operator.hpp"
#include "lapw/interstitial_functions.hpp"

namespace sirius {

template <typename T>
Local_operator<T>::Local_operator(Simulation_context const& ctx__, fft::spfft_transform_type<T>& fft_coarse__,
                                  std::shared_ptr<fft::Gvec_fft> gvec_coarse_p__, T v__)
    : ctx_(ctx__)
    , fft_coarse_(fft_coarse__)
    , gvec_coarse_p_(gvec_coarse_p__)

{
    /* allocate functions */
    for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
        veff_vec_[j] = std::make_unique<Smooth_periodic_function<T>>(fft_coarse__, gvec_coarse_p__);
        #pragma omp parallel for schedule(static)
        for (int ir = 0; ir < fft_coarse__.local_slice_size(); ir++) {
            /* this is done for debug/test purposes and is only used by the test app */
            veff_vec_[j]->value(ir) = v__;
        }
    }

    buf_rg_ = mdarray<std::complex<T>, 1>({fft_coarse_.local_slice_size()}, get_memory_pool(ctx_.host_memory_t()),
                                          mdarray_label("Local_operator::buf_rg_"));
    /* move functions to GPU */
    if (fft_coarse_.processing_unit() == device_t::GPU) {
        for (int j = 0; j < 6; j++) {
            if (veff_vec_[j]) {
                veff_vec_[j]->values().allocate(get_memory_pool(memory_t::device)).copy_to(memory_t::device);
            }
        }
        buf_rg_.allocate(get_memory_pool(memory_t::device));
    }
}

template <typename T, typename F>
inline void
generate_coarse_periodic_function(F&& f__, Smooth_periodic_function<T>& ftmp__, Smooth_periodic_function<T>& out__)
{
    for (int ir = 0; ir < ftmp__.spfft().local_slice_size(); ir++) {
        ftmp__.value(ir) = f__(ir);
    }
    /* transform to plane-wave domain */
    ftmp__.fft_transform(-1);

    /* loop over local set of coarse G-vectors */
    #pragma omp parallel for schedule(static)
    for (int igloc = 0; igloc < out__.gvec().count(); igloc++) {
        /* map from fine to coarse set of G-vectors */
        out__.f_pw_local(igloc) = ftmp__.f_pw_local(ftmp__.gvec().gvec_base_mapping(igloc));
    }
    /* transform to real space */
    out__.fft_transform(1);
}

template <typename T>
Local_operator<T>::Local_operator(Simulation_context const& ctx__, fft::spfft_transform_type<T>& fft_coarse__,
                                  std::shared_ptr<fft::Gvec_fft> gvec_coarse_p__, Potential const& potential__)
    : ctx_(ctx__)
    , fft_coarse_(fft_coarse__)
    , gvec_coarse_p_(gvec_coarse_p__)

{
    PROFILE("sirius::Local_operator");

    /* allocate functions */
    for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
        veff_vec_[j] = std::make_unique<Smooth_periodic_function<T>>(fft_coarse__, gvec_coarse_p__);
    }

    if (ctx_.full_potential()) {
        auto& fft_dense = ctx_.spfft<T>();

        Smooth_periodic_function<T> ftmp(fft_dense, ctx_.gvec_fft_sptr());

        /* components of the potential */
        for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
            auto f = interstitial_potential(potential__, j);
            generate_coarse_periodic_function(f, ftmp, *veff_vec_[j]);

            if (j == 0) {
                v0_[0] = ftmp.f_0().real();
            }
        }

        /* step function */
        veff_vec_[v_local_index_t::theta] =
                std::make_unique<Smooth_periodic_function<T>>(fft_coarse__, gvec_coarse_p__);
        auto f_theta = interstitial_step_function(ctx_);
        generate_coarse_periodic_function(f_theta, ftmp, *veff_vec_[v_local_index_t::theta]);

        /* inverse mass */
        if (ctx_.valence_relativity() == relativity_t::zora) {
            veff_vec_[v_local_index_t::rm_inv] =
                    std::make_unique<Smooth_periodic_function<T>>(fft_coarse__, gvec_coarse_p__);
            auto f = interstitial_mass<1>(potential__);
            generate_coarse_periodic_function(f, ftmp, *veff_vec_[v_local_index_t::rm_inv]);
        }
        if (env::print_checksum()) {
            auto cs1 = veff_vec_[v_local_index_t::theta]->checksum_pw();
            auto cs2 = veff_vec_[v_local_index_t::theta]->checksum_rg();
            print_checksum("theta_pw", cs1, ctx_.out());
            print_checksum("theta_rg", cs2, ctx_.out());
        }
    } else {
        /* pseudopotential case */
        for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
            /* loop over local set of coarse G-vectors */
            #pragma omp parallel for schedule(static)
            for (int igloc = 0; igloc < gvec_coarse_p_->gvec().count(); igloc++) {
                /* map from fine to coarse set of G-vectors */
                veff_vec_[j]->f_pw_local(igloc) = potential__.component(j).rg().f_pw_local(
                        potential__.component(j).rg().gvec().gvec_base_mapping(igloc));
            }
            /* transform to real space */
            veff_vec_[j]->fft_transform(1);
        }

        /* change to canonical form; in pseudopotential case canonical magnetic Hamiltonian is diagonalized */
        if (ctx_.num_mag_dims()) {
            #pragma omp parallel for schedule(static)
            for (int ir = 0; ir < fft_coarse_.local_slice_size(); ir++) {
                T v0                                      = veff_vec_[v_local_index_t::v0]->value(ir);
                T v1                                      = veff_vec_[v_local_index_t::v1]->value(ir);
                veff_vec_[v_local_index_t::v0]->value(ir) = v0 + v1; // v + Bz
                veff_vec_[v_local_index_t::v1]->value(ir) = v0 - v1; // v - Bz
            }
        }

        if (ctx_.num_mag_dims() == 0) {
            v0_[0] = potential__.component(0).rg().f_0().real();
        } else {
            v0_[0] = potential__.component(0).rg().f_0().real() + potential__.component(1).rg().f_0().real();
            v0_[1] = potential__.component(0).rg().f_0().real() - potential__.component(1).rg().f_0().real();
        }
    }

    if (potential__.has_kinetic_potential() && !ctx_.full_potential()) {
        // v_tau = dE_xc/dtau for each spin channel. Restrict it to the
        // orbital FFT grid using the adjoint of density-grid prolongation.
        for (int s = 0; s <= ctx_.num_mag_dims(); s++) {
            vtau_vec_[s]  = std::make_unique<Smooth_periodic_function<T>>(fft_coarse__, gvec_coarse_p__);
            auto const& t = potential__.kinetic_potential().scalar().rg();
            for (int ig = 0; ig < gvec_coarse_p_->gvec().count(); ig++) {
                int fine = t.gvec().gvec_base_mapping(ig);
                auto v   = t.f_pw_local(fine);
                if (s >= 2) {
                    v = potential__.kinetic_potential().component(s).rg().f_pw_local(fine);
                } else if (ctx_.num_spins() == 2) {
                    v += double(1 - 2 * s) * potential__.kinetic_potential().vector(0).rg().f_pw_local(fine);
                }
                vtau_vec_[s]->f_pw_local(ig) = static_cast<std::complex<T>>(v);
            }
            if (s < 2) {
                vtau0_[s] = vtau_vec_[s]->f_0().real();
            }
            vtau_vec_[s]->fft_transform(1);
            if (s < 2) {
                veff_vtau_vec_[s] = std::make_unique<Smooth_periodic_function<T>>(laplacian(*vtau_vec_[s]));
                auto& v           = *veff_vtau_vec_[s];
                v.fft_transform(1);
                #pragma omp parallel for schedule(static)
                for (int ir = 0; ir < fft_coarse_.local_slice_size(); ir++) {
                    v.value(ir) = veff_vec_[s]->value(ir) + T(0.25) * v.value(ir);
                }
            }
        }
    }

    if (env::print_checksum()) {
        for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
            auto cs1 = veff_vec_[j]->checksum_pw();
            auto cs2 = veff_vec_[j]->checksum_rg();
            print_checksum("veff_pw", cs1, ctx_.out());
            print_checksum("veff_rg", cs2, ctx_.out());
        }
    }

    buf_rg_ = mdarray<std::complex<T>, 1>({fft_coarse_.local_slice_size()}, get_memory_pool(ctx_.host_memory_t()),
                                          mdarray_label("Local_operator::buf_rg_"));
    /* move functions to GPU */
    if (fft_coarse_.processing_unit() == device_t::GPU) {
        for (int s = 0; s < 2; s++) {
            if (veff_vtau_vec_[s]) {
                vtau_vec_[s]->values().allocate(get_memory_pool(memory_t::device)).copy_to(memory_t::device);
                veff_vtau_vec_[s]->values().allocate(get_memory_pool(memory_t::device)).copy_to(memory_t::device);
            }
        }
        for (int j = 0; j < 6; j++) {
            if (veff_vec_[j]) {
                veff_vec_[j]->values().allocate(get_memory_pool(memory_t::device)).copy_to(memory_t::device);
            }
        }
        buf_rg_.allocate(get_memory_pool(memory_t::device));
    }
}

template <typename T>
void
Local_operator<T>::prepare_k(fft::Gvec_fft const& gkvec_p__)
{
    PROFILE("sirius::Local_operator::prepare_k");

    int ngv_fft = gkvec_p__.count();

    /* cache kinteic energy of plane-waves */
    pw_ekin_ = mdarray<T, 1>({ngv_fft}, get_memory_pool(memory_t::host), mdarray_label("Local_operator::pw_ekin"));
    gkvec_cart_ =
            mdarray<T, 2>({ngv_fft, 3}, get_memory_pool(memory_t::host), mdarray_label("Local_operator::gkvec_cart"));
    vphi_ = mdarray<std::complex<T>, 1>({ngv_fft}, get_memory_pool(memory_t::host),
                                        mdarray_label("Local_operator::vphi"));
    if (vtau_vec_[0]) {
        vtau_phi_ = mdarray<std::complex<T>, 1>({ngv_fft}, get_memory_pool(memory_t::host),
                                                mdarray_label("Local_operator::vtau_phi"));
    }

    #pragma omp parallel for schedule(static)
    for (int ig_loc = 0; ig_loc < ngv_fft; ig_loc++) {
        /* get G+k in Cartesian coordinates */
        auto gv          = gkvec_p__.gkvec_cart(ig_loc);
        pw_ekin_[ig_loc] = 0.5 * dot(gv, gv);
        for (int x : {0, 1, 2}) {
            gkvec_cart_(ig_loc, x) = gv[x];
        }
    }

    if (fft_coarse_.processing_unit() == device_t::GPU) {
        pw_ekin_.allocate(get_memory_pool(memory_t::device)).copy_to(memory_t::device);
        vphi_.allocate(get_memory_pool(memory_t::device));
        gkvec_cart_.allocate(get_memory_pool(memory_t::device)).copy_to(memory_t::device);
        if (vtau_vec_[0]) {
            vtau_phi_.allocate(get_memory_pool(memory_t::device));
        }
    }
}

/// Multiply FFT buffer by the effective potential.
template <typename T>
static inline void
mul_by_veff(fft::spfft_transform_type<T>& spfftk__, T const* in__,
            std::array<std::unique_ptr<Smooth_periodic_function<T>>, 6> const& veff_vec__, int idx_veff__, T* out__)
{
    int nr = spfftk__.local_slice_size();

    switch (spfftk__.processing_unit()) {
        case device_t::CPU: {
            if (idx_veff__ <= 1 || idx_veff__ >= 4) { /* up-up or dn-dn block or Theta(r) */
                switch (spfftk__.type()) {
                    case fft::transform_t::r2c: {
                        #pragma omp parallel for
                        for (int ir = 0; ir < nr; ir++) {
                            /* multiply by V+Bz or V-Bz (in PP-PW case) or by V(r), B_z(r) or Theta(r) (in LAPW case) */
                            out__[ir] = in__[ir] * veff_vec__[idx_veff__]->value(ir);
                        }
                        break;
                    }
                    case fft::transform_t::c2c: {
                        auto in  = reinterpret_cast<std::complex<T> const*>(in__);
                        auto out = reinterpret_cast<std::complex<T>*>(out__);
                        #pragma omp parallel for
                        for (int ir = 0; ir < nr; ir++) {
                            /* multiply by V+Bz or V-Bz (in PP-PW case) or by V(r), B_z(r) or Theta(r) (in LAPW case) */
                            out[ir] = in[ir] * veff_vec__[idx_veff__]->value(ir);
                        }
                        break;
                    }
                }
            } else { /* special case for idx_veff = 2 or idx_veff__ = 3 */
                T pref   = (idx_veff__ == 2) ? -1 : 1;
                auto in  = reinterpret_cast<std::complex<T> const*>(in__);
                auto out = reinterpret_cast<std::complex<T>*>(out__);
                #pragma omp parallel for schedule(static)
                for (int ir = 0; ir < nr; ir++) {
                    /* multiply by Bx +/- i*By */
                    out[ir] = in[ir] * std::complex<T>(veff_vec__[2]->value(ir), pref * veff_vec__[3]->value(ir));
                }
            }
            break;
        }
        case device_t::GPU: {
            if (idx_veff__ <= 1 || idx_veff__ >= 4) { /* up-up or dn-dn block or Theta(r) */
                switch (spfftk__.type()) {
                    case fft::transform_t::r2c: {
                        /* multiply by V+Bz or V-Bz (in PP-PW case) or by V(r), B_z(r) or Theta(r) (in LAPW case) */
                        mul_by_veff_real_real_gpu(nr, in__, veff_vec__[idx_veff__]->values().at(memory_t::device),
                                                  out__);
                        break;
                    }
                    case fft::transform_t::c2c: {
                        auto in  = reinterpret_cast<std::complex<T> const*>(in__);
                        auto out = reinterpret_cast<std::complex<T>*>(out__);
                        /* multiply by V+Bz or V-Bz (in PP-PW case) or by V(r), B_z(r) or Theta(r) (in LAPW case) */
                        mul_by_veff_complex_real_gpu(nr, in, veff_vec__[idx_veff__]->values().at(memory_t::device),
                                                     out);
                        break;
                    }
                }
            } else {
                /* multiply by Bx +/- i*By */
                T pref   = (idx_veff__ == 2) ? -1 : 1;
                auto in  = reinterpret_cast<std::complex<T> const*>(in__);
                auto out = reinterpret_cast<std::complex<T>*>(out__);

                mul_by_veff_complex_complex_gpu(nr, in, pref, veff_vec__[2]->values().at(memory_t::device),
                                                veff_vec__[3]->values().at(memory_t::device), out);
            }
            break;
        } break;
    }
}

template <typename T>
void
Local_operator<T>::apply_h(fft::spfft_transform_type<T>& spfftk__, std::shared_ptr<fft::Gvec_fft> gkvec_fft__,
                           wf::spin_range spins__, wf::Wave_functions<T> const& phi__, wf::Wave_functions<T>& hphi__,
                           wf::band_range br__)
{
    PROFILE("sirius::Local_operator::apply_h");

    if ((spfftk__.dim_x() != fft_coarse_.dim_x()) || (spfftk__.dim_y() != fft_coarse_.dim_y()) ||
        (spfftk__.dim_z() != fft_coarse_.dim_z())) {
        RTE_THROW("wrong FFT dimensions");
    }

    /* increment the counter by the number of wave-functions */
    ctx_.num_loc_op_applied(br__.size());

    /* local number of G-vectors for the FFT transformation */
    int ngv_fft = gkvec_fft__->count();

    if (ngv_fft != spfftk__.num_local_elements()) {
        RTE_THROW("wrong number of G-vectors");
    }

    std::array<wf::Wave_functions_fft<T>, 2> phi_fft;
    std::array<wf::Wave_functions_fft<T>, 2> hphi_fft;
    for (auto s = spins__.begin(); s != spins__.end(); s++) {
        phi_fft[s.get()] = wf::Wave_functions_fft<T>(gkvec_fft__, const_cast<wf::Wave_functions<T>&>(phi__), s, br__,
                                                     wf::shuffle_to::fft_layout);

        hphi_fft[s.get()] = wf::Wave_functions_fft<T>(gkvec_fft__, hphi__, s, br__, wf::shuffle_to::wf_layout);
        auto hphi_mem     = hphi_fft[s.get()].on_device() ? memory_t::device : memory_t::host;
        hphi_fft[s.get()].zero(hphi_mem, wf::spin_index(0), wf::band_range(0, hphi_fft[s.get()].num_wf_local()));
    }

    auto spl_num_wf = phi_fft[spins__.begin().get()].spl_num_wf();

    /* assume the location of data on the current processing unit */
    auto spfft_pu  = spfftk__.processing_unit();
    auto spfft_mem = fft::spfft_memory_t(spfft_pu);

    /* number of real-space points in the local part of FFT buffer */
    int nr = spfftk__.local_slice_size();

    /* pointer to FFT buffer */
    auto spfft_buf = spfftk__.space_domain_data(spfft_pu);

    /* transform wave-function to real space; the result of the transformation is stored in the FFT buffer */
    auto phi_to_r = [&](wf::spin_index ispn, wf::band_index i) {
        auto phi_mem = phi_fft[ispn.get()].on_device() ? memory_t::device : memory_t::host;
        spfftk__.backward(phi_fft[ispn.get()].pw_coeffs_spfft(phi_mem, i), spfft_pu);
    };

    /* transform function to PW domain */
    auto vphi_to_G = [&]() {
        spfftk__.forward(spfft_pu, reinterpret_cast<T*>(vphi_.at(spfft_mem)), spfft::ScalingType::Full);
    };

    /* store the resulting hphi
       spin block (ispn_block) is used as a bit mask:
        - first bit: spin component which is updated
        - second bit: add or not kinetic energy term */
    auto add_to_hphi = [&](int ispn_block, wf::band_index i) {
        /* index of spin component */
        int ispn = ispn_block & 1;
        /* add kinetic energy if this is a diagonal block */
        int ekin = (ispn_block & 2) ? 0 : 1;

        auto hphi_mem = hphi_fft[ispn].on_device() ? memory_t::device : memory_t::host;

        switch (hphi_mem) {
            case memory_t::host: {
                if (spfft_pu == device_t::GPU) {
                    vphi_.copy_to(memory_t::host);
                }
                /* CPU case */
                if (ekin) {
                    #pragma omp parallel for
                    for (int ig = 0; ig < ngv_fft; ig++) {
                        hphi_fft[ispn].pw_coeffs(ig, i) += phi_fft[ispn].pw_coeffs(ig, i) * pw_ekin_[ig] + vphi_[ig];
                    }
                } else {
                    #pragma omp parallel for
                    for (int ig = 0; ig < ngv_fft; ig++) {
                        hphi_fft[ispn].pw_coeffs(ig, wf::band_index(i)) += vphi_[ig];
                    }
                }
                break;
            }
            case memory_t::device: {
                add_to_hphi_pw_gpu(ngv_fft, ekin, pw_ekin_.at(memory_t::device),
                                   phi_fft[ispn].at(memory_t::device, 0, wf::band_index(i)), vphi_.at(memory_t::device),
                                   hphi_fft[ispn].at(memory_t::device, 0, wf::band_index(i)));
                break;
            }
            default: {
                break;
            }
        }
    };

    auto copy_phi = [&]() {
        switch (spfft_pu) {
            /* this is a non-collinear case, so the wave-functions and FFT buffer are complex and
               we can copy memory */
            case device_t::CPU: {
                auto inp = reinterpret_cast<std::complex<T>*>(spfft_buf);
                std::copy(inp, inp + nr, buf_rg_.at(memory_t::host));
                break;
            }
            case device_t::GPU: {
                acc::copy(buf_rg_.at(memory_t::device), reinterpret_cast<std::complex<T>*>(spfft_buf), nr);
                break;
            }
        }
    };

    /* apply the 2x2 potential to a spinor wave-function in real space; on output phi_u and phi_d are
       replaced by hphi_u = V_{uu} phi_u + V_{ud} phi_d and hphi_d = V_{du} phi_u + V_{dd} phi_d, where
       V_{uu} = V + Bz, V_{dd} = V - Bz, V_{ud} = Bx - iBy and V_{du} = Bx + iBy */
    auto apply_veff_noncollinear = [&](std::complex<T>* phi_u, std::complex<T>* phi_d) {
        switch (spfft_pu) {
            case device_t::CPU: {
                auto& v_uu = *veff_vec_[v_local_index_t::v0];
                auto& v_dd = *veff_vec_[v_local_index_t::v1];
                auto& bx   = *veff_vec_[2];
                auto& by   = *veff_vec_[3];
                #pragma omp parallel for schedule(static)
                for (int ir = 0; ir < nr; ir++) {
                    auto pu   = phi_u[ir];
                    auto pd   = phi_d[ir];
                    phi_u[ir] = v_uu.value(ir) * pu + std::complex<T>(bx.value(ir), -by.value(ir)) * pd;
                    phi_d[ir] = v_dd.value(ir) * pd + std::complex<T>(bx.value(ir), by.value(ir)) * pu;
                }
                break;
            }
            case device_t::GPU: {
                apply_veff_noncollinear_gpu(nr, veff_vec_[v_local_index_t::v0]->values().at(memory_t::device),
                                            veff_vec_[v_local_index_t::v1]->values().at(memory_t::device),
                                            veff_vec_[2]->values().at(memory_t::device),
                                            veff_vec_[3]->values().at(memory_t::device), phi_u, phi_d);
                break;
            }
        }
    };

    /* apply kinetic energy, effective potential and the generalized Kohn-Sham term -1/2 div(v_tau grad(phi)) to a
       scalar wave-function; see the description of veff_vtau_vec_ */
    auto apply_h_vtau = [&](int s, wf::band_index i) {
        auto phi_mem  = phi_fft[s].on_device() ? memory_t::device : memory_t::host;
        auto hphi_mem = hphi_fft[s].on_device() ? memory_t::device : memory_t::host;
        auto phi      = phi_fft[s].at(phi_mem, 0, i);
        auto phi_rg   = reinterpret_cast<T*>(buf_rg_.at(spfft_mem));

        /* [T*phi](G) */
        if (phi_mem == memory_t::device) {
            mul_by_veff_complex_real_gpu<T>(ngv_fft, phi, pw_ekin_.at(memory_t::device),
                                            vtau_phi_.at(memory_t::device));
        } else {
            #pragma omp parallel for schedule(static)
            for (int ig = 0; ig < ngv_fft; ig++) {
                vtau_phi_[ig] = pw_ekin_[ig] * phi[ig];
            }
        }
        /* phi(G) -> phi(r) and [T*phi](G) -> [T*phi](r) */
        spfftk__.backward(phi, phi_rg);
        spfftk__.backward(vtau_phi_.at(phi_mem), spfft_pu);

        /* buf_rg     : 1/2 v_tau(r)phi(r)
           FFT buffer : (V(r) + 1/4 nabla^2 v_tau(r))phi(r) + 1/2 v_tau(r)[T*phi](r) */
        int nc    = (spfftk__.type() == fft::transform_t::r2c) ? 1 : 2;
        auto veff = veff_vtau_vec_[s]->values().at(spfft_mem);
        auto vtau = vtau_vec_[s]->values().at(spfft_mem);
        switch (spfft_pu) {
            case device_t::CPU: {
                #pragma omp parallel for schedule(static)
                for (int ir = 0; ir < nr; ir++) {
                    T v = T(0.5) * vtau[ir];
                    for (int j = nc * ir; j < nc * (ir + 1); j++) {
                        T p          = phi_rg[j];
                        phi_rg[j]    = v * p;
                        spfft_buf[j] = veff[ir] * p + v * spfft_buf[j];
                    }
                }
                break;
            }
            case device_t::GPU: {
                apply_veff_vtau_gpu<T>(nr, nc, veff, vtau, phi_rg, spfft_buf);
                break;
            }
        }
        spfftk__.forward(phi_rg, vtau_phi_.at(spfft_mem), spfft::ScalingType::Full);
        vphi_to_G();

        if (hphi_mem == memory_t::device) {
            add_to_hphi_vtau_pw_gpu<T>(ngv_fft, pw_ekin_.at(memory_t::device), phi_fft[s].at(memory_t::device, 0, i),
                                       vtau_phi_.at(memory_t::device), vphi_.at(memory_t::device),
                                       hphi_fft[s].at(memory_t::device, 0, i));
        } else {
            if (spfft_pu == device_t::GPU) {
                vphi_.copy_to(memory_t::host);
                vtau_phi_.copy_to(memory_t::host);
            }
            #pragma omp parallel for schedule(static)
            for (int ig = 0; ig < ngv_fft; ig++) {
                hphi_fft[s].pw_coeffs(ig, i) +=
                        pw_ekin_[ig] * (phi_fft[s].pw_coeffs(ig, i) + vtau_phi_[ig]) + vphi_[ig];
            }
        }
    };

    PROFILE_START("sirius::Local_operator::apply_h|bands");
    for (int i = 0; i < spl_num_wf.local_size(); i++) {

        /* non-collinear case */
        /* 2x2 Hamiltonian in applied to spinor wave-functions
           .--------.--------.   .-----.   .------.
           |        |        |   |     |   |      |
           | H_{uu} | H_{ud} |   |phi_u|   |hphi_u|
           |        |        |   |     |   |      |
           .--------.--------. x .-----. = .------.
           |        |        |   |     |   |      |
           | H_{du} | H_{dd} |   |phi_d|   |hphi_d|
           |        |        |   |     |   |      |
           .--------.--------.   .-----.   .------.

           hphi_u = H_{uu} phi_u + H_{ud} phi_d
           hphi_d = H_{du} phi_u + H_{dd} phi_d

           The following indexing scheme will be used for spin-blocks
           .---.---.
           | 0 | 2 |
           .---.---.
           | 3 | 1 |
           .---.---.
        */
        if (spins__.size() == 2) {
            /* phi_u(G) -> phi_u(r) */
            phi_to_r(wf::spin_index(0), wf::band_index(i));
            /* save phi_u(r) in temporary buf_rg array */
            copy_phi();
            /* phi_d(G) -> phi_d(r); stays in the FFT buffer */
            phi_to_r(wf::spin_index(1), wf::band_index(i));
            /* apply the 2x2 potential in real space; the transform is linear, so the two contributions to each
               spin component are summed before the forward transform:
                 buf_rg     : hphi_u(r) = V_{uu}(r)phi_u(r) + V_{ud}(r)phi_d(r)
                 FFT buffer : hphi_d(r) = V_{du}(r)phi_u(r) + V_{dd}(r)phi_d(r) */
            apply_veff_noncollinear(buf_rg_.at(spfft_mem), reinterpret_cast<std::complex<T>*>(spfft_buf));
            /* [V*phi]_{d}(r) -> [V*phi]_{d}(G) */
            vphi_to_G();
            /* add to hphi_{d} with kinetic energy */
            add_to_hphi(1, wf::band_index(i));
            /* [V*phi]_{u}(r) -> [V*phi]_{u}(G) */
            spfftk__.forward(buf_rg_.at(spfft_mem), vphi_.at(spfft_mem), spfft::ScalingType::Full);
            /* add to hphi_{u} with kinetic energy */
            add_to_hphi(0, wf::band_index(i));
        } else if (vtau_vec_[0]) { /* spin-collinear or non-magnetic case with kinetic potential */
            apply_h_vtau(spins__.begin().get(), wf::band_index(i));
        } else { /* spin-collinear or non-magnetic case */
            int s        = spins__.begin().get();
            auto phi_mem = phi_fft[s].on_device() ? memory_t::device : memory_t::host;
            /* phi(G) -> phi(r) -> V(r)phi(r) -> [V*phi](G); multiply by V+Bz or V-Bz in PP-PW case */
            spfftk__.backward_multiply_forward(phi_fft[s].pw_coeffs_spfft(phi_mem, wf::band_index(i)),
                                               veff_vec_[s]->values().at(spfft_mem),
                                               reinterpret_cast<T*>(vphi_.at(spfft_mem)), spfft::ScalingType::Full);
            /* add kinetic energy */
            add_to_hphi(spins__.begin().get(), wf::band_index(i));
        }
    }
    if (vtau_vec_[0] && spins__.size() == 2) {
        wf::Kinetic_density_operator<T> op(spfftk__, *gkvec_fft__);
        std::array<T const*, 4> v;
        for (int j = 0; j < 4; j++) {
            v[j] = vtau_vec_[j]->values().at(memory_t::host);
        }
        for (int i = 0; i < spl_num_wf.local_size(); ++i) {
            auto b = wf::band_index(i);
            op.add_spinor_potential(v, {phi_fft[0].at(memory_t::host, 0, b), phi_fft[1].at(memory_t::host, 0, b)},
                                    {hphi_fft[0].at(memory_t::host, 0, b), hphi_fft[1].at(memory_t::host, 0, b)});
        }
    }
    PROFILE_STOP("sirius::Local_operator::apply_h|bands");
}

// This is full-potential case. Only C2C FFT transformation is considered here.
// TODO: document the data location on input/output
template <typename T>
void
Local_operator<T>::apply_fplapw(fft::spfft_transform_type<T>& spfftk__, std::shared_ptr<fft::Gvec_fft> gkvec_fft__,
                                wf::band_range b__, wf::Wave_functions<T>& phi__, wf::Wave_functions<T>* hphi__,
                                wf::Wave_functions<T>* ophi__, wf::Wave_functions<T>* bzphi__,
                                wf::Wave_functions<T>* bxyphi__)
{
    PROFILE("sirius::Local_operator::apply_h_o");

    ctx_.num_loc_op_applied(b__.size());

    /* assume the location of data on the current processing unit */
    auto spfft_pu = spfftk__.processing_unit();

    auto spfft_mem = fft::spfft_memory_t(spfft_pu);

    auto s0 = wf::spin_index(0);

    wf::Wave_functions_fft<T> phi_fft(gkvec_fft__, phi__, s0, b__, wf::shuffle_to::fft_layout);

    std::array<wf::Wave_functions_fft<T>, 4> wf_fft;
    if (hphi__) {
        wf_fft[0] = wf::Wave_functions_fft<T>(gkvec_fft__, *hphi__, s0, b__, wf::shuffle_to::wf_layout);
    }
    if (ophi__) {
        wf_fft[1] = wf::Wave_functions_fft<T>(gkvec_fft__, *ophi__, s0, b__, wf::shuffle_to::wf_layout);
    }
    if (bzphi__) {
        wf_fft[2] = wf::Wave_functions_fft<T>(gkvec_fft__, *bzphi__, s0, b__, wf::shuffle_to::wf_layout);
    }
    if (bxyphi__) {
        wf_fft[3] = wf::Wave_functions_fft<T>(gkvec_fft__, *bxyphi__, s0, b__, wf::shuffle_to::wf_layout);
    }

    auto pcs = env::print_checksum();

    if (pcs) {
        auto cs = phi__.checksum_pw(spfft_mem, wf::spin_index(0), b__);
        if (phi__.gkvec().comm().rank() == 0) {
            print_checksum("theta_pw", cs, RTE_OUT(std::cout));
        }
    }

    auto spl_num_wf = phi_fft.spl_num_wf();

    /* number of real-space points in the local part of FFT buffer */
    int nr = spfftk__.local_slice_size();

    /* pointer to memory where SpFFT stores real-space data */
    auto spfft_buf = spfftk__.space_domain_data(spfft_pu);

    /* gradient component of the wave-function and the result of its multiplication by a real-space function */
    mdarray<std::complex<T>, 1> buf_pw({gkvec_fft__->count()}, get_memory_pool(ctx_.host_memory_t()));
    mdarray<std::complex<T>, 1> buf_vpw({gkvec_fft__->count()}, get_memory_pool(ctx_.host_memory_t()));
    if (ctx_.processing_unit() == device_t::GPU) {
        buf_pw.allocate(get_memory_pool(memory_t::device));
        buf_vpw.allocate(get_memory_pool(memory_t::device));
    }

    /* real-space function which multiplies the gradient of the wave-function in the kinetic energy term */
    int idx_kin{-1};
    switch (ctx_.valence_relativity()) {
        case relativity_t::iora:
        case relativity_t::zora: {
            /* inverse relative mass */
            idx_kin = v_local_index_t::rm_inv;
            break;
        }
        case relativity_t::none: {
            /* step function */
            idx_kin = v_local_index_t::theta;
            break;
        }
        default: {
            break;
        }
    }

    auto phi_mem = phi_fft.on_device() ? memory_t::device : memory_t::host;

    auto phi_r = buf_rg_.at(spfft_mem);

    for (int j = 0; j < spl_num_wf.local_size(); j++) {
        /* phi(G) -> phi(r) */
        spfftk__.backward(phi_fft.pw_coeffs_spfft(phi_mem, wf::band_index(j)), spfft_pu);

        /* we are going to apply various terms of the Hamiltonian to the wave-function; save wave-function on the
         * real space grid first */

        /* save phi(r); real-space data is complex */
        auto inp = reinterpret_cast<std::complex<T>*>(spfft_buf);
        switch (spfft_pu) {
            case device_t::CPU: {
                std::copy(inp, inp + nr, phi_r);
                break;
            }
            case device_t::GPU: {
                acc::copy(phi_r, inp, nr);
                break;
            }
        }

        if (ophi__) {
            /* multiply phi(r) by step function */
            mul_by_veff(spfftk__, reinterpret_cast<T*>(phi_r), veff_vec_, v_local_index_t::theta, spfft_buf);

            auto mem = wf_fft[1].on_device() ? memory_t::device : memory_t::host;

            /* phi(r) * Theta(r) -> ophi(G) */
            spfftk__.forward(spfft_pu, wf_fft[1].pw_coeffs_spfft(mem, wf::band_index(j)), spfft::ScalingType::Full);
        }

        if (bzphi__) {
            mul_by_veff(spfftk__, reinterpret_cast<T*>(phi_r), veff_vec_, v_local_index_t::v1, spfft_buf);

            auto mem = wf_fft[2].on_device() ? memory_t::device : memory_t::host;

            /* phi(r) * Bz(r) -> bzphi(G) */
            spfftk__.forward(spfft_pu, wf_fft[2].pw_coeffs_spfft(mem, wf::band_index(j)), spfft::ScalingType::Full);
        }

        if (bxyphi__) {
            mul_by_veff(spfftk__, reinterpret_cast<T*>(phi_r), veff_vec_, 2, spfft_buf);

            auto mem = wf_fft[3].on_device() ? memory_t::device : memory_t::host;

            /* phi(r) * (Bx(r) - iBy(r)) -> bxyphi(G) */
            spfftk__.forward(spfft_pu, wf_fft[3].pw_coeffs_spfft(mem, wf::band_index(j)), spfft::ScalingType::Full);
        }

        if (hphi__) {
            mul_by_veff(spfftk__, reinterpret_cast<T*>(phi_r), veff_vec_, v_local_index_t::v0, spfft_buf);

            auto mem = wf_fft[0].on_device() ? memory_t::device : memory_t::host;

            /* phi(r) * Theta(r) * V(r) -> hphi(G) */
            spfftk__.forward(spfft_pu, wf_fft[0].pw_coeffs_spfft(mem, wf::band_index(j)), spfft::ScalingType::Full);

            /* add kinetic energy */
            for (int x : {0, 1, 2}) {
                if (is_host_memory(mem)) {
                    #pragma omp parallel for
                    for (int igloc = 0; igloc < gkvec_fft__->count(); igloc++) {
                        auto gvc = gkvec_fft__->gkvec_cart(igloc);
                        /* \hat P phi = phi(G+k) * (G+k), \hat P is momentum operator */
                        buf_pw[igloc] = phi_fft.pw_coeffs(igloc, wf::band_index(j)) * static_cast<T>(gvc[x]);
                    }
                } else {
                    grad_phi_lapw_gpu(gkvec_fft__->count(), phi_fft.at(mem, 0, wf::band_index(j)),
                                      gkvec_cart_.at(mem, 0, x), buf_pw.at(mem));
                }

                if (idx_kin >= 0) {
                    /* transform Cartesian component of wave-function gradient to real space, multiply by
                     * real-space function and transform back to PW domain */
                    spfftk__.backward_multiply_forward(buf_pw.at(mem), veff_vec_[idx_kin]->values().at(spfft_mem),
                                                       buf_vpw.at(mem), spfft::ScalingType::Full);
                } else {
                    spfftk__.backward(buf_pw.at(mem), spfft_pu);
                    spfftk__.forward(spfft_pu, buf_vpw.at(mem), spfft::ScalingType::Full);
                }
                if (is_host_memory(mem)) {
                    #pragma omp parallel for
                    for (int igloc = 0; igloc < gkvec_fft__->count(); igloc++) {
                        auto gvc = gkvec_fft__->gkvec_cart(igloc);
                        wf_fft[0].pw_coeffs(igloc, wf::band_index(j)) += buf_vpw[igloc] * static_cast<T>(0.5 * gvc[x]);
                    }
                } else {
                    add_to_hphi_lapw_gpu(gkvec_fft__->count(), buf_vpw.at(memory_t::device),
                                         gkvec_cart_.at(memory_t::device, 0, x),
                                         wf_fft[0].at(memory_t::device, 0, wf::band_index(j)));
                }
            } // x
        }
    }
}

// instantiate for supported precision
template class Local_operator<double>;
#ifdef SIRIUS_USE_FP32
template class Local_operator<float>;
#endif
} // namespace sirius
