/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file generate_d_operator_matrix.hpp
 *
 *  \brief Contains implementation of sirius::Potential::generate_D_operator_matrix method.
 */

#include "potential.hpp"

namespace sirius {

#ifdef SIRIUS_GPU
extern "C" void
mul_veff_with_phase_factors_gpu(int num_atoms__, int num_gvec_loc__, std::complex<double> const* veff__,
                                int const* gvx__, int const* gvy__, int const* gvz__, double const* atom_pos__,
                                double* veff_a__, int ld__, int stream_id__);
#endif

void
Potential::generate_d_mtrx(bool symmetric__)
{
    PROFILE("sirius::Potential::generate_d_mtrx");
    std::vector<Periodic_function<double> const*> fields;
    for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
        fields.push_back(&component(j));
    }
    generate_d_mtrx(fields, d_mtrx_, symmetric__);
    external_uspp_d_mtrx_.clear();
    if (ctx_.cb().external_xc_ && !external_projector_d_mtrx_.empty()) {
        external_uspp_d_mtrx_.resize(unit_cell_.num_atoms());
        bool ultrasoft{false};
        for (int ia = 0; ia < unit_cell_.num_atoms(); ia++) {
            auto const& type = unit_cell_.atom(ia).type();
            ultrasoft |= type.augment() && !type.is_paw();
        }
        if (ultrasoft) {
            xc_potential_->rg().fft_transform(-1);
            std::vector<Periodic_function<double> const*> xc_fields{xc_potential_.get()};
            for (int j = 0; j < ctx_.num_mag_dims(); j++) {
                xc_fields.push_back(&effective_magnetic_field(j));
            }
            for (int ia = 0; ia < unit_cell_.num_atoms(); ia++) {
                int n                     = unit_cell_.atom(ia).mt_basis_size();
                external_uspp_d_mtrx_[ia] = mdarray<double, 3>({n, n, ctx_.num_mag_dims() + 1});
            }
            generate_d_mtrx(xc_fields, external_uspp_d_mtrx_);
            for (int ia = 0; ia < unit_cell_.num_atoms(); ia++) {
                auto const& type = unit_cell_.atom(ia).type();
                auto& local      = external_uspp_d_mtrx_[ia];
                if (!type.augment() || type.is_paw()) {
                    /* remove non-contributing matrices */
                    local = mdarray<double, 3>{};
                    continue;
                }
                for (size_t i = 0; i < local.size(); i++) {
                    local[i] = -local[i];
                }
                add_external_projector_d_mtrx(ia, local);
                for (size_t i = 0; i < local.size(); i++) {
                    d_mtrx_[ia][i] += local[i];
                }
            }
        }
    }
}

void
Potential::add_external_projector_d_mtrx(int ia__, mdarray<double, 3>& result__) const
{
    if (external_projector_d_mtrx_.size() != static_cast<size_t>(unit_cell_.num_atoms())) {
        RTE_THROW("external XC projector matrices are missing for the current potential");
    }
    auto const& x = external_projector_d_mtrx_[ia__];
    if (x.size(0) != result__.size(0) || x.size(1) != result__.size(1) || x.size(2) != result__.size(2)) {
        RTE_THROW("external XC projector matrix components do not match the potential");
    }
    for (int j = 0; j < static_cast<int>(result__.size(1)); j++) {
        for (int k = 0; k < static_cast<int>(result__.size(0)); k++) {
            if (ctx_.num_mag_dims() == 3) {
                for (int s = 0; s < 4; s++) {
                    result__(k, j, s) += x(k, j, s);
                }
            } else {
                result__(k, j, 0) += ctx_.num_spins() == 1 ? x(k, j, 0) : 0.5 * (x(k, j, 0) + x(k, j, 1));
                if (ctx_.num_spins() == 2) {
                    result__(k, j, 1) += 0.5 * (x(k, j, 0) - x(k, j, 1));
                }
            }
        }
    }
}

void
Potential::generate_d_mtrx(std::vector<Periodic_function<double> const*> const& fields__,
                           std::vector<mdarray<double, 3>>& result__, bool symmetric__) const
{
    /* local number of G-vectors */
    int gvec_count = ctx_.gvec().count();
    /* split local number of G-vectors into chunks */
    auto spl_ngv_loc = split_in_blocks(gvec_count, ctx_.cfg().control().gvec_chunk_size());

    auto& mph = get_memory_pool(memory_t::host);
    memory_pool* mpd{nullptr};

    int n_mag_comp{1};

    mdarray<std::complex<double>, 2> veff;
    switch (ctx_.processing_unit()) {
        case device_t::CPU: {
            break;
        }
        case device_t::GPU: {
            mpd        = &get_memory_pool(memory_t::device);
            n_mag_comp = ctx_.num_mag_dims() + 1;
            veff       = mdarray<std::complex<double>, 2>({gvec_count, n_mag_comp}, mph);
            for (int j = 0; j < ctx_.num_mag_dims() + 1; j++) {
                std::copy(&fields__[j]->rg().f_pw_local(0), &fields__[j]->rg().f_pw_local(0) + gvec_count, &veff(0, j));
            }
            veff.allocate(*mpd).copy_to(memory_t::device);
            break;
        }
    }

    /* number of G-vectors in a star for the first one of them */
    std::vector<double> weight;

    for (int iat = 0; iat < unit_cell_.num_atom_types(); iat++) {
        auto& atom_type = unit_cell_.atom_type(iat);
        /* number of beta-projector functions */
        int nbf = atom_type.mt_basis_size();
        /* number of Q_{xi,xi'} components for each G */
        int nqlm = nbf * (nbf + 1) / 2;

        /* trivial case */
        /* in absence of augmentation charge D-matrix is zero */
        if (!atom_type.augment()) {
            for (int i = 0; i < atom_type.num_atoms(); i++) {
                auto ia = atom_type.atom_id(i);
                result__[ia].zero();
            }
            continue;
        }

        int const max_ng = spl_ngv_loc[0];

        mdarray<double, 3> d_tmp({nqlm, atom_type.num_atoms(), ctx_.num_mag_dims() + 1}, mph);
        mdarray<double, 3> veff_a;
        mdarray<double, 2> qpw;

        switch (ctx_.processing_unit()) {
            case device_t::CPU: {
                int na = atom_type.num_atoms();
                int nv = ctx_.num_mag_dims() + 1;
                auto const& sum  = ctx_.augmentation_op(iat).sum();
                bool const stars = symmetric__ && sum.has_stars();
                if (stars && weight.empty()) {
                    auto const& table = *ctx_.symmetry_stars();
                    weight.resize(gvec_count, 0);
                    for (int k = 0; k < table.num_stars(); k++) {
                        weight[table.star_gvec()[k]] = table.star_size(k);
                    }
                }
                sum.sum_gvec(
                        [&](int n, int const* igloc, std::complex<double>* v) {
                            std::vector<double> phase(2 * n);
                            double* re = phase.data();
                            double* im = phase.data() + n;
                            for (int i = 0; i < na; i++) {
                                /* V(G) * exp(i * G * r_{alpha}) */
                                ctx_.gvec_phase_factors(atom_type.atom_id(i), n, igloc, re, im);
                                if (stars) {
                                    #pragma omp simd
                                    for (int j = 0; j < n; j++) {
                                        re[j] *= weight[igloc[j]];
                                        im[j] *= weight[igloc[j]];
                                    }
                                }
                                for (int iv = 0; iv < nv; iv++) {
                                    auto const* f = reinterpret_cast<double const*>(&fields__[iv]->rg().f_pw_local(0));
                                    auto* vj      = reinterpret_cast<double*>(v + i + na * iv);
                                    #pragma omp simd
                                    for (int j = 0; j < n; j++) {
                                        double a                = f[2 * igloc[j]];
                                        double b                = f[2 * igloc[j] + 1];
                                        vj[2 * na * nv * j]     = a * re[j] - b * im[j];
                                        vj[2 * na * nv * j + 1] = a * im[j] + b * re[j];
                                    }
                                }
                            }
                        },
                        d_tmp, stars);
                break;
            }
            case device_t::GPU: {
                d_tmp.allocate(*mpd).zero(memory_t::device);
                veff_a = mdarray<double, 3>({max_ng * 2, atom_type.num_atoms(), n_mag_comp}, mph);
                veff_a.allocate(*mpd);
                qpw = mdarray<double, 2>({nqlm, 2 * max_ng}, *mpd, mdarray_label("qpw"));
                break;
            }
        }

        print_memory_usage(ctx_.out(), FILE_LINE);

        int g_begin{0};
        /* loop over blocks of G-vectors */
        for (auto ng : spl_ngv_loc) {
            /* work on the block of the local G-vectors */
            switch (ctx_.processing_unit()) {
                case device_t::CPU: {
                    /* done above */
                    break;
                }
                case device_t::GPU: {
                    acc::copyin(qpw.at(memory_t::device),
                                ctx_.augmentation_op(iat).q_pw().at(memory_t::host, 0, 2 * g_begin), 2 * ng * nqlm);
                    for (int iv = 0; iv < ctx_.num_mag_dims() + 1; iv++) {
#if defined(SIRIUS_GPU)
                        mul_veff_with_phase_factors_gpu(atom_type.num_atoms(), ng,
                                                        veff.at(memory_t::device, g_begin, iv),
                                                        ctx_.gvec_coord().at(memory_t::device, g_begin, 0),
                                                        ctx_.gvec_coord().at(memory_t::device, g_begin, 1),
                                                        ctx_.gvec_coord().at(memory_t::device, g_begin, 2),
                                                        ctx_.unit_cell().atom_coord(iat).at(memory_t::device),
                                                        veff_a.at(memory_t::device, 0, 0, iv), max_ng, 1 + iv);

                        la::wrap(la::lib_t::gpublas)
                                .gemm('N', 'N', nqlm, atom_type.num_atoms(), 2 * ng, &la::constant<double>::one(),
                                      qpw.at(memory_t::device), qpw.ld(), veff_a.at(memory_t::device, 0, 0, iv),
                                      veff_a.ld(), &la::constant<double>::one(), d_tmp.at(memory_t::device, 0, 0, iv),
                                      d_tmp.ld(), acc::stream_id(1 + iv));
#endif
                    } // iv
                    break;
                }
            }

            g_begin += ng;
        }

        if (ctx_.processing_unit() == device_t::GPU) {
            d_tmp.copy_to(memory_t::host);
        }

        for (int iv = 0; iv < ctx_.num_mag_dims() + 1; iv++) {
            if (ctx_.gvec().reduced()) {
                for (int i = 0; i < atom_type.num_atoms(); i++) {
                    for (int j = 0; j < nqlm; j++) {
                        d_tmp(j, i, iv) *= 2;
                    }
                }
                if (comm_.rank() == 0) {
                    /* Q(G=0) */
                    std::vector<double> q0(nqlm);
                    for (int xi2 = 0; xi2 < nbf; xi2++) {
                        for (int xi1 = 0; xi1 <= xi2; xi1++) {
                            q0[packed_index(xi1, xi2)] =
                                    ctx_.augmentation_op(iat).q_mtrx(xi1, xi2) / unit_cell_.omega();
                        }
                    }
                    for (int i = 0; i < atom_type.num_atoms(); i++) {
                        for (int j = 0; j < nqlm; j++) {
                            d_tmp(j, i, iv) -= fields__[iv]->rg().f_pw_local(0).real() * q0[j];
                        }
                    }
                }
            }

            /* sum from all ranks */
            comm_.allreduce(d_tmp.at(memory_t::host, 0, 0, iv), nqlm * atom_type.num_atoms());
        }

        if (env::print_checksum()) {
            print_checksum("d_tmp", d_tmp.checksum(), this->ctx_.out());
        }

        for (int iv = 0; iv < ctx_.num_mag_dims() + 1; iv++) {
            if (env::print_checksum()) {
                for (int i = 0; i < atom_type.num_atoms(); i++) {
                    std::stringstream s;
                    s << "D_mtrx_val(atom_t" << iat << "_i" << i << "_c" << iv << ")";
                    auto cs = mdarray<double, 1>({nbf * (nbf + 1) / 2}, &d_tmp(0, i, iv)).checksum();
                    print_checksum(s.str(), cs, this->ctx_.out());
                }
            }

            #pragma omp parallel for schedule(static)
            for (int i = 0; i < atom_type.num_atoms(); i++) {
                int ia = atom_type.atom_id(i);

                for (int xi2 = 0; xi2 < nbf; xi2++) {
                    for (int xi1 = 0; xi1 <= xi2; xi1++) {
                        int idx12 = xi2 * (xi2 + 1) / 2 + xi1;
                        /* D-matix is symmetric */
                        result__[ia](xi1, xi2, iv) = result__[ia](xi2, xi1, iv) =
                                d_tmp(idx12, i, iv) * unit_cell_.omega();
                    }
                }
            }
        } // iv
    } // iat
}

} // namespace sirius
