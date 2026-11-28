/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <exception>
#include <optional>
#include <fmt/format.h>
#include <limits>
#include "core/rte/rte.hpp"
#include "dft/smearing.hpp"
#include "k_point/k_point.hpp"
#include "k_point/k_point_set.hpp"
#include "core/expected.hpp"
#include "symmetry/get_irreducible_reciprocal_mesh.hpp"
#include <iomanip>

namespace sirius {

void
K_point_set::prepare_lapw_ffts(int batch_size__)
{
    if (batch_size__ == lapw_fft_batch_size_) {
        return;
    }
    PROFILE("sirius::K_point_set::prepare_lapw_ffts");
    int max_columns{0};
    for (auto it : spl_num_kpoints_) {
        max_columns = std::max(max_columns, get<double>(it.i)->gkvec_fft().zcol_count());
    }
    auto const& dim = ctx_.fft_coarse_grid();
    std::vector<spfft::Grid> grids;
    for (int i = 0; i < batch_size__; i++) {
        grids.emplace_back(dim[0], dim[1], dim[2], max_columns, SPFFT_PU_HOST, 1);
    }
    std::vector<spfft::Transform> transforms;
    for (auto it : spl_num_kpoints_) {
        auto const& gv = get<double>(it.i)->gkvec_fft();
        transforms.push_back(grids[transforms.size() % batch_size__].create_transform(
                SPFFT_PU_HOST, SPFFT_TRANS_C2C, dim[0], dim[1], dim[2], dim[2], gv.count(), SPFFT_INDEX_TRIPLETS,
                gv.gvec_array().at(memory_t::host)));
    }
    // Transforms retain their grid. Publish the new plans only after all have been created.
    lapw_ffts_           = std::move(transforms);
    lapw_fft_batch_size_ = batch_size__;
}

void
K_point_set::for_each_lapw_fft(int first__, int count__,
                               std::function<void(int, K_point<double>&, spfft::Transform&)> const& visit__) const
{
    RTE_ASSERT(count__ <= lapw_fft_batch_size_);
    std::vector<std::exception_ptr> errors(count__);
    #pragma omp parallel num_threads(count__)
    {
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
        #pragma omp for
        for (int i = 0; i < count__; i++) {
            try {
                int ikloc = first__ + i;
                auto ik   = spl_num_kpoints_.global_index(kp_index_t::local(ikloc));
                visit__(i, *get<double>(ik), lapw_ffts_[ikloc]);
            } catch (...) {
                errors[i] = std::current_exception();
            }
        }
    }
    for (auto const& error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
}

template <typename T, sync_band_t what>
void
K_point_set::sync_band()
{
    PROFILE("sirius::K_point_set::sync_band");
    if (comm().size() == 1) {
        return;
    }

    mdarray<double, 3> data({ctx_.num_bands(), ctx_.num_spinors(), num_kpoints()}, get_memory_pool(memory_t::host),
                            mdarray_label("K_point_set::sync_band.data"));
    data.zero();

    int nb = ctx_.num_bands() * ctx_.num_spinors();
    #pragma omp parallel for
    for (int i = 0; i < spl_num_kpoints_.local_size(); i++) {
        auto ik = spl_num_kpoints_.global_index(kp_index_t::local(i));
        auto kp = this->get<T>(ik);
        switch (what) {
            case sync_band_t::energy: {
                std::copy(&kp->band_energies_(0, 0), &kp->band_energies_(0, 0) + nb, &data(0, 0, ik));
                break;
            }
            case sync_band_t::occupancy: {
                std::copy(&kp->band_occupancies_(0, 0), &kp->band_occupancies_(0, 0) + nb, &data(0, 0, ik));
                break;
            }
        }
    }

    comm().allreduce(data.at(memory_t::host), static_cast<int>(data.size()));

    #pragma omp parallel for
    for (int ik = 0; ik < num_kpoints(); ik++) {
        auto kp = this->get<T>(ik);
        switch (what) {
            case sync_band_t::energy: {
                std::copy(&data(0, 0, ik), &data(0, 0, ik) + nb, &kp->band_energies_(0, 0));
                break;
            }
            case sync_band_t::occupancy: {
                std::copy(&data(0, 0, ik), &data(0, 0, ik) + nb, &kp->band_occupancies_(0, 0));
                break;
            }
        }
    }
}

template void
K_point_set::sync_band<double, sync_band_t::energy>();

template void
K_point_set::sync_band<double, sync_band_t::occupancy>();

#if defined(SIRIUS_USE_FP32)
template void
K_point_set::sync_band<float, sync_band_t::energy>();

template void
K_point_set::sync_band<float, sync_band_t::occupancy>();
#endif

void
K_point_set::create_k_mesh(r3::vector<int> k_grid__, r3::vector<int> k_shift__, int use_symmetry__)
{
    PROFILE("sirius::K_point_set::create_k_mesh");

    int nk;
    mdarray<double, 2> kp;
    std::vector<double> wk;
    if (use_symmetry__) {
        auto result = get_irreducible_reciprocal_mesh(ctx_.unit_cell().symmetry(), k_grid__, k_shift__);
        nk          = std::get<0>(result);
        wk          = std::get<1>(result);
        auto tmp    = std::get<2>(result);
        kp          = mdarray<double, 2>({3, nk});
        for (int i = 0; i < nk; i++) {
            for (int x : {0, 1, 2}) {
                kp(x, i) = tmp[i][x];
            }
        }
    } else {
        nk = k_grid__[0] * k_grid__[1] * k_grid__[2];
        wk = std::vector<double>(nk, 1.0 / nk);
        kp = mdarray<double, 2>({3, nk});

        int ik = 0;
        for (int i0 = 0; i0 < k_grid__[0]; i0++) {
            for (int i1 = 0; i1 < k_grid__[1]; i1++) {
                for (int i2 = 0; i2 < k_grid__[2]; i2++) {
                    kp(0, ik) = double(i0 + k_shift__[0] / 2.0) / k_grid__[0];
                    kp(1, ik) = double(i1 + k_shift__[1] / 2.0) / k_grid__[1];
                    kp(2, ik) = double(i2 + k_shift__[2] / 2.0) / k_grid__[2];
                    ik++;
                }
            }
        }
    }

    for (int ik = 0; ik < nk; ik++) {
        add_kpoint(&kp(0, ik), wk[ik]);
    }

    initialize();
}

void
K_point_set::initialize(std::vector<int> const& counts)
{
    if (this->initialized_) {
        RTE_THROW("K-point set is already initialized");
    }
    PROFILE("sirius::K_point_set::initialize");
    if (comm().size() > this->num_kpoints()) {
        std::stringstream s;
        s << "Number of MPI ranks for k-points is larger than the number of k-points; parallelization is not optimal"
          << std::endl
          << "  number of k-points                   : " << this->num_kpoints() << std::endl
          << "  k-point communicator size            : " << comm().size() << std::endl
          << "  optimal size of k-point communicator : ";
        for (int i = 1; i <= this->num_kpoints(); i++) {
            if (this->num_kpoints() % i == 0) {
                s << i << " ";
            }
        }
        s << std::endl;
        s << "Check if you need to set control.mpi_grid_dims for band parallelization";
        if (ctx_.comm().rank() == 0) {
            RTE_WARNING(s);
        }
    }
    /* distribute k-points along the 1-st dimension of the MPI grid */
    if (counts.empty()) {
        splindex_block<> spl_tmp(num_kpoints(), n_blocks(comm().size()), block_id(comm().rank()));
        spl_num_kpoints_ = splindex_chunk<kp_index_t>(num_kpoints(), n_blocks(comm().size()), block_id(comm().rank()),
                                                      spl_tmp.counts());
    } else {
        spl_num_kpoints_ =
                splindex_chunk<kp_index_t>(num_kpoints(), n_blocks(comm().size()), block_id(comm().rank()), counts);
    }

    for (auto it : spl_num_kpoints_) {
        kpoints_[it.i]->initialize();
#if defined(SIRIUS_USE_FP32)
        kpoints_float_[it.i]->initialize();
#endif
    }

    if (ctx_.verbosity() == 1) {
        RTE_OUT(ctx_.out()) << "number of k-points: " << num_kpoints() << std::endl;
    } else if (ctx_.verbosity() >= 2) {
        this->print_info();
    }
    print_memory_usage(ctx_.out(), FILE_LINE);
    this->initialized_ = true;
}

template <class F>
util::expected<local::efermi_search_t, std::string>
bisection_search(F&& f, double a, double b, double tol, int maxstep = 1000)
{
    double x  = (a + b) / 2;
    double fi = f(x);
    int step{0};
    /* compute fermy energy */
    while (std::abs(fi) >= tol) {
        /* compute total number of electrons */

        if (fi > 0) {
            b = x;
        } else {
            a = x;
        }

        x  = (a + b) / 2.0;
        fi = f(x);

        if (step > maxstep) {
            return util::unexpected(fmt::format("search for chemical potential failed after {} steps", maxstep));
        }
        step++;
    }

    return local::efermi_search_t{.mu = x, .ne_diff = std::abs(fi), .iter = step};
}

/**
 *  Newton minimization to determine the chemical potential.
 *
 *  \param  N       number of electrons as a function of \f$\mu\f$
 *  \param  dN      \f$\partial_\mu N(\mu)\f$
 *  \param  ddN     \f$\partial^2_\mu N(\mu)\f$
 *  \param  mu0     initial guess
 *  \param  ne      target number of electrons
 *  \param  tol     tolerance
 *  \param  maxstep max number of Newton iterations
 */
template <class Nt, class DNt, class D2Nt>
util::expected<local::efermi_search_t, std::string>
newton_minimization_chemical_potential(Nt&& N, DNt&& dN, D2Nt&& ddN, double mu0, double ne, double tol, double tol_ne,
                                       int maxstep = 1000)
{
    // Newton finds the minimum, not necessarily N(mu) == ne, tolerate up to `tol_ne` difference in number of electrons
    // if |N(mu_0) -ne| > tol_ne an error is thrown.
    // const double tol_ne = 1e-10;
    double mu = mu0;
    double alpha{1.0}; // Newton damping
    int iter{0};

    if (double ne_diff = std::abs(N(mu) - ne); ne_diff < tol) {
        return local::efermi_search_t{
                .mu      = mu,
                .ne_diff = ne_diff,
                .iter    = iter,
        };
    }

    while (true) {
        // compute
        double Nf   = N(mu);
        double dNf  = dN(mu);
        double ddNf = ddN(mu);
        /* minimize (N(mu) - ne)^2  */
        // double F = (Nf - ne) * (Nf - ne);
        double dF  = 2 * (Nf - ne) * dNf;
        double ddF = 2 * dNf * dNf + 2 * (Nf - ne) * ddNf;

        if (std::abs(ddF) < 1e-30) {
            std::stringstream s;
            return util::unexpected(
                    "Newton minimization (Fermi energy) failed because 2nd derivative too close to zero!");
        }

        double step = alpha * dF / std::abs(ddF);
        mu          = mu - step;

        if (std::abs(step) < tol || std::abs(Nf - ne) < tol) {
            if (std::abs(Nf - ne) > tol_ne) {
                return util::unexpected("Newton minimization (Fermi energy) got stuck in a local minimum");
            }
            return local::efermi_search_t{
                    .mu      = mu,
                    .ne_diff = std::abs(Nf - ne),
                    .iter    = iter,
            };
        }

        iter++;
        if (iter > maxstep) {
            return util::unexpected(fmt::format("Newton minimization (chemical potential) failed after {} steps\n"
                                                "Target #electrons  :  {}\n"
                                                "Initial guess for μ:  {}\n"
                                                "Current value for μ: {}",
                                                maxstep, ne, mu0, mu));
        }
    }
}

template <typename T>
void
K_point_set::find_band_occupancies_without_empty()
{
    /* this is an insulator, skip search for band occupancies */
    this->band_gap_ = 0;

    double ef = std::numeric_limits<double>::lowest();

    /* determine fermi energy as max occupied band energy. */
    for (int ik = 0; ik < num_kpoints(); ik++) {
        for (int ispn = 0; ispn < ctx_.num_spinors(); ispn++) {
            for (int j = 0; j < ctx_.num_bands(); j++) {
                ef = std::max(ef, this->get<T>(ik)->band_energy(j, ispn));
            }
        }
    }
    for (auto it : spl_num_kpoints_) {
        for (int ispn = 0; ispn < ctx_.num_spinors(); ispn++) {
            #pragma omp parallel for
            for (int j = 0; j < ctx_.num_bands(); j++) {
                this->get<T>(it.i)->band_occupancy(j, ispn, ctx_.max_occupancy());
            }
        }
    }
    energy_fermi_[0] = energy_fermi_[1] = ef;

    this->sync_band<T, sync_band_t::occupancy>();
}

/**
 * Find Fermi energy for fixed magnetization.
 * \param emin   min band energy
 * \param emax   max band energy
 * \return A tuple containing
           - efermi
           - Fermi energy corrections for spin up [0] and down [1]
 */
template <typename T>
std::array<double, 2>
K_point_set::find_efermi_fixed_magn(double emin, double emax)
{
    /* split number of bands between available ranks */
    splindex_block<> splb(ctx_.num_bands(), n_blocks(ctx_.comm_band().size()), block_id(ctx_.comm_band().rank()));
    double const ne_target = ctx_.unit_cell().num_valence_electrons() - ctx_.cfg().parameters().extra_charge();
    double const fixed_mag = ctx_.cfg().parameters().fixed_mag();
    auto f                 = smearing::occupancy(ctx_.smearing(), ctx_.smearing_width());

    std::array<double, 2> occ({(ne_target + fixed_mag) / 2, (ne_target - fixed_mag) / 2});
    std::array<double, 2> efermi;
    auto compute_ne = [&](int ispn, double ef, auto&& f) {
        double ne{0};
        for (auto it : spl_num_kpoints_) {
            double tmp{0};
            #pragma omp parallel for reduction(+ : tmp)
            for (int j = 0; j < splb.local_size(); j++) {
                tmp += f(ef - this->get<T>(it.i)->band_energy(splb.global_index(j), ispn)) * ctx_.max_occupancy();
            }
            ne += tmp * kpoints_[it.i]->weight();
        }
        ctx_.comm().allreduce(&ne, 1);
        return ne;
    };

    for (int ispn = 0; ispn < ctx_.num_spins(); ispn++) {
        auto F      = [&compute_ne, ispn, occ, &f](double x) { return compute_ne(ispn, x, f) - occ[ispn]; };
        auto result = bisection_search(F, emin, emax, 1e-11);
        if (!result) {
            RTE_THROW(result.error());
        }
        efermi[ispn] = result.value().mu;
    }
    return efermi;
}

template <typename T>
local::efermi_search_t
K_point_set::find_efermi_generic(double emin, double emax) const
{
    double const tol{1e-11};

    /* split number of bands between available ranks */
    splindex_block<> splb(ctx_.num_bands(), n_blocks(ctx_.comm_band().size()), block_id(ctx_.comm_band().rank()));
    double const ne_target = ctx_.unit_cell().num_valence_electrons() - ctx_.cfg().parameters().extra_charge();
    /* computes N(ef; f) = \sum_{i,k} f(ef - e_{k,i}) */
    auto compute_ne = [&](double ef, auto&& f) {
        double ne{0};
        for (auto it : spl_num_kpoints_) {
            double tmp{0};
            #pragma omp parallel reduction(+ : tmp)
            for (int ispn = 0; ispn < ctx_.num_spinors(); ispn++) {
                #pragma omp for
                for (int j = 0; j < splb.local_size(); j++) {
                    tmp += f(ef - this->get<T>(it.i)->band_energy(splb.global_index(j), ispn)) * ctx_.max_occupancy();
                }
            }
            ne += tmp * kpoints_[it.i]->weight();
        }
        ctx_.comm().allreduce(&ne, 1);
        return ne;
    };

    /* smearing function */
    switch (ctx_.smearing()) {
        // non-monotic smearing types
        case smearing::smearing_t::cold:
        case smearing::smearing_t::methfessel_paxton: {
            auto fgauss = [&](double x) { return smearing::gaussian::occupancy(x, ctx_.smearing_width()); };
            auto F      = [&compute_ne, ne_target, &fgauss](double x) { return compute_ne(x, fgauss) - ne_target; };
            auto bgauss_init = bisection_search(F, emin, emax, 1e-11);
            if (!bgauss_init) {
                RTE_THROW(bgauss_init.error());
            }
            double efermi_guess             = bgauss_init.value().mu;
            std::function<double(double)> f = smearing::occupancy(ctx_.smearing(), ctx_.smearing_width());
            auto df                         = smearing::delta(ctx_.smearing(), ctx_.smearing_width());
            auto ddf                        = smearing::dxdelta(ctx_.smearing(), ctx_.smearing_width());
            auto N                          = [&](double mu) { return compute_ne(mu, f); };
            auto dN                         = [&](double mu) { return compute_ne(mu, df); };
            auto ddN                        = [&](double mu) { return compute_ne(mu, ddf); };
            auto res_newton = newton_minimization_chemical_potential(N, dN, ddN, efermi_guess, ne_target, tol,
                                                                     ctx_.cfg().settings().tol_ne(), 1000);
            if (res_newton) {
                // Newton search success
                if (ctx_.verbosity() >= 3) {
                    RTE_OUT(ctx_.out()) << "Newton iteration converged after " << res_newton.value().iter << " steps\n";
                }
                return res_newton.value();
            } // use bisection search

            auto bsearch = bisection_search(
                    [&compute_ne, ne_target, &f](double x) { return compute_ne(x, f) - ne_target; }, emin, emax, 1e-11);
            if (!bsearch) {
                RTE_THROW(bsearch.error());
            }
            return bsearch.value();
        }
        // all monotic smearing types
        default: {
            std::function<double(double)> f = smearing::occupancy(ctx_.smearing(), ctx_.smearing_width());
            auto M      = [&compute_ne, ne_target, &f](double x) { return compute_ne(x, f) - ne_target; };
            auto result = bisection_search(M, emin, emax, 1e-11);
            if (!result) {
                RTE_THROW(result.error());
            }
            return result.value();
        }
    }
}

template <typename T>
double
K_point_set::find_band_occupancies()
{
    PROFILE("sirius::K_point_set::find_band_occupancies");

    double ne_diff{0};

    auto band_occ_callback = ctx_.band_occ_callback();
    if (band_occ_callback) {
        band_occ_callback();
        return ne_diff;
    }

    /* target number of electrons */
    const double ne_target = ctx_.unit_cell().num_valence_electrons() - ctx_.cfg().parameters().extra_charge();

    /* this is a special case when there are no empty states */
    if (ctx_.num_mag_dims() != 1 && std::abs(ctx_.num_bands() * ctx_.max_occupancy() - ne_target) < 1e-10) {
        this->find_band_occupancies_without_empty<T>();
        return ne_diff;
    }

    if (ctx_.smearing_width() == 0) {
        RTE_THROW("zero smearing width");
    }

    /* get minimum and maximum band energies */
    auto emin = std::numeric_limits<double>::max();
    auto emax = std::numeric_limits<double>::lowest();

    int nkp_loc = spl_num_kpoints_.local_size();
    #pragma omp parallel for reduction(min : emin) reduction(max : emax)
    for (int ikloc = 0; ikloc < nkp_loc; ikloc++) {
        int ik = spl_num_kpoints_.global_index(kp_index_t::local(ikloc));
        for (int ispn = 0; ispn < ctx_.num_spinors(); ispn++) {
            emin = std::min(emin, this->get<T>(ik)->band_energy(0, ispn));
            emax = std::max(emax, this->get<T>(ik)->band_energy(ctx_.num_bands() - 1, ispn));
        }
    }
    this->comm().allreduce<double, mpi::op_t::min>(&emin, 1);
    this->comm().allreduce<double, mpi::op_t::max>(&emax, 1);

    // Smearing gives the edge levels partial occupations at their eigenvalues.
    // The chemical potential for an empty or full spin channel lies outside them.
    emin -= 64 * ctx_.smearing_width();
    emax += 64 * ctx_.smearing_width();

    /* split number of bands between available ranks */
    splindex_block<> splb(ctx_.num_bands(), n_blocks(ctx_.comm_band().size()), block_id(ctx_.comm_band().rank()));

    if (std::abs(ctx_.cfg().parameters().fixed_mag()) > 1e-10 && ctx_.num_mag_dims() == 1) {
        // collinear case with fixed magenetisation
        energy_fermi_ = this->find_efermi_fixed_magn<T>(emin, emax);
    } else {
        // generic case
        auto res_efermi  = find_efermi_generic<T>(emin, emax);
        energy_fermi_[0] = res_efermi.mu;
        energy_fermi_[1] = res_efermi.mu;
        ne_diff          = res_efermi.ne_diff;
    }
    /* set band occupancies */
    auto f = smearing::occupancy(ctx_.smearing(), ctx_.smearing_width());
    for (auto it : spl_num_kpoints_) {
        for (int ispn = 0; ispn < ctx_.num_spins(); ispn++) {
            #pragma omp parallel for
            for (int j = 0; j < ctx_.num_bands(); j++) {
                auto o = f(this->energy_fermi_[ispn] - this->get<T>(it.i)->band_energy(j, ispn)) * ctx_.max_occupancy();
                this->get<T>(it.i)->band_occupancy(j, ispn, o);
            }
        }
    }

    this->sync_band<T, sync_band_t::occupancy>();

    /* compute band gap */
    band_gap_ = 0.0;

    int nve = static_cast<int>(ne_target + 1e-12);
    if (ctx_.num_spins() == 2 || (std::abs(nve - ne_target) < 1e-12 && nve % 2 == 0)) {
        /* find band gap */
        std::vector<std::pair<double, double>> eband(ctx_.num_bands() * ctx_.num_spinors());

        for (int ispn = 0; ispn < ctx_.num_spinors(); ispn++) {
            #pragma omp for
            for (int j = 0; j < ctx_.num_bands(); j++) {
                std::pair<double, double> eminmax;
                eminmax.first  = std::numeric_limits<double>::max();
                eminmax.second = std::numeric_limits<double>::lowest();

                for (int ik = 0; ik < num_kpoints(); ik++) {
                    eminmax.first  = std::min(eminmax.first, this->get<T>(ik)->band_energy(j, ispn));
                    eminmax.second = std::max(eminmax.second, this->get<T>(ik)->band_energy(j, ispn));
                }

                eband[j + ispn * ctx_.num_bands()] = eminmax;
            }
        }

        std::sort(eband.begin(), eband.end());

        int ist = nve;
        if (ctx_.num_spins() == 1) {
            ist /= 2;
        }

        if (eband[ist].first > eband[ist - 1].second) {
            band_gap_ = eband[ist].first - eband[ist - 1].second;
        }
    }
    return ne_diff;
}

template double
K_point_set::find_band_occupancies<double>();
#if defined(SIRIUS_USE_FP32)
template double
K_point_set::find_band_occupancies<float>();
#endif

template <typename T>
double
K_point_set::valence_eval_sum() const
{
    double eval_sum{0};

    splindex_block<> splb(ctx_.num_bands(), n_blocks(ctx_.comm_band().size()), block_id(ctx_.comm_band().rank()));

    for (auto it : spl_num_kpoints_) {
        auto const& kp = this->get<T>(it.i);
        double tmp{0};
        #pragma omp parallel for reduction(+ : tmp)
        for (int j = 0; j < splb.local_size(); j++) {
            for (int ispn = 0; ispn < ctx_.num_spinors(); ispn++) {
                tmp += kp->band_energy(splb.global_index(j), ispn) * kp->band_occupancy(splb.global_index(j), ispn);
            }
        }
        eval_sum += kp->weight() * tmp;
    }
    ctx_.comm().allreduce(&eval_sum, 1);

    return eval_sum;
}

double
K_point_set::valence_eval_sum() const
{
    if (ctx_.cfg().parameters().precision_wf() == "fp32") {
#if defined(SIRIUS_USE_FP32)
        return this->valence_eval_sum<float>();
#else
        RTE_THROW("not compiled with FP32 support");
        return 0; // make compiled happy
#endif
    } else {
        return this->valence_eval_sum<double>();
    }
}

template <typename T>
double
K_point_set::entropy_sum() const
{
    double s_sum{0};

    double ne_target = ctx_.unit_cell().num_valence_electrons() - ctx_.cfg().parameters().extra_charge();

    bool only_occ = (ctx_.num_mag_dims() != 1 && std::abs(ctx_.num_bands() * ctx_.max_occupancy() - ne_target) < 1e-10);

    if (only_occ) {
        return 0;
    }

    auto f = smearing::entropy(ctx_.smearing(), ctx_.smearing_width());

    splindex_block<> splb(ctx_.num_bands(), n_blocks(ctx_.comm_band().size()), block_id(ctx_.comm_band().rank()));

    for (auto it : spl_num_kpoints_) {
        auto const& kp = this->get<T>(it.i);
        double tmp{0};
        #pragma omp parallel for reduction(+ : tmp)
        for (int j = 0; j < splb.local_size(); j++) {
            for (int ispn = 0; ispn < ctx_.num_spinors(); ispn++) {
                tmp += ctx_.max_occupancy() * f(energy_fermi_[ispn] - kp->band_energy(splb.global_index(j), ispn));
            }
        }
        s_sum += kp->weight() * tmp;
    }
    ctx_.comm().allreduce(&s_sum, 1);

    return s_sum;
}

double
K_point_set::entropy_sum() const
{
    if (ctx_.cfg().parameters().precision_wf() == "fp32") {
#if defined(SIRIUS_USE_FP32)
        return this->entropy_sum<float>();
#else
        RTE_THROW("not compiled with FP32 support");
        return 0; // make compiler happy
#endif
    } else {
        return this->entropy_sum<double>();
    }
}

void
K_point_set::print_info()
{
    mpi::pstdout pout(this->comm());

    if (ctx_.comm().rank() == 0) {
        pout << std::endl;
        pout << "total number of k-points : " << num_kpoints() << std::endl;
        pout << hbar(80, '-') << std::endl;
        pout << std::endl;
        pout << "  ik                vk                    weight  num_gkvec";
        if (ctx_.full_potential()) {
            pout << "   gklo_basis_size";
        }
        pout << std::endl << hbar(80, '-') << std::endl;
    }

    for (auto it : spl_num_kpoints()) {
        int ik = it.i;
        pout << std::setw(4) << ik << ffmt(9, 4) << kpoints_[ik]->vk()[0] << ffmt(9, 4) << kpoints_[ik]->vk()[1]
             << ffmt(9, 4) << kpoints_[ik]->vk()[2] << ffmt(17, 6) << kpoints_[ik]->weight() << std::setw(11)
             << kpoints_[ik]->num_gkvec();

        if (ctx_.full_potential()) {
            pout << std::setw(18) << kpoints_[ik]->gklo_basis_size();
        }
        pout << std::endl;
    }
    RTE_OUT(ctx_.out()) << pout.flush(0);
}

void
K_point_set::save(std::string const& name__) const
{
    if (ctx_.comm().rank() == 0) {
        if (!file_exists(name__)) {
            HDF5_tree(name__, hdf5_access_t::truncate);
        }
        HDF5_tree fout(name__, hdf5_access_t::read_write);
        fout.create_node("K_point_set");
        fout["K_point_set"].write("num_kpoints", num_kpoints());
    }
    ctx_.comm().barrier();
    for (int ik = 0; ik < num_kpoints(); ik++) {
        /* check if this ranks stores the k-point */
        if (ctx_.comm_k().rank() == spl_num_kpoints_.location(typename kp_index_t::global(ik)).ib) {
            this->get<double>(ik)->save(name__, ik);
        }
        /* wait for all */
        ctx_.comm().barrier();
    }
}

void
K_point_set::load(std::string const& name__)
{
    std::optional<HDF5_tree> fin;
    std::vector<int> ikidx(num_kpoints(), -1);
    ctx_.comm().collective_call([&] {
        fin.emplace(name__, hdf5_access_t::read_only);
        auto kset = (*fin)["K_point_set"];
        int num_kpoints_in;
        kset.read("num_kpoints", &num_kpoints_in, 1);
        if (num_kpoints_in != num_kpoints()) {
            RTE_THROW("wrong number of k-points");
        }
        for (int jk = 0; jk < num_kpoints(); jk++) {
            r3::vector<double> vk_in;
            kset[jk].read("vk", &vk_in[0], 3);
            auto ik = this->find_kpoint(vk_in);
            if (ik == -1 || ikidx[ik] != -1) {
                RTE_THROW("wrong index of k-point");
            }
            ikidx[ik] = jk;
        }
    });
    ctx_.comm().collective_call([&] {
        for (auto it : spl_num_kpoints_) {
            this->get<double>(it.i)->load((*fin)["K_point_set"][ikidx[it.i]]);
        }
    });
    this->sync_band<double, sync_band_t::energy>();
    this->sync_band<double, sync_band_t::occupancy>();
}

} // namespace sirius
