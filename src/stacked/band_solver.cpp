/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file band_solver.cpp
 *
 *  \brief Block Davidson solver which advances all band problems (crystal, k-point, spin) together.
 *
 *  The method for one problem. The basis phi is S-orthonormal. For each basis function only phi, the local part of
 *  H|phi> and the projections <p|phi> are stored; everything else follows from small matrices:
 *    <phi|S|phi'> = <phi|phi'> + <phi|p> Q <p|phi'>     <phi|H|phi'> = <phi|Hloc phi'> + <phi|p> D <p|phi'>
 *    residual     = Hloc phi z - e phi z + |p> (D - e Q) <p|phi> z
 *  so projectors are applied once to get <p|phi> and once per residual, S|phi> is never needed, and new functions are
 *  completely orthogonalized before the Hamiltonian is applied.
 *
 *  All problems go through the same steps in lockstep. A problem has its own size of subspace, number of locked bands,
 *  restarts and convergence; when it is finished its memory is given to a problem which still waits. Nothing in one
 *  problem depends on the others, so the result does not depend on the batch.
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <deque>
#include <limits>
#include <list>
#include <map>
#include <set>
#include "context/simulation_context.hpp"
#include "stacked/crystal_bands_impl.hpp"
#include "stacked/failed_matrix.hpp"

namespace sirius::stacked {

namespace {

using Impl = Crystal_bands::Impl;

/// Same pseudo-random numbers as random<double>(), but without a global state.
class Random
{
  private:
    uint32_t a_;

  public:
    explicit Random(uint32_t seed__ = 123456)
        : a_{seed__}
    {
    }

    double
    operator()()
    {
        a_ = (a_ ^ 61) ^ (a_ >> 16);
        a_ = a_ + (a_ << 3);
        a_ = a_ ^ (a_ >> 4);
        a_ = a_ * 0x27d4eb2d;
        a_ = a_ ^ (a_ >> 15);
        return static_cast<double>(a_) / std::numeric_limits<uint32_t>::max();
    }
};

/* Work arrays start at a multiple of 64 bytes. */
inline size_t
align(size_t n__)
{
    return (n__ + 3) / 4 * 4;
}

/// Sizes and offsets (in complex numbers) of work arrays of one problem.
struct Work_layout
{
    /* maximum size of the subspace */
    int cap{0};
    /* maximum number of functions added at once */
    int block{0};
    size_t phi{0};
    size_t hloc{0};
    size_t bphi{0};
    size_t hmlt{0};
    size_t evec{0};
    size_t gram{0};
    size_t tmp1{0};
    size_t tmp2{0};
    size_t small1{0};
    size_t small2{0};
    size_t small3{0};
    size_t rot{0};
    size_t diag{0};
    size_t total{0};

    Work_layout() = default;

    /* extra__ - room for residuals behind the full subspace; iterate__ - residuals are needed at all */
    Work_layout(Problem_size s__, int cap__, int block__, bool iterate__)
        : cap{cap__}
        , block{block__}
    {
        auto add = [&](size_t& offset, size_t rows, size_t cols) {
            offset = total;
            total += align(rows * cols);
        };
        size_t extra = iterate__ ? block : 0;
        add(phi, s__.m, cap + extra);
        add(hloc, s__.m, cap);
        add(bphi, s__.np, cap);
        add(hmlt, cap, cap);
        add(evec, cap, cap);
        add(gram, cap, block);
        add(tmp1, s__.m, block);
        add(small1, s__.np, block);
        add(small2, s__.np, block);
        if (iterate__) {
            add(tmp2, s__.m, block);
            add(small3, s__.np, block);
            add(rot, cap, block);
            add(diag, block, block);
        }
    }
};

inline int
subspace_capacity(Simulation_context const& ctx__, Problem_size s__)
{
    return std::min(std::max(2, ctx__.cfg().iterative_solver().subspace_size()) * s__.nb, s__.m);
}

/// First-fit allocator inside of one block of device memory.
class Arena
{
  private:
    Device_array<complex_t> data_;
    /* offset and size of free regions */
    std::map<size_t, size_t> free_;

  public:
    Arena(Backend& backend__, size_t size__)
        : data_(backend__, size__)
    {
        free_[0] = size__;
    }

    size_t
    size() const
    {
        return data_.size();
    }

    complex_t*
    allocate(size_t n__)
    {
        for (auto it = free_.begin(); it != free_.end(); it++) {
            if (it->second >= n__) {
                size_t offset = it->first;
                size_t rest   = it->second - n__;
                free_.erase(it);
                if (rest) {
                    free_[offset + n__] = rest;
                }
                return data_.data() + offset;
            }
        }
        return nullptr;
    }

    void
    deallocate(complex_t* ptr__, size_t n__)
    {
        auto it = free_.emplace(ptr__ - data_.data(), n__).first;
        /* merge with neighbours */
        auto next = std::next(it);
        if (next != free_.end() && it->first + it->second == next->first) {
            it->second += next->second;
            free_.erase(next);
        }
        if (it != free_.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second == it->first) {
                prev->second += it->second;
                free_.erase(it);
            }
        }
    }
};

/// One k-point of a crystal: band problems which share projectors.
struct Problem;
struct Task;

struct Group
{
    Impl* c{nullptr};
    Band_request* req{nullptr};
    Task* task{nullptr};
    /* starting functions only: the subspace is diagonalized once */
    bool init{false};
    int ik{0};
    Problem_size size;
    Work_layout layout;
    /* size of the memory in complex numbers */
    size_t num_elements{0};
    complex_t* memory{nullptr};
    Arena* arena{nullptr};
    complex_t* projectors{nullptr};
    std::vector<Problem*> problems;
    int num_active{0};
    /* how often there was no memory for it */
    int num_skipped{0};
};

/// State of one band problem.
struct Problem
{
    Group* g{nullptr};
    int ispn{0};

    /* size of the subspace, number of locked bands, number of functions which are being added */
    int N{0};
    int L{0};
    int n{0};
    /* index of the iteration */
    int step{0};
    int num_h{0};
    int num_unconverged{0};
    bool converged{false};
    bool done{false};
    std::vector<double> eval;
    std::vector<double> eval_old;
    std::vector<double> tol;

    /* for this round: bands for which residuals are computed, positions of residuals which are kept, restart */
    std::vector<int> sel;
    std::vector<int> keep;
    bool restart{false};
    int num_lockable{0};
    /* orthogonalization */
    int num_pass{0};
    bool again{false};
    /* new functions are known to be orthonormal, and their projections are known too */
    bool orthonormal{false};
    int num_fill{0};
    size_t exchange{0};

    complex_t* phi{nullptr};
    complex_t* hloc{nullptr};
    complex_t* bphi{nullptr};
    complex_t* hmlt{nullptr};
    complex_t* evec{nullptr};
    complex_t* gram{nullptr};
    complex_t* tmp1{nullptr};
    complex_t* tmp2{nullptr};
    complex_t* small1{nullptr};
    complex_t* small2{nullptr};
    complex_t* small3{nullptr};
    complex_t* rot{nullptr};
    complex_t* diag{nullptr};

    int m{0};
    int np{0};
    int nb{0};
    int cap{0};

    bool
    failed() const
    {
        return !g->req->error.empty();
    }

    void
    fail(std::string const& text__)
    {
        if (!failed()) {
            auto vk = g->c->k[g->ik].kp->vk();
            std::stringstream s;
            s << text__ << " (k-point " << vk[0] << " " << vk[1] << " " << vk[2] << ", spin " << ispn << ")";
            g->req->error = s.str();
        }
    }

    complex_t*
    phi_col(int j__) const
    {
        return phi + static_cast<size_t>(m) * j__;
    }

    complex_t*
    hloc_col(int j__) const
    {
        return hloc + static_cast<size_t>(m) * j__;
    }

    complex_t*
    bphi_col(int j__) const
    {
        return bphi + static_cast<size_t>(np) * j__;
    }
};

using Problems = std::vector<Problem*>;

/// All band problems of one request.
struct Task
{
    Band_request* req{nullptr};
    bool init{false};
    std::deque<Group> groups;
    std::deque<Problem> problems;
    /* groups which are not finished */
    int num_left{0};
};

inline Gemm_job
make_gemm(char op_a__, char op_b__, int m__, int n__, int k__, complex_t alpha__, complex_t const* a__, int lda__,
          complex_t const* b__, int ldb__, complex_t beta__, complex_t* c__, int ldc__)
{
    return {op_a__, op_b__, m__, n__, k__, alpha__, a__, lda__, b__, ldb__, beta__, c__, ldc__};
}

inline Copy_job
make_copy(int m__, complex_t const* src__, int ld_src__, int n__, complex_t* dst__, int ld_dst__)
{
    Copy_job j;
    j.m      = m__;
    j.src    = src__;
    j.ld_src = ld_src__;
    j.dst    = dst__;
    j.ld_dst = ld_dst__;
    j.col.resize(n__);
    for (int i = 0; i < n__; i++) {
        j.col[i] = i;
    }
    return j;
}

/// Runs lists of problems through the steps of the method.
class Stacked_solver
{
  private:
    Backend& b_;
    /* requests come and go all the time, otherwise all are known at the start */
    bool open_{false};
    std::list<Task> tasks_;
    std::deque<Group*> waiting_;
    /* problems which already have a subspace */
    Problems active_;
    /* memory for the work arrays; the free memory can be in pieces between arrays of crystals */
    std::vector<std::unique_ptr<Arena>> arena_;
    std::vector<Band_request*> finished_;
    /* small numbers of all problems, exchanged with the device in one call */
    Device_array<complex_t> exchange_;
    std::vector<complex_t> exchange_host_;

    static void
    drop_failed(Problems& list__)
    {
        list__.erase(std::remove_if(list__.begin(), list__.end(), [](Problem* p) { return p->failed(); }),
                     list__.end());
    }

    /// Reserve n(p) numbers for each problem.
    template <typename F>
    void
    set_exchange(Problems const& list__, F&& n__)
    {
        size_t offset{0};
        for (auto p : list__) {
            p->exchange = offset;
            offset += n__(p);
        }
        exchange_host_.resize(offset);
        if (offset > exchange_.size()) {
            exchange_.reset();
            exchange_ = Device_array<complex_t>(b_, offset + offset / 2);
        }
    }

    void
    download_exchange()
    {
        b_.copy_to_host(exchange_host_.data(), exchange_.data(), exchange_host_.size() * sizeof(complex_t));
    }

    void
    upload_exchange()
    {
        b_.copy_to_device(exchange_.data(), exchange_host_.data(), exchange_host_.size() * sizeof(complex_t));
    }

    /// Compute projections of new functions and their overlap with the subspace and between each other.
    /** On exit gram(0:N, :) = O = <phi|S|new>, gram(N:N+n, :) = M = <new|S|new> - O^H O. If get_norm is true, the norms
     *  <new_j|S|new_j> are copied to the exchange buffer. */
    void
    overlap(Problems const& list__, bool get_norm__)
    {
        std::vector<Gemm_job> project, pass1, pass2, inner, inner_q, schur;
        std::vector<Copy_job> copy;
        for (auto p : list__) {
            auto& c = *p->g->c;
            auto X  = p->phi_col(p->N);
            auto bX = p->bphi_col(p->N);
            projection_jobs(c, p->g->ik, p->g->projectors, p->n, X, bX, p->np, project);
            inner.push_back(
                    make_gemm('C', 'N', p->N + p->n, p->n, p->m, 1.0, p->phi, p->m, X, p->m, 0.0, p->gram, p->cap));
            if (c.has_q && p->np) {
                coupling_jobs(c, p->g->ik, p->ispn, true, p->n, bX, p->np, p->small1, p->np, pass1, pass2);
                inner_q.push_back(make_gemm('C', 'N', p->N + p->n, p->n, p->np, 1.0, p->bphi, p->np, p->small1, p->np,
                                            1.0, p->gram, p->cap));
            }
            auto M = p->gram + p->N;
            if (p->N) {
                schur.push_back(
                        make_gemm('C', 'N', p->n, p->n, p->N, -1.0, p->gram, p->cap, p->gram, p->cap, 1.0, M, p->cap));
            }
            if (get_norm__) {
                copy.push_back(make_copy(1, M, p->cap + 1, p->n, exchange_.data() + p->exchange, 1));
            }
        }
        b_.gemm(project);
        if (!inner_q.empty()) {
            b_.gemm(pass1);
            if (!pass2.empty()) {
                b_.gemm(pass2);
            }
        }
        b_.gemm(inner);
        if (!inner_q.empty()) {
            b_.gemm(inner_q);
        }
        if (get_norm__) {
            b_.copy(copy);
        }
        if (!schur.empty()) {
            b_.gemm(schur);
        }
    }

    /// Remember for each crystal how many of its matrices were not solved at once.
    static void
    count_repeated(Problems const& list__, std::vector<Heevd_job> const& jobs__)
    {
        for (size_t i = 0; i < jobs__.size(); i++) {
            auto& req = *list__[i]->g->req;
            req.num_eig_repeated += jobs__[i].num_repeated > 0;
            req.num_eig_host += jobs__[i].num_repeated > 1;
        }
    }

    /// Cholesky factorization of the overlap has failed: find the independent directions in new functions.
    void
    remove_dependent(Problems const& list__)
    {
        this->overlap(list__, false);
        std::vector<Heevd_job> jobs;
        for (auto p : list__) {
            Heevd_job j;
            j.n   = p->n;
            j.a   = p->gram + p->N;
            j.lda = p->cap;
            jobs.push_back(j);
        }
        b_.heevd(jobs);
        count_repeated(list__, jobs);
        std::vector<Gemm_job> project, rotate;
        std::vector<Copy_job> copy;
        for (size_t i = 0; i < jobs.size(); i++) {
            auto p     = list__[i];
            auto& eval = jobs[i].eval;
            if (jobs[i].info || !std::all_of(eval.begin(), eval.end(), [](double e) { return std::isfinite(e); })) {
                p->fail("failed to diagonalize the overlap matrix of basis functions: " + jobs[i].message);
                continue;
            }
            double max_norm{0};
            for (int j = 0; j < p->n; j++) {
                max_norm = std::max(max_norm, exchange_host_[p->exchange + j].real());
            }
            if (eval[0] < -1e-8 * max_norm) {
                std::stringstream s;
                s << "S-operator is not positive definite, lowest eigen-value of the overlap matrix: " << eval[0];
                p->fail(s.str());
                continue;
            }
            int first{0};
            while (first < p->n && !(eval[first] > 1e-12 * max_norm)) {
                first++;
            }
            auto X = p->phi_col(p->N);
            if (p->N) {
                project.push_back(
                        make_gemm('N', 'N', p->m, p->n, p->N, -1.0, p->phi, p->m, p->gram, p->cap, 1.0, X, p->m));
            }
            int n1 = p->n - first;
            rotate.push_back(make_gemm('N', 'N', p->m, n1, p->n, 1.0, X, p->m,
                                       p->gram + p->N + static_cast<size_t>(p->cap) * first, p->cap, 0.0, p->tmp1,
                                       p->m));
            copy.push_back(make_copy(p->m, p->tmp1, p->m, n1, X, p->m));
            p->n = n1;
        }
        b_.gemm(project);
        b_.gemm(rotate);
        b_.copy(copy);
    }

    /// Make new functions S-orthonormal to the subspace and to each other; the number of functions can become smaller.
    void
    orthonormalize(Problems const& list__)
    {
        const int max_pass{8};
        /* The loss of orthogonality is of the order of the machine precision divided by the square of this number.
           It is the smallest part of a function which may remain after the components along all previous functions
           are removed; if less is left, orthogonalization is repeated. */
        const double min_ratio{0.03};

        Problems todo;
        for (auto p : list__) {
            p->num_pass = 0;
            if (p->n && !p->orthonormal) {
                todo.push_back(p);
            }
        }
        while (!todo.empty()) {
            set_exchange(todo, [](Problem* p) { return 2 * p->n; });
            this->overlap(todo, true);

            std::vector<Potrf_job> potrf;
            std::vector<Copy_job> copy;
            for (auto p : todo) {
                auto M = p->gram + p->N;
                Potrf_job j;
                j.n   = p->n;
                j.a   = M;
                j.lda = p->cap;
                potrf.push_back(j);
                copy.push_back(make_copy(1, M, p->cap + 1, p->n, exchange_.data() + p->exchange + p->n, 1));
            }
            b_.potrf(potrf);
            b_.copy(copy);
            download_exchange();

            std::vector<Gemm_job> project;
            std::vector<Trsm_job> trsm;
            Problems dependent;
            for (size_t i = 0; i < todo.size(); i++) {
                auto p     = todo[i];
                auto norm2 = exchange_host_.data() + p->exchange;
                auto diag  = norm2 + p->n;
                p->num_pass++;
                p->again = false;
                double max_norm{0};
                double min_norm{0};
                bool finite{true};
                for (int j = 0; j < p->n; j++) {
                    finite   = finite && std::isfinite(norm2[j].real());
                    max_norm = std::max(max_norm, norm2[j].real());
                    min_norm = std::min(min_norm, norm2[j].real());
                }
                if (!finite) {
                    p->fail("wave-functions contain infinite numbers or NaNs");
                    continue;
                }
                if (min_norm < -1e-8 * max_norm) {
                    p->fail("S-operator is not positive definite");
                    continue;
                }
                if (p->num_pass == max_pass) {
                    p->fail("failed to orthogonalize basis functions");
                    continue;
                }
                double ratio{1};
                for (int j = 0; j < p->n && potrf[i].info == 0; j++) {
                    double r = diag[j].real() / std::sqrt(norm2[j].real());
                    /* also catches NaN */
                    ratio = (r < ratio) ? r : (std::isfinite(r) ? ratio : 0);
                }
                if (potrf[i].info || ratio < 1e-7) {
                    dependent.push_back(p);
                    p->again = true;
                    continue;
                }
                p->again = ratio < min_ratio || (p->num_pass == 1 && p->g->c->settings.extra_ortho);
                auto X  = p->phi_col(p->N);
                auto bX = p->bphi_col(p->N);
                if (p->N) {
                    project.push_back(
                            make_gemm('N', 'N', p->m, p->n, p->N, -1.0, p->phi, p->m, p->gram, p->cap, 1.0, X, p->m));
                }
                trsm.push_back({p->m, p->n, p->gram + p->N, p->cap, X, p->m});
                /* otherwise projections are computed again */
                if (!p->again && p->np) {
                    if (p->N) {
                        project.push_back(make_gemm('N', 'N', p->np, p->n, p->N, -1.0, p->bphi, p->np, p->gram, p->cap,
                                                    1.0, bX, p->np));
                    }
                    trsm.push_back({p->np, p->n, p->gram + p->N, p->cap, bX, p->np});
                }
            }
            if (!project.empty()) {
                b_.gemm(project);
            }
            if (!trsm.empty()) {
                b_.trsm(trsm);
            }
            drop_failed(dependent);
            if (!dependent.empty()) {
                this->remove_dependent(dependent);
            }
            todo.erase(std::remove_if(todo.begin(), todo.end(),
                                      [](Problem* p) { return p->failed() || !p->again || p->n == 0; }),
                       todo.end());
        }
    }

    /// Fill the place of new functions with pseudo-random numbers.
    void
    random_functions(Problem& p__)
    {
        auto& kd = p__.g->c->k[p__.g->ik];
        std::vector<complex_t> x(static_cast<size_t>(p__.m) * p__.n);
        Random random(123456 + 7919 * p__.num_fill);
        for (int j = 0; j < p__.n; j++) {
            for (int s = 0; s < p__.g->c->num_sc; s++) {
                for (int ig = 0; ig < kd.ngk; ig++) {
                    double ekin = 0.5 * kd.kp->gkvec().gkvec_cart(gvec_index_t::local(ig)).length2();
                    double re   = random() - 0.5;
                    double im   = random() - 0.5;
                    x[ig + kd.ngk * s + static_cast<size_t>(p__.m) * j] = complex_t(re, im) / (1 + ekin * ekin);
                }
            }
        }
        b_.copy_to_device(p__.phi_col(p__.N), x.data(), x.size() * sizeof(complex_t));
    }

    /// State of a problem after a failure of the Hamiltonian matrix: where are the numbers which are not finite?
    std::string
    describe(Problem const& p__, size_t stack__)
    {
        std::stringstream s;
        s << "step " << p__.step << ", subspace " << p__.N << ", locked " << p__.L << ", plane-waves " << p__.m
          << ", problems in the stack " << stack__;
        auto count = [&](char const* name, complex_t const* ptr, int ld, int rows, int first, int last, bool upper) {
            if (rows == 0 || last <= first) {
                return;
            }
            std::vector<complex_t> x(static_cast<size_t>(ld) * (last - first - 1) + rows);
            b_.copy_to_host(x.data(), ptr + static_cast<size_t>(ld) * first, x.size() * sizeof(complex_t));
            size_t n{0};
            std::set<int> r, c;
            for (int j = first; j < last; j++) {
                for (int i = 0; i < (upper ? j + 1 : rows); i++) {
                    auto z = x[i + static_cast<size_t>(ld) * (j - first)];
                    if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) {
                        n++;
                        r.insert(i);
                        c.insert(j);
                    }
                }
            }
            if (n) {
                s << "; " << name << ": " << n << " bad numbers in " << r.size() << " rows from " << *r.begin()
                  << " to " << *r.rbegin() << " and " << c.size() << " columns from " << *c.begin() << " to "
                  << *c.rbegin();
            } else {
                s << "; " << name << " is finite";
            }
        };
        try {
            auto H = p__.hmlt + p__.L + static_cast<size_t>(p__.cap) * p__.L;
            count("H", H, p__.cap, p__.N - p__.L, 0, p__.N - p__.L, true);
            count("phi", p__.phi, p__.m, p__.m, 0, p__.N, false);
            count("H_loc|phi>", p__.hloc, p__.m, p__.m, 0, p__.N, false);
            count("<beta|phi>", p__.bphi, p__.np, p__.np, 0, p__.N, false);
        } catch (std::exception const& e) {
            s << "; " << e.what();
        }
        return s.str();
    }

    /// What happens if the matrix which has failed is solved again: alone, in the same stack and on the host?
    /** The matrices of the subspace are still there, only their copies were destroyed. Nothing else is changed. */
    std::string
    solve_again(Problems const& list__, Problem const* failed__)
    {
        std::stringstream s;
        auto source = [](Problem const& p) { return p.hmlt + p.L + static_cast<size_t>(p.cap) * p.L; };
        auto run    = [&](Problems const& list) {
            size_t total{0};
            for (auto p : list) {
                total += align(static_cast<size_t>(p->N - p->L) * (p->N - p->L));
            }
            Device_array<complex_t> a(b_, total);
            std::vector<Copy_job> copy;
            std::vector<Heevd_job> jobs;
            total = 0;
            for (auto p : list) {
                int const n = p->N - p->L;
                Heevd_job j;
                j.n = j.lda = n;
                j.a         = a.data() + total;
                total += align(static_cast<size_t>(n) * n);
                copy.push_back(make_copy(n, source(*p), p->cap, n, j.a, n));
                jobs.push_back(j);
            }
            b_.copy(copy);
            b_.heevd(jobs);
            int num_failed{0};
            for (size_t i = 0; i < list.size(); i++) {
                num_failed += jobs[i].info != 0;
                if (list[i] == failed__) {
                    s << (jobs[i].info ? "fails again (" + jobs[i].message + ")" : std::string("works"));
                }
            }
            s << ", " << num_failed << " of " << list.size() << " fail";
        };
        auto guarded = [&](char const* name, auto&& f) {
            s << "; " << name << ": ";
            try {
                f();
            } catch (std::exception const& e) {
                s << e.what();
            }
        };
        s << "solved again";
        guarded("alone", [&]() { run({const_cast<Problem*>(failed__)}); });
        guarded("the same stack", [&]() { run(list__); });
        int const n = failed__->N - failed__->L;
        std::vector<complex_t> h(static_cast<size_t>(n) * n);
        guarded("on the host", [&]() {
            Device_array<complex_t> a(b_, h.size());
            b_.copy({make_copy(n, source(*failed__), failed__->cap, n, a.data(), n)});
            a.download(h.data());
            auto x = h;
            std::vector<Heevd_job> job(1);
            job[0].n = job[0].lda = n;
            job[0].a              = x.data();
            make_backend("cpu")->heevd(job);
            if (job[0].info) {
                s << "fails, " << job[0].message;
            } else {
                s << "works, eigen-values from " << job[0].eval.front() << " to " << job[0].eval.back();
            }
        });
        auto file = save_failed_matrix(h, n, "upper triangle is used; " + s.str());
        if (!file.empty()) {
            s << "; saved as " << file.substr(file.rfind('/') + 1);
        }
        return s.str();
    }

    /// Add new functions, stored behind the subspace, to the subspace and diagonalize the Hamiltonian in it.
    void
    expand(Problems list__)
    {
        Problems todo = list__;
        for (auto p : todo) {
            p->num_fill = 0;
        }
        while (!todo.empty()) {
            this->orthonormalize(todo);
            drop_failed(todo);

            /* apply Hamiltonian and extend its matrix */
            std::vector<Local_job> local;
            std::vector<Gemm_job> pass1, pass2, inner, inner_d;
            for (auto p : todo) {
                if (!p->n) {
                    continue;
                }
                auto& c     = *p->g->c;
                auto X      = p->phi_col(p->N);
                auto job    = c.local_job(p->g->ik, p->ispn);
                job.nvec    = p->n;
                job.psi     = X;
                job.ld_psi  = p->m;
                job.hpsi    = p->hloc_col(p->N);
                job.ld_hpsi = p->m;
                local.push_back(job);
                p->num_h += p->n;

                auto H = p->hmlt + p->L + static_cast<size_t>(p->cap) * p->N;
                int nr = p->N + p->n - p->L;
                inner.push_back(make_gemm('C', 'N', nr, p->n, p->m, 1.0, p->phi_col(p->L), p->m, job.hpsi, p->m, 0.0, H,
                                          p->cap));
                if (p->np) {
                    coupling_jobs(c, p->g->ik, p->ispn, false, p->n, p->bphi_col(p->N), p->np, p->small1, p->np, pass1,
                                  pass2);
                    inner_d.push_back(make_gemm('C', 'N', nr, p->n, p->np, 1.0, p->bphi_col(p->L), p->np, p->small1,
                                                p->np, 1.0, H, p->cap));
                }
            }
            if (!local.empty()) {
                b_.apply_local(local);
                b_.gemm(inner);
            }
            if (!inner_d.empty()) {
                b_.gemm(pass1);
                if (!pass2.empty()) {
                    b_.gemm(pass2);
                }
                b_.gemm(inner_d);
            }

            /* starting functions can be linearly dependent: replace what is missing */
            Problems missing;
            for (auto p : todo) {
                p->N += p->n;
                p->n           = 0;
                p->orthonormal = false;
                if (p->N < p->nb) {
                    if (++p->num_fill > 4) {
                        p->fail("failed to find enough linearly independent functions");
                        continue;
                    }
                    p->n = p->nb - p->N;
                    this->random_functions(*p);
                    missing.push_back(p);
                }
            }
            todo = missing;
        }

        /* diagonalize */
        drop_failed(list__);
        std::vector<Copy_job> copy;
        std::vector<Heevd_job> heevd;
        for (auto p : list__) {
            int nr = p->N - p->L;
            copy.push_back(
                    make_copy(nr, p->hmlt + p->L + static_cast<size_t>(p->cap) * p->L, p->cap, nr, p->evec, p->cap));
            Heevd_job j;
            j.n   = nr;
            j.a   = p->evec;
            j.lda = p->cap;
            heevd.push_back(j);
        }
        if (list__.empty()) {
            return;
        }
        b_.copy(copy);
        b_.heevd(heevd);
        count_repeated(list__, heevd);
        /* the description takes time: one for each call is enough, and not again and again if everything fails */
        static std::atomic<int> num_described{0};
        bool described = num_described >= 20;
        for (size_t i = 0; i < heevd.size(); i++) {
            auto p  = list__[i];
            auto& e = heevd[i].eval;
            if (heevd[i].info || !std::all_of(e.begin(), e.end(), [](double x) { return std::isfinite(x); })) {
                p->fail("failed to diagonalize the Hamiltonian matrix");
                if (!described) {
                    described = true;
                    num_described++;
                    p->g->req->error += ": " + heevd[i].message + "; " + this->describe(*p, list__.size()) + "; " +
                                        this->solve_again(list__, p);
                }
                continue;
            }
            std::copy(e.begin(), e.begin() + p->nb - p->L, p->eval.begin() + p->L);
        }
    }

    /// Compute residuals; decide which problems are finished, what is added to the subspace and who has to restart.
    void
    residuals(Problems const& list__)
    {
        Problems todo;
        for (auto p : list__) {
            auto& itso = p->g->c->settings;
            auto conv  = [&](int j) { return std::abs(p->eval[j] - p->eval_old[j]) <= p->tol[j]; };
            p->sel.clear();
            p->num_lockable = 0;
            for (int j = p->L; j < p->nb; j++) {
                if (!conv(j)) {
                    p->sel.push_back(j);
                }
                if (p->sel.empty()) {
                    p->num_lockable++;
                }
            }
            p->num_unconverged = static_cast<int>(p->sel.size());
            if (!itso.converge_by_energy) {
                p->sel.clear();
                for (int j = p->L; j < p->nb; j++) {
                    p->sel.push_back(j);
                }
            }
            /* a complete basis gives the exact solution */
            if (p->sel.empty() || p->N == p->m) {
                p->num_unconverged = 0;
                p->converged       = true;
                p->done            = true;
            } else if (p->step >= p->g->req->num_steps - 1) {
                p->done = true;
            } else {
                todo.push_back(p);
            }
        }
        if (todo.empty()) {
            return;
        }

        /* matrices with eigen-values on the diagonal are assembled on the device from one short array */
        set_exchange(todo, [](Problem* p) { return p->sel.size(); });
        std::vector<Copy_job> select, set_diag;
        std::vector<Gemm_job> zero, make_psi, make_bpsi, pass1, pass2, scale, pass3, pass4, add_beta;
        std::vector<Residual_job> res;
        for (auto p : todo) {
            auto& c = *p->g->c;
            int ns  = static_cast<int>(p->sel.size());
            int nr  = p->N - p->L;
            Copy_job j;
            j.m      = nr;
            j.src    = p->evec;
            j.ld_src = p->cap;
            j.dst    = p->rot;
            j.ld_dst = p->cap;
            Residual_job r;
            for (int i = 0; i < ns; i++) {
                j.col.push_back(p->sel[i] - p->L);
                r.eval.push_back(p->eval[p->sel[i]]);
                exchange_host_[p->exchange + i] = -p->eval[p->sel[i]];
            }
            select.push_back(j);
            make_psi.push_back(
                    make_gemm('N', 'N', p->m, ns, nr, 1.0, p->phi_col(p->L), p->m, p->rot, p->cap, 0.0, p->tmp1, p->m));
            make_psi.push_back(make_gemm('N', 'N', p->m, ns, nr, 1.0, p->hloc_col(p->L), p->m, p->rot, p->cap, 0.0,
                                         p->tmp2, p->m));
            if (p->np) {
                /* small2 = <p|psi>, small1 = D <p|psi> - Q <p|psi> e */
                make_bpsi.push_back(make_gemm('N', 'N', p->np, ns, nr, 1.0, p->bphi_col(p->L), p->np, p->rot, p->cap,
                                              0.0, p->small2, p->np));
                coupling_jobs(c, p->g->ik, p->ispn, false, ns, p->small2, p->np, p->small1, p->np, pass1, pass2);
                if (c.has_q) {
                    zero.push_back(make_gemm('N', 'N', ns, ns, 0, 1.0, nullptr, 1, nullptr, 1, 0.0, p->diag, ns));
                    set_diag.push_back(make_copy(1, exchange_.data() + p->exchange, 1, ns, p->diag, ns + 1));
                    scale.push_back(make_gemm('N', 'N', p->np, ns, ns, 1.0, p->small2, p->np, p->diag, ns, 0.0,
                                              p->small3, p->np));
                    auto n3 = pass3.size();
                    auto n4 = pass4.size();
                    coupling_jobs(c, p->g->ik, p->ispn, true, ns, p->small3, p->np, p->small1, p->np, pass3, pass4);
                    for (; n3 < pass3.size(); n3++) {
                        pass3[n3].beta = 1.0;
                    }
                    for (; n4 < pass4.size(); n4++) {
                        pass4[n4].beta = 1.0;
                    }
                }
                expansion_jobs(c, p->g->ik, p->g->projectors, ns, p->small1, p->np, p->tmp2, add_beta);
            }
            r.m       = p->m;
            r.n       = ns;
            r.hpsi    = p->tmp2;
            r.ld_hpsi = p->m;
            r.spsi    = p->tmp1;
            r.ld_spsi = p->m;
            r.res     = p->phi_col(p->N);
            r.ld_res  = p->m;
            r.h_diag  = c.diag_ptr(c.h_diag, p->g->ik, p->ispn);
            r.o_diag  = c.diag_ptr(c.o_diag, p->g->ik, p->ispn);
            res.push_back(r);
        }
        b_.copy(select);
        b_.gemm(make_psi);
        for (auto jobs : {&make_bpsi, &pass1, &pass2, &zero}) {
            if (!jobs->empty()) {
                b_.gemm(*jobs);
            }
        }
        if (!set_diag.empty()) {
            upload_exchange();
            b_.copy(set_diag);
        }
        for (auto jobs : {&scale, &pass3, &pass4, &add_beta}) {
            if (!jobs->empty()) {
                b_.gemm(*jobs);
            }
        }
        b_.residuals(res);

        Problems restart;
        std::vector<Copy_job> pack, unpack;
        for (size_t i = 0; i < todo.size(); i++) {
            auto p     = todo[i];
            auto& itso = p->g->c->settings;
            int ns     = static_cast<int>(p->sel.size());
            double tol = p->g->req->residual_tolerance;
            if (tol <= 0) {
                tol = itso.residual_tolerance;
            }
            p->keep.clear();
            for (int j = 0; j < ns; j++) {
                if (!std::isfinite(res[i].norm[j])) {
                    p->fail("residuals of bands contain infinite numbers or NaNs");
                }
                if (res[i].norm[j] > tol) {
                    p->keep.push_back(j);
                }
            }
            if (p->failed()) {
                continue;
            }
            p->num_unconverged = static_cast<int>(p->keep.size());
            if (p->num_unconverged <= itso.min_num_res) {
                p->converged = true;
                p->done      = true;
                continue;
            }
            p->step++;
            p->n = std::min(p->num_unconverged, p->cap - p->nb);
            if (p->n == 0) {
                p->done = true;
                continue;
            }
            p->keep.resize(p->n);
            p->restart = (p->N + p->n > p->cap) ||
                         (p->num_lockable > 5 && p->num_unconverged < itso.early_restart * p->num_lockable);
            if (p->restart) {
                restart.push_back(p);
            }
            /* move residuals to their place behind the subspace */
            if (p->restart || p->n != ns) {
                Copy_job j;
                j.m      = p->m;
                j.src    = p->phi_col(p->N);
                j.ld_src = p->m;
                j.col    = p->keep;
                j.dst    = p->tmp1;
                j.ld_dst = p->m;
                pack.push_back(j);
                unpack.push_back(make_copy(p->m, p->tmp1, p->m, p->n, p->phi_col(p->restart ? p->nb : p->N), p->m));
            }
            std::copy(p->eval.begin(), p->eval.end(), p->eval_old.begin());
        }
        if (!restart.empty()) {
            this->restart(restart);
        }
        if (!pack.empty()) {
            b_.copy(pack);
            b_.copy(unpack);
        }
    }

    /// Replace the subspace by the lowest eigen-vectors in it.
    void
    restart(Problems const& list__)
    {
        std::vector<Gemm_job> rotate1, rotate2, zero;
        std::vector<Copy_job> copy1, copy2, set_diag;
        set_exchange(list__, [](Problem* p) { return p->nb; });
        for (auto p : list__) {
            int nr = p->N - p->L;
            int n  = p->nb - p->L;
            rotate1.push_back(
                    make_gemm('N', 'N', p->m, n, nr, 1.0, p->phi_col(p->L), p->m, p->evec, p->cap, 0.0, p->tmp1, p->m));
            copy1.push_back(make_copy(p->m, p->tmp1, p->m, n, p->phi_col(p->L), p->m));
            rotate2.push_back(make_gemm('N', 'N', p->m, n, nr, 1.0, p->hloc_col(p->L), p->m, p->evec, p->cap, 0.0,
                                        p->tmp1, p->m));
            copy2.push_back(make_copy(p->m, p->tmp1, p->m, n, p->hloc_col(p->L), p->m));
            if (p->np) {
                rotate1.push_back(make_gemm('N', 'N', p->np, n, nr, 1.0, p->bphi_col(p->L), p->np, p->evec, p->cap, 0.0,
                                            p->small1, p->np));
                copy1.push_back(make_copy(p->np, p->small1, p->np, n, p->bphi_col(p->L), p->np));
            }
            /* converged lowest bands do not take part in the next steps, but new functions are orthogonal to them */
            if (p->g->c->settings.locking) {
                p->L += p->num_lockable;
            }
            p->N   = p->nb;
            nr     = p->N - p->L;
            auto H = p->hmlt + (p->cap + 1) * static_cast<size_t>(p->L);
            zero.push_back(make_gemm('N', 'N', nr, nr, 0, 1.0, nullptr, 1, nullptr, 1, 0.0, H, p->cap));
            set_diag.push_back(make_copy(1, exchange_.data() + p->exchange, 1, nr, H, p->cap + 1));
            for (int j = 0; j < nr; j++) {
                exchange_host_[p->exchange + j] = p->eval[p->L + j];
            }
        }
        b_.gemm(rotate1);
        b_.copy(copy1);
        b_.gemm(rotate2);
        b_.copy(copy2);
        b_.gemm(zero);
        upload_exchange();
        b_.copy(set_diag);
    }

    /// Store wave-functions and band energies.
    void
    finish(Problems const& list__)
    {
        std::vector<Gemm_job> rotate;
        std::vector<Copy_job> copy;
        for (auto p : list__) {
            auto& c   = *p->g->c;
            auto& kd  = c.k[p->g->ik];
            int nr    = p->N - p->L;
            int n     = p->nb - p->L;
            auto psi  = c.psi_ptr(p->g->ik, p->ispn);
            auto bpsi = c.becp_ptr(p->g->ik, p->ispn);
            rotate.push_back(make_gemm('N', 'N', p->m, n, nr, 1.0, p->phi_col(p->L), p->m, p->evec, p->cap, 0.0,
                                       psi + static_cast<size_t>(p->m) * p->L, p->m));
            if (p->L) {
                copy.push_back(make_copy(p->m, p->phi, p->m, p->L, psi, p->m));
            }
            if (p->np) {
                rotate.push_back(make_gemm('N', 'N', p->np, n, nr, 1.0, p->bphi_col(p->L), p->np, p->evec, p->cap, 0.0,
                                           bpsi + static_cast<size_t>(p->np) * p->L, p->np));
                if (p->L) {
                    copy.push_back(make_copy(p->np, p->bphi, p->np, p->L, bpsi, p->np));
                }
            }
            /* if something throws below, a part of the arrays is old and a part is new */
            kd.becp_valid[p->ispn]  = false;
            kd.orthonormal[p->ispn] = false;
            for (int j = 0; j < p->nb; j++) {
                kd.kp->band_energy(j, p->ispn, p->g->init ? 0 : p->eval[j]);
            }
        }
        b_.gemm(rotate);
        if (!copy.empty()) {
            b_.copy(copy);
        }
        for (auto p : list__) {
            auto& kd                = p->g->c->k[p->g->ik];
            kd.becp_valid[p->ispn]  = true;
            kd.orthonormal[p->ispn] = true;
        }
    }

    /// Divide memory of a k-point and set its starting functions.
    void
    enter(Group& g__, Problems& active__, std::vector<Projector_job>& beta__, std::vector<Copy_job>& hubbard__)
    {
        auto& c        = *g__.c;
        auto& l        = g__.layout;
        auto& kd       = c.k[g__.ik];
        auto ptr       = g__.memory;
        g__.projectors = ptr;
        ptr += align(c.projectors_size(g__.ik));
        c.projector_jobs(g__.ik, g__.projectors, beta__, hubbard__);
        std::vector<complex_t> start;
        if (g__.init) {
            start = kd.start.empty() ? starting_functions(c, g__.ik) : std::move(kd.start);
            kd.start.clear();
        }
        for (auto q : g__.problems) {
            auto& p  = *q;
            p.m      = g__.size.m;
            p.np     = g__.size.np;
            p.nb     = g__.size.nb;
            p.cap    = l.cap;
            p.phi    = ptr + l.phi;
            p.hloc   = ptr + l.hloc;
            p.bphi   = ptr + l.bphi;
            p.hmlt   = ptr + l.hmlt;
            p.evec   = ptr + l.evec;
            p.gram   = ptr + l.gram;
            p.tmp1   = ptr + l.tmp1;
            p.tmp2   = ptr + l.tmp2;
            p.small1 = ptr + l.small1;
            p.small2 = ptr + l.small2;
            p.small3 = ptr + l.small3;
            p.rot    = ptr + l.rot;
            p.diag   = ptr + l.diag;
            ptr += l.total;
            p.eval.assign(p.nb, 0);
            p.eval_old.assign(p.nb, 1e10);
            if (g__.init) {
                p.n = l.block;
                b_.copy_to_device(p.phi, start.data(), static_cast<size_t>(p.m) * p.n * sizeof(complex_t));
            } else {
                p.n = p.nb;
            }
            active__.push_back(&p);
        }
    }

    /// Allocate memory for the work arrays when no problem is in work.
    void
    allocate(size_t max_work__)
    {
        arena_.clear();
        size_t total{0};
        size_t largest{0};
        for (auto g : waiting_) {
            total += g->num_elements;
            largest = std::max(largest, g->num_elements);
        }
        /* a part of the memory is left for buffers of the backend */
        size_t limit = b_.available();
        if (max_work__) {
            limit = std::min(limit, max_work__);
        }
        size_t rest = static_cast<size_t>(0.85 * limit) / sizeof(complex_t);
        if (!open_) {
            rest = std::min(total, rest);
        }
        size_t size = rest;
        size_t largest_piece{0};
        while (rest && arena_.size() < 32) {
            size = std::min(size, rest);
            /* pieces in which not a single problem fits are useless */
            if (!arena_.empty() && size < largest) {
                break;
            }
            try {
                arena_.push_back(std::make_unique<Arena>(b_, size));
                largest_piece = std::max(largest_piece, size);
                rest -= size;
            } catch (std::bad_alloc const&) {
                size = size / 4 * 3;
                if (size < 1024) {
                    throw;
                }
            }
        }
        for (auto g : waiting_) {
            if (g->req->error.empty() && g->num_elements > largest_piece) {
                std::stringstream s;
                s << "not enough device memory: one k-point needs " << (g->num_elements * sizeof(complex_t) >> 20)
                  << " MB, " << (largest_piece * sizeof(complex_t) >> 20) << " MB are available";
                g->req->error = s.str();
            }
        }
    }

    /// Give memory to as many waiting problems as possible.
    Problems
    enter_waiting()
    {
        Problems entered;
        std::vector<Projector_job> beta;
        std::vector<Copy_job> hubbard;
        for (auto it = waiting_.begin(); it != waiting_.end();) {
            auto& g = **it;
            if (!g.req->error.empty()) {
                g.task->num_left--;
                it = waiting_.erase(it);
                continue;
            }
            for (size_t i = 0; i < arena_.size() && !g.memory; i++) {
                g.memory = arena_[i]->allocate(g.num_elements);
                g.arena  = arena_[i].get();
            }
            if (g.memory) {
                this->enter(g, entered, beta, hubbard);
                it = waiting_.erase(it);
            } else {
                /* smaller ones, which always come, must not keep a large one out for ever */
                if (open_ && ++g.num_skipped > 20) {
                    break;
                }
                it++;
            }
        }
        if (!beta.empty()) {
            b_.make_projectors(beta);
        }
        if (!hubbard.empty()) {
            b_.copy(hubbard);
        }
        std::vector<Copy_job> copy;
        for (auto p : entered) {
            if (p->g->init) {
                continue;
            }
            auto& c = *p->g->c;
            copy.push_back(make_copy(p->m, c.psi_ptr(p->g->ik, p->ispn), p->m, p->nb, p->phi, p->m));
            /* In the same geometry the wave-functions of the previous call are still orthonormal. They are
               orthogonalized from time to time to stop the accumulation of rounding errors. */
            auto& kd       = c.k[p->g->ik];
            p->orthonormal = kd.orthonormal[p->ispn] && ++kd.num_reused[p->ispn] % 16;
            if (p->orthonormal && p->np) {
                copy.push_back(make_copy(p->np, c.becp_ptr(p->g->ik, p->ispn), p->np, p->nb, p->bphi, p->np));
            }
        }
        if (!copy.empty()) {
            b_.copy(copy);
        }
        return entered;
    }

    /// Answer of a request, all problems of which are finished.
    void
    complete(Task& t__)
    {
        auto& req     = *t__.req;
        auto& c       = req.crystal->impl();
        req.converged = req.error.empty();
        for (auto& p : t__.problems) {
            req.num_h_applied += p.num_h;
            req.num_unconverged += p.num_unconverged;
            req.avg_num_iter += static_cast<double>(p.step) / c.k.size();
            req.converged = req.converged && p.converged;
        }
        c.ctx.num_loc_op_applied(static_cast<int>(req.num_h_applied));
        if (!t__.init) {
            c.ctx.num_itsol_steps(static_cast<int>(std::round(req.avg_num_iter * c.k.size())));
        } else if (req.error.empty()) {
            c.has_wave_functions = true;
            /* the first diagonalization must treat all bands as occupied */
            for (auto& kd : c.k) {
                for (int ispn = 0; ispn < c.num_spin_steps; ispn++) {
                    for (int j = 0; j < c.num_bands; j++) {
                        kd.kp->band_occupancy(j, ispn, c.settings.max_occupancy);
                    }
                }
            }
        }
        finished_.push_back(&req);
    }

  public:
    Stacked_solver(Backend& backend__, bool open__)
        : b_{backend__}
        , open_{open__}
    {
    }

    /// Take one more request. It must stay at its place in memory until step() returns it.
    void
    add(Band_request& req__, bool init__)
    {
        req__.error            = "";
        req__.converged        = false;
        req__.num_unconverged  = 0;
        req__.avg_num_iter     = 0;
        req__.num_h_applied    = 0;
        req__.num_eig_repeated = 0;
        req__.num_eig_host     = 0;
        auto& c                = req__.crystal->impl();
        tasks_.emplace_back();
        auto& t = tasks_.back();
        t.req   = &req__;
        t.init  = init__;
        if (!c.has_potential) {
            req__.error = "potential is not set";
            return;
        }
        if (!init__ && !c.has_wave_functions) {
            req__.error = "wave-functions are not initialized";
            return;
        }
        for (int ik = 0; ik < static_cast<int>(c.k.size()); ik++) {
            Group g;
            g.c    = &c;
            g.req  = &req__;
            g.task = &t;
            g.init = init__;
            g.ik   = ik;
            g.size = c.problem_size(ik);
            if (g.size.m < g.size.nb) {
                req__.error = "number of bands is larger than the number of plane-waves";
                break;
            }
            if (init__) {
                int n          = std::min(c.num_starting_functions(), g.size.m);
                g.layout       = Work_layout(g.size, std::max(n, g.size.nb), std::max(n, g.size.nb), false);
                g.layout.block = n;
            } else {
                g.layout = Work_layout(g.size, subspace_capacity(c.ctx, g.size), g.size.nb, true);
            }
            g.num_active   = c.num_spin_steps;
            g.num_elements = g.layout.total * c.num_spin_steps + align(c.projectors_size(ik));
            t.groups.push_back(g);
        }
        for (auto& g : t.groups) {
            for (int ispn = 0; ispn < c.num_spin_steps; ispn++) {
                Problem p;
                p.g    = &g;
                p.ispn = ispn;
                if (!init__) {
                    auto& kp = *c.k[g.ik].kp;
                    for (int j = 0; j < g.size.nb; j++) {
                        bool empty = std::abs(kp.band_occupancy(j, ispn)) < c.settings.min_occupancy;
                        p.tol.push_back(req__.tolerance + (empty ? req__.empty_tolerance : 0));
                    }
                }
                t.problems.push_back(p);
                g.problems.push_back(&t.problems.back());
            }
            waiting_.push_back(&g);
            t.num_left++;
        }
    }

    /// One step of the method for all problems which have memory. Returns the requests which are finished now.
    std::vector<Band_request*>
    step(size_t max_work__)
    {
        if (active_.empty() && !waiting_.empty()) {
            size_t largest{0};
            for (auto& a : arena_) {
                largest = std::max(largest, a->size());
            }
            if (std::any_of(waiting_.begin(), waiting_.end(), [&](Group* g) { return g->num_elements > largest; })) {
                this->allocate(max_work__);
            }
        }
        auto entered = this->enter_waiting();

        if (!active_.empty()) {
            this->residuals(active_);
        }

        Problems next, finished;
        for (auto p : active_) {
            if (!p->failed()) {
                (p->done ? finished : next).push_back(p);
            }
        }
        next.insert(next.end(), entered.begin(), entered.end());
        if (!next.empty()) {
            this->expand(next);
        }
        for (auto p : next) {
            if (p->g->init && !p->failed()) {
                p->done      = true;
                p->converged = true;
                finished.push_back(p);
            }
        }
        if (!finished.empty()) {
            this->finish(finished);
        }

        /* return memory */
        Problems all = active_;
        all.insert(all.end(), entered.begin(), entered.end());
        active_.clear();
        for (auto p : all) {
            if (p->failed() || p->done) {
                auto& g = *p->g;
                if (--g.num_active == 0) {
                    b_.discard(g.memory, g.num_elements * sizeof(complex_t));
                    g.arena->deallocate(g.memory, g.num_elements);
                    g.task->num_left--;
                }
            } else {
                active_.push_back(p);
            }
        }

        /* waiting problems of requests which have failed */
        for (auto it = waiting_.begin(); it != waiting_.end();) {
            if ((*it)->req->error.empty()) {
                it++;
            } else {
                (*it)->task->num_left--;
                it = waiting_.erase(it);
            }
        }
        for (auto it = tasks_.begin(); it != tasks_.end();) {
            if (it->num_left == 0) {
                this->complete(*it);
                it = tasks_.erase(it);
            } else {
                it++;
            }
        }
        if (tasks_.empty()) {
            /* nothing is left in work: crystals and densities can have the memory */
            arena_.clear();
            exchange_.reset();
        }
        std::vector<Band_request*> result;
        result.swap(finished_);
        return result;
    }

    /// Number of band problems which take part in the next step or wait for memory.
    int
    num_problems() const
    {
        int n = static_cast<int>(active_.size());
        for (auto g : waiting_) {
            n += static_cast<int>(g->problems.size());
        }
        return n;
    }

    bool
    empty() const
    {
        return tasks_.empty();
    }

    /// Forget all requests, also after an error of the device.
    void
    clear()
    {
        active_.clear();
        waiting_.clear();
        tasks_.clear();
        finished_.clear();
        arena_.clear();
        exchange_.reset();
    }

    void
    solve(std::vector<Band_request>& requests__, bool init__, size_t max_work__)
    {
        for (auto& req : requests__) {
            this->add(req, init__);
        }
        while (!this->empty()) {
            this->step(max_work__);
        }
    }
};

} // namespace

std::vector<complex_t>
starting_functions(Crystal_bands::Impl const& crystal__, int ik__)
{
    auto& c     = crystal__;
    auto& ctx   = c.ctx;
    auto size   = c.problem_size(ik__);
    auto& kp    = *c.k[ik__].kp;
    int ngk     = c.k[ik__].ngk;
    int num_ao  = c.num_starting_orbitals();
    int num_phi = c.num_starting_functions() / c.num_sc;

    wf::Wave_functions<double> phi(kp.gkvec_sptr(), wf::num_mag_dims(0), wf::num_bands(num_phi), memory_t::host);
    phi.zero(memory_t::host, wf::spin_index(0), wf::band_range(0, num_phi));
    if (num_ao) {
        std::vector<int> atoms(ctx.unit_cell().num_atoms());
        std::iota(atoms.begin(), atoms.end(), 0);
        kp.generate_atomic_wave_functions(
                atoms, [&](int iat) { return &ctx.unit_cell().atom_type(iat).indexb_wfs(); }, *ctx.ri().ps_atomic_wf_,
                phi);
    }

    std::vector<double> noise(4096);
    Random random;
    /* the normal code starts with the second number */
    random();
    for (auto& e : noise) {
        e = 1e-5 * random();
    }

    std::vector<complex_t> result(static_cast<size_t>(size.m) * num_phi * c.num_sc, complex_t(0, 0));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < num_phi; i++) {
        auto src = phi.at(memory_t::host, 0, wf::spin_index(0), wf::band_index(i));
        if (i >= num_ao) {
            const std::array<double, 3> x{1.0, 0.5, 0.25};
            for (int j = 0; j < 3; j++) {
                int ig = i - num_ao + 1 + j;
                if (ig < ngk) {
                    src[ig] = x[j];
                }
            }
        }
        for (int ig = kp.gkvec().skip_g0(); ig < ngk; ig++) {
            src[ig] += noise[ig & 0xFFF];
        }
        /* pure up- and dn- spinors */
        for (int s = 0; s < c.num_sc; s++) {
            std::copy(src, src + ngk, result.data() + static_cast<size_t>(size.m) * (i + num_phi * s) + ngk * s);
        }
    }
    return result;
}

size_t
solver_work_bytes(Simulation_context const& ctx__, Problem_size size__)
{
    size_t proj = align(static_cast<size_t>(size__.m) * size__.np / ((ctx__.num_mag_dims() == 3) ? 4 : 1));
    Work_layout w(size__, subspace_capacity(ctx__, size__), size__.nb, true);
    return (proj + w.total * ctx__.num_spinors()) * sizeof(complex_t);
}

void
initialize_subspace(Backend& backend__, std::vector<Band_request>& requests__, size_t max_work__)
{
    Stacked_solver(backend__, false).solve(requests__, true, max_work__);
}

void
diagonalize(Backend& backend__, std::vector<Band_request>& requests__, size_t max_work__)
{
    Stacked_solver(backend__, false).solve(requests__, false, max_work__);
}

struct Open_band_solver::Impl : public Stacked_solver
{
    using Stacked_solver::Stacked_solver;
};

Open_band_solver::Open_band_solver(Backend& backend__)
    : impl_(std::make_unique<Impl>(backend__, true))
{
}

Open_band_solver::~Open_band_solver() = default;

void
Open_band_solver::add(Band_request& request__, bool init__)
{
    impl_->add(request__, init__);
}

std::vector<Band_request*>
Open_band_solver::step(size_t max_work__)
{
    return impl_->step(max_work__);
}

int
Open_band_solver::num_problems() const
{
    return impl_->num_problems();
}

bool
Open_band_solver::empty() const
{
    return impl_->empty();
}

void
Open_band_solver::clear()
{
    impl_->clear();
}

} // namespace sirius::stacked
