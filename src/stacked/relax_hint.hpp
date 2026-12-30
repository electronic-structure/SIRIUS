/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file relax_hint.hpp
 *
 *  \brief Relaxation of positions and cell that starts from the Hessian of a cheap model.
 */

#ifndef __RELAX_HINT_HPP__
#define __RELAX_HINT_HPP__

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/json.hpp"
#if defined(SIRIUS_VCSQNM)
#include <Eigen/Dense>
#endif

namespace sirius {
namespace stacked {

/// Hessian of a cheap model from the "relax_hint" entry of the stream, as a full matrix.
/** \param [in] hint__   the entry "relax_hint", see apps/prerelax/README.md; the matrix is meant for the geometry of
 *                       the same line. Null or empty: the guess is returned.
 *  \param [in] na__     number of atoms; they are ordered as in Unit_cell.
 *  \param [in] cell__   false if the variables have no strain.
 *  \param [in] guess__  positive definite matrix that is used in the directions which the model says nothing about, so
 *                       that nothing the DFT forces ask for is ever frozen.
 *  \return Positive definite, symmetric matrix of the variables of Geometry_optimizer: 3 * na Cartesian positions in
 *          the reference cell (bohr), then the strain xx, yy, zz, sqrt(2) yz, sqrt(2) xz, sqrt(2) xy. Unit: Ha.
 *
 *  Throws std::runtime_error if the hint doesn't fit to the crystal. */
inline std::vector<double>
hessian_from_hint(nlohmann::json const& hint__, int na__, bool cell__, std::vector<double> const& guess__)
{
    if (hint__.is_null() || hint__.empty()) {
        return guess__;
    }
    int const n = 3 * na__ + (cell__ ? 6 : 0);
    auto check  = [](bool ok__, char const* what__) {
        if (!ok__) {
            throw std::runtime_error(std::string("relax_hint: ") + what__);
        }
    };
    check(static_cast<int>(guess__.size()) == n * n, "wrong size of the guess");

    std::vector<std::vector<double>> strain, h0;
    std::vector<std::vector<std::vector<double>>> atoms;
    try {
        check(hint__.at("format").get<int>() == 1, "unknown format");
        hint__.at("strain").get_to(strain);
        hint__.at("atoms").get_to(atoms);
        hint__.at("hessian").get_to(h0);
    } catch (nlohmann::json::exception const& e) {
        throw std::runtime_error(std::string("relax_hint: ") + e.what());
    }
    size_t const nm = h0.size();
    check(strain.size() == nm && atoms.size() == nm, "wrong number of modes");

    /* modes as vectors; a mode has either strain or displacements, without a cell the first kind is left out */
    std::vector<std::vector<double>> mode;
    std::vector<size_t> idx;
    for (size_t k = 0; k < nm; k++) {
        check(strain[k].size() == 6 && static_cast<int>(atoms[k].size()) == na__ && h0[k].size() == nm,
              "wrong dimensions");
        std::vector<double> v(n, 0);
        for (int ia = 0; ia < na__; ia++) {
            check(atoms[k][ia].size() == 3, "wrong dimensions");
            for (int x : {0, 1, 2}) {
                v[3 * ia + x] = atoms[k][ia][x];
            }
        }
        for (int i = 0; i < 6; i++) {
            if (cell__) {
                v[3 * na__ + i] = strain[k][i] * (i < 3 ? 1 : std::sqrt(2.0));
            } else if (strain[k][i] != 0) {
                v.clear();
                break;
            }
        }
        if (!v.empty()) {
            mode.push_back(v);
            idx.push_back(k);
        }
    }

    /* The modes come orthogonal. Dual vectors d_k = m_k / |m_k|^2 give the amplitudes q_k = d_k x. */
    size_t const m = mode.size();
    std::vector<double> norm2(m, 0);
    for (size_t k = 0; k < m; k++) {
        std::vector<double> overlap(k);
        for (size_t l = 0; l <= k; l++) {
            double s{0};
            for (int i = 0; i < n; i++) {
                s += mode[k][i] * mode[l][i];
            }
            if (l == k) {
                check(s > 0 && std::isfinite(s), "a mode is zero");
                norm2[k] = s;
            } else {
                overlap[l] = s;
            }
        }
        for (size_t l = 0; l < k; l++) {
            check(std::abs(overlap[l]) < 1e-6 * std::sqrt(norm2[k] * norm2[l]), "modes are not orthogonal");
        }
    }

    /* remove the space of the modes from the guess on both sides: g = (1 - P) guess (1 - P) */
    auto g = guess__;
    for (int side : {0, 1}) {
        for (size_t k = 0; k < m; k++) {
            for (int j = 0; j < n; j++) {
                auto at = [&](int i) -> double& { return side ? g[j + n * i] : g[i + n * j]; };
                double s{0};
                for (int i = 0; i < n; i++) {
                    s += mode[k][i] * at(i);
                }
                for (int i = 0; i < n; i++) {
                    at(i) -= mode[k][i] * s / norm2[k];
                }
            }
        }
    }
    /* add D^T H D */
    for (size_t l = 0; l < m; l++) {
        std::vector<double> v(n, 0);
        for (size_t k = 0; k < m; k++) {
            double const a = 0.5 * (h0[idx[k]][idx[l]] + h0[idx[l]][idx[k]]) / norm2[k] / norm2[l];
            check(std::isfinite(a), "matrix is not finite");
            for (int i = 0; i < n; i++) {
                v[i] += a * mode[k][i];
            }
        }
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                g[i + n * j] += v[i] * mode[l][j];
            }
        }
    }
    return g;
}

#if defined(SIRIUS_VCSQNM)
/// Quasi-Newton relaxation with an initial Hessian from the "relax_hint" entry of the stream.
/** The unknowns are a symmetric strain e and displacements u around the starting geometry (lattice h with vectors as
 *  columns, positions r):
 *
 *      h' = (1 + e) h,   r' = (1 + e) (r + u)
 *
 *  They are collected in one vector y = (u, s e_xx, s e_yy, s e_zz, sqrt(2) s e_yz, sqrt(2) s e_xz, sqrt(2) s e_xy)
 *  with s = sqrt(N) (V/N)^(1/3), so that all components are lengths of similar meaning. The model only shapes the steps: the minimum is where the DFT forces and stress vanish.
 *
 *  step() has the same arguments and sign conventions as vcsqnm::PES_optimizer::periodic_optimizer. The object is only
 *  used by one crystal and has no other state. */
class Hinted_optimizer
{
  private:
    int na_;
    bool relax_cell_;
    double scale_;
    Eigen::Matrix3d lat0_;
    Eigen::MatrixXd r0_;
    /// Approximate Hessian (Ha/bohr^2).
    Eigen::MatrixXd b_;
    /// Best point so far: position, energy, gradient.
    Eigen::VectorXd y_best_, g_best_;
    double e_best_{0};
    /// Current point.
    Eigen::VectorXd y_;
    /// Largest movement of an atom in one step (bohr).
    double trust_{max_move};
    int num_steps_{0};

    static constexpr double max_move = 0.3;
    /// Smallest curvature that is believed (Ha/bohr^2); 0.1 eV/A^2.
    static constexpr double min_curvature = 1e-3;
    /// Curvature where nothing is known (Ha/bohr^2); 8 eV/A^2.
    static constexpr double default_curvature = 0.08;

    static Eigen::Matrix3d
    strain(Eigen::VectorXd const& y__, double scale__)
    {
        double const a                = std::sqrt(0.5);
        Eigen::Matrix<double, 6, 1> s = y__.tail(6);
        Eigen::Matrix3d e;
        e << s[0], a * s[5], a * s[4], a * s[5], s[1], a * s[3], a * s[4], a * s[3], s[2];
        return e / scale__;
    }

    static Eigen::Matrix<double, 6, 1>
    pack(Eigen::Matrix3d const& m__)
    {
        double const a = std::sqrt(0.5);
        Eigen::Matrix<double, 6, 1> v;
        v << m__(0, 0), m__(1, 1), m__(2, 2), a * (m__(1, 2) + m__(2, 1)), a * (m__(0, 2) + m__(2, 0)),
                a * (m__(0, 1) + m__(1, 0));
        return v;
    }

    int
    dim() const
    {
        return 6 + 3 * na_;
    }

    void
    init_hessian(nlohmann::json const& hint__)
    {
        int const n = 3 * na_ + (relax_cell_ ? 6 : 0);
        std::vector<double> h(n * n, 0);
        for (int i = 0; i < n; i++) {
            h[i + n * i] = default_curvature * (i < 3 * na_ ? 1 : scale_ * scale_);
        }
        h = hessian_from_hint(hint__, na_, relax_cell_, h);
        /* for a fixed cell the strain only needs some positive number */
        b_ = Eigen::MatrixXd::Identity(dim(), dim());
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                b_(i, j) = h[i + n * j] / (i < 3 * na_ ? 1 : scale_) / (j < 3 * na_ ? 1 : scale_);
            }
        }
    }

    Eigen::VectorXd
    gradient(Eigen::MatrixXd const& f__, Eigen::Matrix3d const& stress__) const
    {
        Eigen::Matrix3d t = Eigen::Matrix3d::Identity() + strain(y_, scale_);
        Eigen::VectorXd g(dim());
        g.setZero();
        if (relax_cell_) {
            /* dE/de = V sigma (1 + e)^-1 */
            g.tail(6) = pack(-stress__ * t.inverse() * std::abs((t * lat0_).determinant())) / scale_;
        }
        Eigen::MatrixXd f = -t * f__;
        /* a net force is noise; the crystal should not drift */
        f.colwise() -= f.rowwise().mean().eval();
        g.head(3 * na_) = Eigen::Map<Eigen::VectorXd>(f.data(), 3 * na_);
        return g;
    }

    /// Largest movement caused by a step.
    double
    length(Eigen::VectorXd const& s__) const
    {
        double d = strain(s__, std::sqrt(static_cast<double>(na_))).norm();
        for (int ia = 0; ia < na_; ia++) {
            d = std::max(d, s__.segment<3>(3 * ia).norm());
        }
        return d;
    }

    void
    next_point(double e__, Eigen::VectorXd const& g__)
    {
        if (num_steps_ > 0) {
            /* BFGS update with the last displacement from the best point */
            Eigen::VectorXd s = y_ - y_best_;
            Eigen::VectorXd d = g__ - g_best_;
            double sd         = s.dot(d);
            if (s.norm() > 1e-9 && sd > 1e-3 * s.norm() * d.norm()) {
                Eigen::VectorXd bs = b_ * s;
                b_ += d * d.transpose() / sd - bs * bs.transpose() / s.dot(bs);
            }
        }
        /* The energy of a relaxation with a fixed set of G-vectors is smooth, but close to the minimum it is not known
           better than the SCF is converged. There the gradient decides. */
        if (num_steps_ == 0 || e__ <= e_best_ + 1e-7 * na_ || g__.norm() < 0.5 * g_best_.norm()) {
            if (num_steps_ > 0) {
                trust_ = std::min(1.5 * trust_, 2 * max_move);
            }
            y_best_ = y_;
            g_best_ = g__;
            e_best_ = e__;
        } else {
            trust_ = std::max(0.3 * trust_, 1e-5);
        }
        num_steps_++;

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(b_);
        Eigen::VectorXd ev = es.eigenvalues().cwiseAbs().cwiseMax(min_curvature);
        Eigen::VectorXd s  = -es.eigenvectors() * (es.eigenvectors().transpose() * g_best_).cwiseQuotient(ev);
        double const l     = length(s);
        if (l > trust_) {
            s *= trust_ / l;
        }
        y_ = y_best_ + s;
    }

    Eigen::MatrixXd
    positions() const
    {
        Eigen::MatrixXd u = Eigen::Map<Eigen::MatrixXd const>(y_.data(), 3, na_);
        return (Eigen::Matrix3d::Identity() + strain(y_, scale_)) * (r0_ + u);
    }

  public:
    /// Start at the geometry of the stream line that has the hint.
    /** \param [in] r__     Cartesian positions (3, na), atoms ordered as in Unit_cell
     *  \param [in] hint__  the entry "relax_hint", or null to start from a plain guess. Throws if it doesn't fit. */
    Hinted_optimizer(Eigen::MatrixXd const& r__, Eigen::Vector3d const& lat_a__, Eigen::Vector3d const& lat_b__,
                     Eigen::Vector3d const& lat_c__, bool relax_cell__, nlohmann::json const& hint__)
        : na_{static_cast<int>(r__.cols())}
        , relax_cell_{relax_cell__}
        , r0_{r__}
        , y_{Eigen::VectorXd::Zero(6 + 3 * r__.cols())}
    {
        lat0_ << lat_a__, lat_b__, lat_c__;
        scale_ = std::sqrt(static_cast<double>(na_)) * std::cbrt(std::abs(lat0_.determinant()) / na_);
        init_hessian(hint__);
    }

    /// Next geometry from energy, forces and stress (minus the stress of SIRIUS, as for vcsqnm) at the current one.
    void
    step(Eigen::MatrixXd& r__, double e__, Eigen::MatrixXd const& f__, Eigen::Vector3d& lat_a__,
         Eigen::Vector3d& lat_b__, Eigen::Vector3d& lat_c__, Eigen::Matrix3d const& stress__)
    {
        next_point(e__, gradient(f__, stress__));
        r__                 = positions();
        Eigen::Matrix3d lat = (Eigen::Matrix3d::Identity() + strain(y_, scale_)) * lat0_;
        lat_a__             = lat.col(0);
        lat_b__             = lat.col(1);
        lat_c__             = lat.col(2);
    }

    /// Next positions in a fixed cell.
    void
    step(Eigen::MatrixXd& r__, double e__, Eigen::MatrixXd const& f__)
    {
        next_point(e__, gradient(f__, Eigen::Matrix3d::Zero()));
        r__ = positions();
    }
};
#endif

} // namespace stacked
} // namespace sirius

#endif
