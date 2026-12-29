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
#include <Eigen/Dense>
#include "core/json.hpp"

namespace sirius {
namespace stacked {

/// Quasi-Newton relaxation with an initial Hessian from the "relax_hint" entry of the stream.
/** The unknowns are a symmetric strain e and displacements u around the starting geometry (lattice h with vectors as
 *  columns, positions r):
 *
 *      h' = (1 + e) h,   r' = (1 + e) (r + u)
 *
 *  They are collected in one vector y = (s e_xx, s e_yy, s e_zz, sqrt(2) s e_yz, sqrt(2) s e_xz, sqrt(2) s e_xy, u)
 *  with s = sqrt(N) (V/N)^(1/3), so that all components are lengths of similar meaning. The model gives the Hessian in
 *  the space of symmetric modes; the rest of the space gets a plain guess, so nothing that the DFT forces ask for is
 *  ever frozen. The model only shapes the steps: the minimum is where the DFT forces and stress vanish.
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
        double const a = std::sqrt(0.5);
        Eigen::Matrix3d e;
        e << y__[0], a * y__[5], a * y__[4], a * y__[5], y__[1], a * y__[3], a * y__[4], a * y__[3], y__[2];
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
        b_ = default_curvature * Eigen::MatrixXd::Identity(dim(), dim());
        if (hint__.is_null() || hint__.empty()) {
            return;
        }
        if (hint__.at("format").get<int>() != 1) {
            throw std::runtime_error("unknown format of relax_hint");
        }
        auto strain = hint__.at("strain").get<std::vector<std::vector<double>>>();
        auto atoms  = hint__.at("atoms").get<std::vector<std::vector<std::vector<double>>>>();
        auto h      = hint__.at("hessian").get<std::vector<std::vector<double>>>();
        int const n = static_cast<int>(h.size());
        auto check  = [](bool ok__) {
            if (!ok__) {
                throw std::runtime_error("relax_hint has wrong dimensions");
            }
        };
        check(static_cast<int>(strain.size()) == n && static_cast<int>(atoms.size()) == n);

        Eigen::MatrixXd m = Eigen::MatrixXd::Zero(dim(), n);
        Eigen::MatrixXd hm(n, n);
        for (int k = 0; k < n; k++) {
            check(strain[k].size() == 6 && static_cast<int>(atoms[k].size()) == na_ &&
                  static_cast<int>(h[k].size()) == n);
            for (int i = 0; i < 6; i++) {
                m(i, k) = strain[k][i] * scale_ * (i < 3 ? 1 : std::sqrt(2.0));
            }
            for (int ia = 0; ia < na_; ia++) {
                check(atoms[k][ia].size() == 3);
                for (int x : {0, 1, 2}) {
                    m(6 + 3 * ia + x, k) = atoms[k][ia][x];
                }
            }
            for (int j = 0; j < n; j++) {
                hm(k, j) = h[k][j];
            }
        }
        if (n == 0) {
            return;
        }
        Eigen::MatrixXd g = m.transpose() * m;
        Eigen::LDLT<Eigen::MatrixXd> ldlt(g);
        /* rows of mi are the dual vectors of the modes: q = mi * y */
        Eigen::MatrixXd mi = ldlt.solve(m.transpose());
        Eigen::MatrixXd p  = m * mi;
        Eigen::MatrixXd b1 = default_curvature * (Eigen::MatrixXd::Identity(dim(), dim()) - 0.5 * (p + p.transpose())) +
                             0.5 * mi.transpose() * (hm + hm.transpose()) * mi;
        if (!b1.allFinite()) {
            throw std::runtime_error("relax_hint is not finite");
        }
        if (!relax_cell_) {
            /* the hint may be that of a full relaxation */
            b1.topRows(6).setZero();
            b1.leftCols(6).setZero();
            b1.topLeftCorner(6, 6).setIdentity();
        }
        b_ = b1;
    }

    Eigen::VectorXd
    gradient(Eigen::MatrixXd const& f__, Eigen::Matrix3d const& stress__) const
    {
        Eigen::Matrix3d t = Eigen::Matrix3d::Identity() + strain(y_, scale_);
        Eigen::VectorXd g(dim());
        g.setZero();
        if (relax_cell_) {
            /* dE/de = V sigma (1 + e)^-1 */
            g.head(6) = pack(-stress__ * t.inverse() * std::abs((t * lat0_).determinant())) / scale_;
        }
        Eigen::MatrixXd f = -t * f__;
        /* a net force is noise; the crystal should not drift */
        f.colwise() -= f.rowwise().mean().eval();
        g.tail(3 * na_) = Eigen::Map<Eigen::VectorXd>(f.data(), 3 * na_);
        return g;
    }

    /// Largest movement caused by a step.
    double
    length(Eigen::VectorXd const& s__) const
    {
        double d = strain(s__, std::sqrt(static_cast<double>(na_))).norm();
        for (int ia = 0; ia < na_; ia++) {
            d = std::max(d, s__.segment<3>(6 + 3 * ia).norm());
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
        Eigen::MatrixXd u = Eigen::Map<Eigen::MatrixXd const>(y_.data() + 6, 3, na_);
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

} // namespace stacked
} // namespace sirius

#endif
