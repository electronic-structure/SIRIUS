/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file geometry_optimizer.cpp
 *
 *  \brief Quasi-Newton relaxation of atoms and lattice.
 */

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include "geometry_optimizer.hpp"
#include "relax_hint.hpp"
#include "core/rte/rte.hpp"

namespace sirius::stacked {

namespace {

char const* const symbols[] = {"",   "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al",
                               "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co",
                               "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb",
                               "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs",
                               "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm",
                               "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi",
                               "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm"};

/* covalent radii in Angstrom, B. Cordero et al., Dalton Trans. (2008) 2832 */
double const covalent_radius[] = {1.50, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21,
                                  1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26,
                                  1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, 1.64,
                                  1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39, 1.40, 2.44,
                                  2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90,
                                  1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48,
                                  1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87, 1.80, 1.69};

/* number of electrons which take part in bonds; it is only used for the strength of springs */
double const valence[] = {2, 1, 0.1, 1,   2,   3, 4, 3, 2, 1, 0.1, 1,   2, 3, 4, 3, 2, 1, 0.1, 1, 2, 3,   4, 5, 6,
                          5, 5, 4.5, 4,   2.5, 2, 3, 4, 3, 2, 1,   0.1, 1, 2, 3, 4, 5, 6, 6,   6, 5, 3.5, 2, 2, 3,
                          4, 3, 2,   1,   0.1, 1, 2, 3, 3, 3, 3,   3,   3, 3, 3, 3, 3, 3, 3,   3, 3, 3,   4, 5, 6,
                          6, 6, 5.5, 4.5, 3,   1, 2, 2, 3, 2, 1,   0.1, 1, 2, 3, 4, 5, 5, 4,   4, 3, 3};

static_assert(sizeof(valence) == sizeof(covalent_radius), "wrong number of elements");

int const num_elements = static_cast<int>(sizeof(covalent_radius) / sizeof(double));

/* symmetric 3x3 matrices: orthonormal basis of six matrices */
int const voigt[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};

double
voigt_norm(int m__)
{
    return (m__ < 3) ? 1.0 : 1.0 / std::sqrt(2.0);
}

r3::matrix<double>
strain_matrix(double const* e__)
{
    r3::matrix<double> f;
    for (int x : {0, 1, 2}) {
        for (int y : {0, 1, 2}) {
            f(x, y) = (x == y) ? 1 : 0;
        }
    }
    for (int m = 0; m < 6; m++) {
        int a = voigt[m][0];
        int b = voigt[m][1];
        f(a, b) += e__[m] * voigt_norm(m);
        if (a != b) {
            f(b, a) += e__[m] * voigt_norm(m);
        }
    }
    return f;
}

/// Call f(ia, ja, d) for all pairs closer than rmax; d is the vector from ia to an image of ja.
void
for_neighbours(Geometry const& g__, double rmax__, std::function<void(int, int, r3::vector<double> const&)> const& f__)
{
    /* distance between lattice planes gives the number of translations */
    auto inv = inverse(g__.lattice);
    int nt[3];
    for (int x : {0, 1, 2}) {
        double len = std::sqrt(std::pow(inv(x, 0), 2) + std::pow(inv(x, 1), 2) + std::pow(inv(x, 2), 2));
        nt[x]      = static_cast<int>(std::ceil(rmax__ * len)) + 1;
    }
    int na = static_cast<int>(g__.positions.size());
    for (int ia = 0; ia < na; ia++) {
        for (int ja = 0; ja < na; ja++) {
            r3::vector<double> d0;
            for (int x : {0, 1, 2}) {
                d0[x] = g__.positions[ja][x] - g__.positions[ia][x];
                d0[x] -= std::round(d0[x]);
            }
            for (int i = -nt[0]; i <= nt[0]; i++) {
                for (int j = -nt[1]; j <= nt[1]; j++) {
                    for (int k = -nt[2]; k <= nt[2]; k++) {
                        if (ia == ja && i == 0 && j == 0 && k == 0) {
                            continue;
                        }
                        auto d = dot(g__.lattice, r3::vector<double>(d0[0] + i, d0[1] + j, d0[2] + k));
                        if (d.length() < rmax__) {
                            f__(ia, ja, d);
                        }
                    }
                }
            }
        }
    }
}

double
dot_product(std::vector<double> const& a__, std::vector<double> const& b__)
{
    double s{0};
    for (size_t i = 0; i < a__.size(); i++) {
        s += a__[i] * b__[i];
    }
    return s;
}

std::vector<double>
multiply(std::vector<double> const& h__, std::vector<double> const& x__)
{
    size_t n = x__.size();
    std::vector<double> y(n, 0);
    for (size_t j = 0; j < n; j++) {
        for (size_t i = 0; i < n; i++) {
            y[i] += h__[i + n * j] * x__[j];
        }
    }
    return y;
}

} // namespace

int
atomic_number(std::string const& symbol__)
{
    std::string s;
    for (auto c : symbol__) {
        if (std::isalpha(static_cast<unsigned char>(c)) && s.size() < 2) {
            s += s.empty() ? std::toupper(c) : std::tolower(c);
        } else if (!std::isspace(static_cast<unsigned char>(c))) {
            break;
        }
    }
    for (int len : {2, 1}) {
        for (int z = 1; z < num_elements; z++) {
            if (s.substr(0, len) == symbols[z]) {
                return z;
            }
        }
    }
    return 0;
}

double
shortest_distance(Geometry const& g__, int& ia__, int& ja__)
{
    /* atoms are never further from their own images than the shortest lattice vector */
    double rmax{std::numeric_limits<double>::max()};
    for (int i : {0, 1, 2}) {
        rmax = std::min(rmax, r3::vector<double>(g__.lattice(0, i), g__.lattice(1, i), g__.lattice(2, i)).length());
    }
    rmax = std::min(rmax * 1.0001, 8.0);
    double dmin{rmax};
    for_neighbours(g__, rmax, [&](int ia, int ja, r3::vector<double> const& d) {
        if (d.length() < dmin) {
            dmin = d.length();
            ia__ = ia;
            ja__ = ja;
        }
    });
    return dmin;
}

Geometry_optimizer::Geometry_optimizer(Geometry const& start__, std::vector<int> const& zn__, bool relax_cell__,
                                       double max_displacement__, double max_strain__)
    : relax_cell_(relax_cell__)
    , na_(static_cast<int>(start__.positions.size()))
    , ref_lattice_(start__.lattice)
    , inv_ref_lattice_(inverse(start__.lattice))
    , max_displacement_(max_displacement__)
    , max_strain_(max_strain__)
{
    n_ = 3 * na_ + (relax_cell_ ? 6 : 0);
    x_ = std::vector<double>(n_, 0);
    for (int ia = 0; ia < na_; ia++) {
        auto r = dot(ref_lattice_, start__.positions[ia]);
        for (int x : {0, 1, 2}) {
            x_[3 * ia + x] = r[x];
        }
    }
    x_trial_ = x_;
    init_hessian(zn__);
}

void
Geometry_optimizer::init_hessian(std::vector<int> const& zn__)
{
    double const ang2bohr{1.8897261246};

    h_ = std::vector<double>(n_ * n_, 0);
    /* keeps the matrix positive when there are no close neighbours and for the shift of all atoms */
    for (int i = 0; i < 3 * na_; i++) {
        h_[i + n_ * i] = 2.5e-3;
    }
    double omega = std::abs(ref_lattice_.det());
    for (int i = 3 * na_; i < n_; i++) {
        /* about 5 GPa */
        h_[i + n_ * i] = 1.7e-4 * omega;
    }
    /* all atoms with their neighbours in the original positions */
    auto g = geometry(x_);

    auto index = [&](int ia) {
        int z = zn__[ia];
        return (z > 0 && z < num_elements) ? z : 0;
    };
    /* weight of a bond falls with its length as the bond valence of Pauling: exp((R - d) / 0.37 A) */
    double const rmax{12.0};
    auto weight = [&](int ia, int ja, double d) {
        double r = (covalent_radius[index(ia)] + covalent_radius[index(ja)]) * ang2bohr;
        return std::exp(-(d - r) / (0.37 * ang2bohr));
    };
    std::vector<double> sum(na_, 0);
    for_neighbours(g, rmax,
                   [&](int ia, int ja, r3::vector<double> const& d) { sum[ia] += weight(ia, ja, d.length()); });

    for_neighbours(g, rmax, [&](int ia, int ja, r3::vector<double> const& d) {
        double len = d.length();
        /* Valence electrons of an atom are shared by its bonds and the energy of stretching is proportional to them:
         * k * d^2 = 1.24 Ha per electron gives the bulk modulus of metals, covalent and ionic crystals within a factor
         * of 1.4 (57 crystals, from K to diamond). Each pair is visited twice. */
        double s = weight(ia, ja, len) * std::sqrt(valence[index(ia)] * valence[index(ja)] / sum[ia] / sum[ja]);
        double k = 1.24 * s / len / len;
        if (k < 1e-7) {
            return;
        }
        /* change of the distance vector with all variables: d(delta) / dx is a list of (index, 3-vector) */
        std::vector<std::pair<int, r3::vector<double>>> b;
        for (int x : {0, 1, 2}) {
            r3::vector<double> v;
            v[x] = 1;
            if (ia != ja) {
                b.push_back({3 * ja + x, v});
                b.push_back({3 * ia + x, v * (-1.0)});
            }
        }
        if (relax_cell_) {
            for (int m = 0; m < 6; m++) {
                r3::vector<double> v;
                int p = voigt[m][0];
                int q = voigt[m][1];
                v[p] += d[q] * voigt_norm(m);
                if (p != q) {
                    v[q] += d[p] * voigt_norm(m);
                }
                b.push_back({3 * na_ + m, v});
            }
        }
        /* spring along the bond and a weaker one across */
        double const across{0.1};
        for (auto& b1 : b) {
            double r1 = dot(b1.second, d) / len;
            for (auto& b2 : b) {
                double r2 = dot(b2.second, d) / len;
                h_[b1.first + n_ * b2.first] += k * ((1 - across) * r1 * r2 + across * dot(b1.second, b2.second));
            }
        }
    });
}

void
Geometry_optimizer::set_hint(nlohmann::json const& hint__, bool check__)
{
    auto h0 = h_;
    try {
        h_ = hessian_from_hint(hint__, na_, relax_cell_, h0);
        /* this checks that the matrix is positive */
        newton_step(std::vector<double>(n_, 0));
    } catch (...) {
        h_ = h0;
        throw;
    }
    h_springs_   = h0;
    check_hint_  = check__;
    h_is_scaled_ = true;
}

void
Geometry_optimizer::symmetrize(std::vector<double>& x__) const
{
    if (symmetry_.size() < 2) {
        return;
    }
    std::vector<double> y(n_, 0);
    r3::matrix<double> e;
    r3::matrix<double> s;
    if (relax_cell_) {
        /* strain without the unit matrix */
        e = strain_matrix(&x__[3 * na_]);
        for (int x : {0, 1, 2}) {
            e(x, x) -= 1;
        }
    }
    for (auto const& op : symmetry_) {
        for (int ia = 0; ia < na_; ia++) {
            auto v = dot(op.R, r3::vector<double>(x__[3 * ia], x__[3 * ia + 1], x__[3 * ia + 2]));
            for (int x : {0, 1, 2}) {
                y[3 * op.sym_atom[ia] + x] += v[x] / symmetry_.size();
            }
        }
        if (relax_cell_) {
            s = s + dot(dot(op.R, e), transpose(op.R));
        }
    }
    if (relax_cell_) {
        for (int m = 0; m < 6; m++) {
            int a          = voigt[m][0];
            int b          = voigt[m][1];
            y[3 * na_ + m] = ((a == b) ? s(a, a) : s(a, b) + s(b, a)) * voigt_norm(m) / symmetry_.size();
        }
    }
    x__ = y;
}

Geometry
Geometry_optimizer::geometry(std::vector<double> const& x__) const
{
    Geometry g;
    g.lattice = relax_cell_ ? dot(strain_matrix(&x__[3 * na_]), ref_lattice_) : ref_lattice_;
    for (int ia = 0; ia < na_; ia++) {
        g.positions.push_back(dot(inv_ref_lattice_, r3::vector<double>(x__[3 * ia], x__[3 * ia + 1], x__[3 * ia + 2])));
    }
    return g;
}

std::vector<double>
Geometry_optimizer::gradient(std::vector<double> const& x__, std::vector<r3::vector<double>> const& forces__,
                             r3::matrix<double> const& stress__) const
{
    std::vector<double> g(n_, 0);
    r3::matrix<double> f = strain_matrix(std::vector<double>(6, 0).data());
    if (relax_cell_) {
        f = strain_matrix(&x__[3 * na_]);
    }
    /* sum of forces is zero up to the errors of the FFT grid */
    r3::vector<double> av;
    for (int ia = 0; ia < na_; ia++) {
        for (int x : {0, 1, 2}) {
            av[x] += forces__[ia][x] / na_;
        }
    }
    for (int ia = 0; ia < na_; ia++) {
        for (int x : {0, 1, 2}) {
            for (int y : {0, 1, 2}) {
                /* f is symmetric */
                g[3 * ia + x] -= f(x, y) * (forces__[ia][y] - av[y]);
            }
        }
    }
    if (relax_cell_) {
        /* dE/dF = omega * stress * F^{-T} */
        double omega = std::abs(dot(f, ref_lattice_).det());
        auto w       = dot(stress__, transpose(inverse(f)));
        for (int m = 0; m < 6; m++) {
            int a          = voigt[m][0];
            int b          = voigt[m][1];
            g[3 * na_ + m] = omega * voigt_norm(m) * ((a == b) ? w(a, a) : w(a, b) + w(b, a));
        }
    }
    return g;
}

void
Geometry_optimizer::update_hessian(std::vector<double> const& dx__, std::vector<double> const& dg__)
{
    auto hx    = multiply(h_, dx__);
    double xhx = dot_product(dx__, hx);
    double xg  = dot_product(dx__, dg__);
    if (num_steps_ == 1 && !h_springs_.empty() && xhx > 0) {
        hint_ratio_ = xg / xhx;
        if (check_hint_ && !(hint_ratio_ > 1 / max_hint_error && hint_ratio_ < max_hint_error)) {
            /* this crystal is not like the model: go on as without a hint */
            hint_dropped_ = true;
            h_is_scaled_  = false;
            h_            = h_springs_;
            h_first_      = h_springs_;
            hx            = multiply(h_, dx__);
            xhx           = dot_product(dx__, hx);
        }
        h_springs_.clear();
    }
    if (xhx <= 0) {
        return;
    }
    if (num_steps_ == 1 && xg > 0 && !h_is_scaled_) {
        /* the shape of the first matrix is better than its scale */
        double s = std::min(4.0, std::max(0.25, xg / xhx));
        for (auto& e : h_) {
            e *= s;
        }
        for (auto& e : hx) {
            e *= s;
        }
        xhx *= s;
    }
    /* damping of Powell keeps the matrix positive */
    double t{1};
    if (xg < 0.2 * xhx) {
        t = 0.8 * xhx / (xhx - xg);
    }
    std::vector<double> y(n_);
    for (int i = 0; i < n_; i++) {
        y[i] = t * dg__[i] + (1 - t) * hx[i];
    }
    double xy = dot_product(dx__, y);
    for (int j = 0; j < n_; j++) {
        for (int i = 0; i < n_; i++) {
            h_[i + n_ * j] += y[i] * y[j] / xy - hx[i] * hx[j] / xhx;
        }
    }
}

std::vector<double>
Geometry_optimizer::newton_step(std::vector<double> const& g__) const
{
    /* Cholesky decomposition, the matrix is small */
    auto l = h_;
    for (int j = 0; j < n_; j++) {
        double d = l[j + n_ * j];
        for (int k = 0; k < j; k++) {
            d -= l[j + n_ * k] * l[j + n_ * k];
        }
        if (!(d > 0)) {
            RTE_THROW("Hessian of the relaxation is not positive definite");
        }
        d             = std::sqrt(d);
        l[j + n_ * j] = d;
        for (int i = j + 1; i < n_; i++) {
            double s = l[i + n_ * j];
            for (int k = 0; k < j; k++) {
                s -= l[i + n_ * k] * l[j + n_ * k];
            }
            l[i + n_ * j] = s / d;
        }
    }
    std::vector<double> p(n_);
    for (int i = 0; i < n_; i++) {
        double s = -g__[i];
        for (int k = 0; k < i; k++) {
            s -= l[i + n_ * k] * p[k];
        }
        p[i] = s / l[i + n_ * i];
    }
    for (int i = n_ - 1; i >= 0; i--) {
        double s = p[i];
        for (int k = i + 1; k < n_; k++) {
            s -= l[k + n_ * i] * p[k];
        }
        p[i] = s / l[i + n_ * i];
    }
    return p;
}

Geometry
Geometry_optimizer::step(double energy__, std::vector<r3::vector<double>> const& forces__,
                         r3::matrix<double> const& stress__)
{
    auto g = gradient(x_trial_, forces__, stress__);
    symmetrize(g);

    bool accepted{true};
    if (num_steps_ > 0) {
        std::vector<double> dx(n_), dg(n_);
        for (int i = 0; i < n_; i++) {
            dx[i] = x_trial_[i] - x_[i];
            dg[i] = g[i] - g_[i];
        }
        update_hessian(dx, dg);
        /* the energy can grow a bit because of the noise of SCF */
        double expected = std::abs(dot_product(g_, dx));
        bool worse      = energy__ > e_ + 1e-6 && energy__ > e_ + 0.1 * expected;
        if (!same_energy_) {
            /* behind the minimum and steeper than before */
            worse = dot_product(g, dx) > expected;
        }
        if (worse && num_rejected_ < 20) {
            accepted = false;
            num_rejected_++;
            trust_ = std::max(0.05, 0.4 * trust_);
        } else {
            trust_ = std::min(2.0, 1.5 * trust_);
        }
    }
    if (accepted) {
        x_ = x_trial_;
        g_ = g;
        e_ = energy__;

        same_energy_ = true;
    }
    num_steps_++;

    std::vector<double> p;
    if (num_steps_ == 1) {
        h_first_ = h_;
    }
    try {
        p = newton_step(g_);
    } catch (std::exception const&) {
        /* gradients with a lot of noise can spoil the matrix */
        h_ = h_first_;
        p  = newton_step(g_);
    }
    symmetrize(p);

    /* limit the length of the step */
    double scale{1};
    for (int ia = 0; ia < na_; ia++) {
        double d = r3::vector<double>(p[3 * ia], p[3 * ia + 1], p[3 * ia + 2]).length();
        if (d > trust_ * max_displacement_) {
            scale = std::min(scale, trust_ * max_displacement_ / d);
        }
    }
    if (relax_cell_) {
        /* variables are strains of the first cell, the limit is for the strain of the present one */
        double size  = std::cbrt(std::abs(strain_matrix(&x_[3 * na_]).det()));
        double limit = trust_ * max_strain_ * size;
        for (int i = 3 * na_; i < n_; i++) {
            if (std::abs(p[i]) > limit) {
                scale = std::min(scale, limit / std::abs(p[i]));
            }
        }
    }
    for (int i = 0; i < n_; i++) {
        x_trial_[i] = x_[i] + scale * p[i];
    }
    return geometry(x_trial_);
}

void
Geometry_optimizer::new_basis(bool use_gradient__)
{
    same_energy_ = false;
    if (!use_gradient__) {
        /* start again from this point; zero displacement leaves the Hessian as it is */
        x_ = x_trial_;
    }
}

} // namespace sirius::stacked
