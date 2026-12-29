/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file geometry_optimizer.hpp
 *
 *  \brief Quasi-Newton relaxation of atoms and lattice.
 */

#ifndef __STACKED_GEOMETRY_OPTIMIZER_HPP__
#define __STACKED_GEOMETRY_OPTIMIZER_HPP__

#include <string>
#include <vector>
#include "core/r3/r3.hpp"

namespace sirius::stacked {

/// Lattice (columns are lattice vectors, bohr) and fractional positions of atoms.
struct Geometry
{
    r3::matrix<double> lattice;
    std::vector<r3::vector<double>> positions;
};

/// BFGS in the space of atomic positions and strain.
/** The variables are the positions in a fixed reference cell and six components of the symmetric strain of this cell.
 *  The first Hessian comes from springs between neighbours with stiffness estimated from covalent radii, it couples
 *  atoms and strain. Good first Hessian is what makes the number of steps small. */
class Geometry_optimizer
{
  private:
    bool relax_cell_{false};
    int na_{0};
    /* number of variables */
    int n_{0};
    r3::matrix<double> ref_lattice_;
    r3::matrix<double> inv_ref_lattice_;
    /* fractional positions, not wrapped */
    std::vector<double> h_;
    /* best point so far */
    std::vector<double> x_;
    std::vector<double> g_;
    double e_{0};
    /* point for which forces are expected */
    std::vector<double> x_trial_;
    double trust_{1};
    int num_steps_{0};
    int num_rejected_{0};
    double max_displacement_{0};
    double max_strain_{0};

    void
    init_hessian(std::vector<int> const& zn__);

    std::vector<double>
    gradient(std::vector<double> const& x__, std::vector<r3::vector<double>> const& forces__,
             r3::matrix<double> const& stress__) const;

    void
    update_hessian(std::vector<double> const& dx__, std::vector<double> const& dg__);

    /// Solve H p = -g.
    std::vector<double>
    newton_step(std::vector<double> const& g__) const;

    Geometry
    geometry(std::vector<double> const& x__) const;

  public:
    /// Start from a geometry; zn are atomic numbers and are used only for the first Hessian.
    Geometry_optimizer(Geometry const& start__, std::vector<int> const& zn__, bool relax_cell__,
                       double max_displacement__ = 0.4, double max_strain__ = 0.04);

    /// Take energy, forces (Cartesian, Ha/bohr) and stress ((1/omega) dE/dstrain) and return the next geometry.
    Geometry
    step(double energy__, std::vector<r3::vector<double>> const& forces__, r3::matrix<double> const& stress__);

    /// The last calculation was done with another basis set: energies are not comparable, keep the Hessian.
    void
    restart();

    int
    num_rejected() const
    {
        return num_rejected_;
    }
};

/// Atomic number from a chemical symbol, 0 if unknown.
int
atomic_number(std::string const& symbol__);

/// Shortest distance between two atoms (including periodic images) in bohr and the indices of these atoms.
double
shortest_distance(Geometry const& g__, int& ia__, int& ja__);

} // namespace sirius::stacked

#endif
