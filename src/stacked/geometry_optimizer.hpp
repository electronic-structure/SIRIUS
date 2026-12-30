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

#include "core/json.hpp"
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

/// Symmetry operation in Cartesian coordinates: it brings atom ia to the place of atom sym_atom[ia].
struct Symmetry_operation
{
    r3::matrix<double> R;
    std::vector<int> sym_atom;
};

/// BFGS in the space of atomic positions and strain.
/** The variables are the positions in a fixed reference cell and six components of the symmetric strain of this cell.
 *  The first Hessian comes from springs between neighbours with stiffness estimated from covalent radii, it couples
 *  atoms and strain. Good first Hessian is what makes the number of steps small.
 *
 *  Steps are projected on displacements and strains which keep the given symmetry. Without it the noise of forces and
 *  stress is enough to lose operations of a primitive cell, and then the irreducible set of k-points is wrong. */
class Geometry_optimizer
{
  private:
    bool relax_cell_{false};
    int na_{0};
    /* number of variables */
    int n_{0};
    r3::matrix<double> ref_lattice_;
    r3::matrix<double> inv_ref_lattice_;
    /* Hessian, column-major */
    std::vector<double> h_;
    /* the first one, a reserve */
    std::vector<double> h_first_;
    /* true if the Hessian comes from a model and its scale is good */
    bool h_is_scaled_{false};
    std::vector<Symmetry_operation> symmetry_;
    /* best point so far */
    std::vector<double> x_;
    std::vector<double> g_;
    double e_{0};
    /* false if the energy of the best point comes from another basis set */
    bool same_energy_{true};
    /* point for which forces are expected */
    std::vector<double> x_trial_;
    /* Hessian of springs, as long as a hint is in use */
    std::vector<double> h_springs_;
    double hint_ratio_{0};
    bool hint_dropped_{false};
    bool check_hint_{true};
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

    /// Remove the part of a vector (displacements and strain) that breaks the symmetry.
    void
    symmetrize(std::vector<double>& x__) const;

  public:
    /// Start from a geometry; zn are atomic numbers and are used only for the first Hessian.
    Geometry_optimizer(Geometry const& start__, std::vector<int> const& zn__, bool relax_cell__,
                       double max_displacement__ = 0.4, double max_strain__ = 0.04);

    /// Operations which must be kept; an empty list means no symmetry.
    void
    set_symmetry(std::vector<Symmetry_operation> symmetry__)
    {
        symmetry_ = std::move(symmetry__);
    }

    /// Take the first Hessian from the entry "relax_hint" of the input, see relax_hint.hpp.
    /** Throws if the hint doesn't fit; then the Hessian stays as it was.
     *  \param [in] check__  drop the hint if the first step shows that it is wrong. */
    void
    set_hint(nlohmann::json const& hint__, bool check__ = true);

    /// Curvature along the first step divided by the one of the hint; 0 as long as there was no second point.
    double
    hint_ratio() const
    {
        return hint_ratio_;
    }

    /// True if the first step showed that the hint is wrong and springs have replaced it.
    bool
    hint_dropped() const
    {
        return hint_dropped_;
    }

    /// A hint is dropped if its curvature along the first step is wrong by more than this factor.
    static constexpr double max_hint_error{2.5};

    /// Take energy, forces (Cartesian, Ha/bohr) and stress ((1/omega) dE/dstrain) and return the next geometry.
    Geometry
    step(double energy__, std::vector<r3::vector<double>> const& forces__, r3::matrix<double> const& stress__);

    /// The next energy comes from another basis set and can not be compared with the previous one.
    /** \param [in] use_gradient__  true if the previous gradient can still be used for the update of the Hessian. */
    void
    new_basis(bool use_gradient__);

    std::vector<double> const&
    hessian() const
    {
        return h_;
    }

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
