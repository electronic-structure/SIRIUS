/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file radial_table_cache.hpp
 *
 *  \brief Tables of radial integrals shared by all simulation contexts of a process.
 *
 *  The radial integrals of a species depend only on its radial functions and on the grid of q-points. When many
 *  crystals are computed in one process they are found once and then copied. The key is a hash of everything that goes
 *  into the integrals and not a file name, so the values are always the same as without the cache. The cache is off by
 *  default.
 */

#ifndef __RADIAL_TABLE_CACHE_HPP__
#define __RADIAL_TABLE_CACHE_HPP__

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "core/mpi/communicator.hpp"
#include "radial/spline.hpp"

namespace sirius {

/// Hash (128 bits) of all input data of a table.
class Radial_table_key
{
  private:
    std::string name_;
    std::array<uint64_t, 2> h_{0x9e3779b97f4a7c15ULL, 0xc2b2ae3d27d4eb4fULL};

    void
    add_word(uint64_t w__);

  public:
    explicit Radial_table_key(std::string name__);

    Radial_table_key&
    add(double const* data__, int n__);

    Radial_table_key&
    add(double x__)
    {
        return add(&x__, 1);
    }

    Radial_table_key&
    add(int i__);

    Radial_table_key&
    add(std::vector<double> const& v__)
    {
        return add(v__.data(), static_cast<int>(v__.size()));
    }

    Radial_table_key&
    add(Radial_grid<double> const& grid__);

    /// Grid and values of the function.
    Radial_table_key&
    add(Spline<double> const& f__);

    std::string
    str() const;
};

/// Process-wide switch and storage.
class Radial_table_cache
{
  public:
    struct Entry;

    /// Switch on; tables are also kept in the given directory if the name is not empty.
    static void
    enable(std::string const& directory__ = "");

    /// Switch off and forget all tables.
    static void
    disable();

    static bool
    enabled();

    /// Number of tables found in memory, read from disk and computed.
    static std::array<int, 3>
    counters();
};

/// Access to one table: the first thread computes it, the others wait and copy.
/** \code
    Radial_table_access table(comm, key, {&spline1, &spline2});
    if (table.load()) {
        // splines are ready
    } else {
        // compute splines (including spline coefficients)
        table.store();
    }
    \endcode
    Does nothing when the cache is off or when the table is distributed between several MPI ranks. */
class Radial_table_access
{
  private:
    std::shared_ptr<Radial_table_cache::Entry> entry_;
    std::vector<Spline<double>*> tables_;
    std::string key_;
    bool locked_{false};

    void
    unlock();

  public:
    Radial_table_access(mpi::Communicator const& comm__, Radial_table_key const& key__,
                        std::vector<Spline<double>*> tables__);
    Radial_table_access(Radial_table_access const&) = delete;
    Radial_table_access&
    operator=(Radial_table_access const&) = delete;
    ~Radial_table_access();

    bool
    load();

    void
    store();
};

} // namespace sirius

#endif
