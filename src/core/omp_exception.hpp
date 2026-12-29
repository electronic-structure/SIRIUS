/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file omp_exception.hpp
 *
 *  \brief Carry an exception out of an OpenMP region.
 */

#ifndef __OMP_EXCEPTION_HPP__
#define __OMP_EXCEPTION_HPP__

#include <exception>
#include <mutex>

namespace sirius {

/// Catch the first exception inside of an OpenMP region and throw it again after the region.
/** An exception that leaves an OpenMP region terminates the program. */
class Omp_exception
{
  private:
    std::exception_ptr ptr_{nullptr};
    std::mutex mutex_;

  public:
    template <typename F>
    void
    run(F&& f__) noexcept
    {
        try {
            f__();
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!ptr_) {
                ptr_ = std::current_exception();
            }
        }
    }

    void
    rethrow()
    {
        if (ptr_) {
            std::rethrow_exception(ptr_);
        }
    }
};

} // namespace sirius

#endif
