/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cufft.h>

namespace sirius {

/// In-place dense C2C transforms for one batch of local Hamiltonian applications.
template <typename T>
class Hloc_cufft_plan
{
  private:
    cufftHandle plan_;
    int nr_{0};
    int batch_{0};

  public:
    Hloc_cufft_plan();
    ~Hloc_cufft_plan();
    Hloc_cufft_plan(Hloc_cufft_plan const&) = delete;
    Hloc_cufft_plan&
    operator=(Hloc_cufft_plan const&) = delete;

    /// Configure this handle once and return its workspace requirement in bytes.
    std::size_t
    make_plan(int nx, int ny, int nz, int batch);

    void
    set_work_area(void* workspace);

    /// The second input is null for a single spin channel. All data are on the GPU.
    void
    apply(int ng, int const* index, T const* ekin, std::array<T const*, 4> const& veff, int ld_in,
          std::array<std::complex<T> const*, 2> const& phi, int ld_out, std::array<std::complex<T>*, 2> const& hphi,
          std::complex<T>* buffer) const;
};

} // namespace sirius
