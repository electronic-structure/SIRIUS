/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <complex>
#include <cufft.h>

/// One in-place, dense 3D transform per band. The same plan serves both directions.
template <typename T>
class Hloc_cufft_plan
{
  private:
    cufftHandle plan_;
    int nr_;
    int batch_;

  public:
    Hloc_cufft_plan(int nx, int ny, int nz, int batch);
    ~Hloc_cufft_plan();
    Hloc_cufft_plan(Hloc_cufft_plan const&) = delete;
    Hloc_cufft_plan&
    operator=(Hloc_cufft_plan const&) = delete;

    void
    apply(int ng, int const* index, T const* ekin, T const* veff, std::complex<T> const* phi, std::complex<T>* hphi,
          std::complex<T>* buffer) const;
};
