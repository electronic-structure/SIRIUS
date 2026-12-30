/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file backend.cpp
 *
 *  \brief Selection of the backend of the stacked engine.
 */

#include <stdexcept>
#include "stacked/backend.hpp"
#include "stacked/backend_cuda.hpp"

namespace sirius::stacked {

/* defined in backend_cpu.cpp */
std::unique_ptr<Backend>
make_backend_cpu();

std::unique_ptr<Backend>
make_backend(std::string const& name__, [[maybe_unused]] double share__)
{
#if defined(SIRIUS_CUDA) || defined(SIRIUS_STACKED_CUDA_STANDIN)
    if (name__ == "cuda") {
        return make_backend_cuda(share__);
    }
#endif
#if defined(SIRIUS_CUDA)
    if (name__ == "auto" && have_cuda_device()) {
        return make_backend_cuda(share__);
    }
#endif
    if (name__ == "cpu" || name__ == "auto") {
        return make_backend_cpu();
    }
    throw std::runtime_error("stacked engine: backend '" + name__ + "' is not available");
}

} // namespace sirius::stacked
