/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* TEST ONLY. Stand-in for a header of the CUDA toolkit, see README.md in this folder. */

/* The complete CUDA backend, compiled as plain C++ against the stand-in headers of this folder. */
#if defined(__GNUC__) && !defined(__clang__)
/* arrays are read and then used under the same condition, which the compiler can't see through */
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#include "stacked/backend_cuda.cu"
