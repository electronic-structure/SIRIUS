/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* TEST ONLY. Stand-in for a header of the CUDA toolkit, see README.md in this folder. */

#ifndef __CUDA_STANDIN_CUFFT_H__
#define __CUDA_STANDIN_CUFFT_H__

#include "cuda_runtime.h"

typedef enum
{
    CUFFT_SUCCESS       = 0,
    CUFFT_INVALID_PLAN  = 1,
    CUFFT_INVALID_VALUE = 4,
    CUFFT_INVALID_SIZE  = 8,
    CUFFT_NO_WORKSPACE  = 13
} cufftResult;

typedef enum
{
    CUFFT_Z2Z = 0x69
} cufftType;

#define CUFFT_FORWARD -1
#define CUFFT_INVERSE 1

typedef int cufftHandle;
typedef cuDoubleComplex cufftDoubleComplex;

cufftResult
cufftCreate(cufftHandle*);
cufftResult
cufftDestroy(cufftHandle);
cufftResult
cufftSetAutoAllocation(cufftHandle, int);
cufftResult
cufftMakePlanMany(cufftHandle, int rank, int* n, int* inembed, int istride, int idist, int* onembed, int ostride,
                  int odist, cufftType, int batch, size_t* work_size);
cufftResult
cufftSetWorkArea(cufftHandle, void*);
cufftResult
cufftSetStream(cufftHandle, cudaStream_t);
cufftResult
cufftExecZ2Z(cufftHandle, cufftDoubleComplex* in, cufftDoubleComplex* out, int direction);

#endif
