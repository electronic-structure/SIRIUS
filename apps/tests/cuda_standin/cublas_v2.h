/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* TEST ONLY. Stand-in for a header of the CUDA toolkit, see README.md in this folder. */

#ifndef __CUDA_STANDIN_CUBLAS_H__
#define __CUDA_STANDIN_CUBLAS_H__

#include "cuda_runtime.h"

typedef enum
{
    CUBLAS_STATUS_SUCCESS         = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_INVALID_VALUE   = 7
} cublasStatus_t;

typedef enum
{
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2
} cublasOperation_t;

typedef enum
{
    CUBLAS_FILL_MODE_LOWER = 0,
    CUBLAS_FILL_MODE_UPPER = 1
} cublasFillMode_t;

struct cublasContext;
typedef struct cublasContext* cublasHandle_t;

cublasStatus_t
cublasCreate(cublasHandle_t*);
cublasStatus_t
cublasDestroy(cublasHandle_t);
cublasStatus_t
cublasSetStream(cublasHandle_t, cudaStream_t);
cublasStatus_t
cublasZgemm(cublasHandle_t, cublasOperation_t, cublasOperation_t, int m, int n, int k, cuDoubleComplex const* alpha,
            cuDoubleComplex const* a, int lda, cuDoubleComplex const* b, int ldb, cuDoubleComplex const* beta,
            cuDoubleComplex* c, int ldc);
cublasStatus_t
cublasZgemmBatched(cublasHandle_t, cublasOperation_t, cublasOperation_t, int m, int n, int k,
                   cuDoubleComplex const* alpha, cuDoubleComplex const* const a[], int lda,
                   cuDoubleComplex const* const b[], int ldb, cuDoubleComplex const* beta, cuDoubleComplex* const c[],
                   int ldc, int batch);

#endif
