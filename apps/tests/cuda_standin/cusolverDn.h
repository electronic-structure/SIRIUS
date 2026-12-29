/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* TEST ONLY. Stand-in for a header of the CUDA toolkit, see README.md in this folder. */

#ifndef __CUDA_STANDIN_CUSOLVER_H__
#define __CUDA_STANDIN_CUSOLVER_H__

#include "cublas_v2.h"

typedef enum
{
    CUSOLVER_STATUS_SUCCESS         = 0,
    CUSOLVER_STATUS_NOT_INITIALIZED = 1,
    CUSOLVER_STATUS_INVALID_VALUE   = 3,
    CUSOLVER_STATUS_INTERNAL_ERROR  = 7
} cusolverStatus_t;

typedef enum
{
    CUSOLVER_EIG_MODE_NOVECTOR = 0,
    CUSOLVER_EIG_MODE_VECTOR   = 1
} cusolverEigMode_t;

struct cusolverDnContext;
typedef struct cusolverDnContext* cusolverDnHandle_t;
struct cusolverDnParams;
typedef struct cusolverDnParams* cusolverDnParams_t;
struct syevjInfo;
typedef struct syevjInfo* syevjInfo_t;

cusolverStatus_t
cusolverDnCreate(cusolverDnHandle_t*);
cusolverStatus_t
cusolverDnDestroy(cusolverDnHandle_t);
cusolverStatus_t
cusolverDnSetStream(cusolverDnHandle_t, cudaStream_t);
cusolverStatus_t
cusolverDnCreateParams(cusolverDnParams_t*);
cusolverStatus_t
cusolverDnDestroyParams(cusolverDnParams_t);
cusolverStatus_t
cusolverDnCreateSyevjInfo(syevjInfo_t*);
cusolverStatus_t
cusolverDnDestroySyevjInfo(syevjInfo_t);
cusolverStatus_t
cusolverDnXsyevjSetSortEig(syevjInfo_t, int);

cusolverStatus_t
cusolverDnZheevjBatched_bufferSize(cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int n,
                                   cuDoubleComplex const* a, int lda, double const* w, int* lwork, syevjInfo_t,
                                   int batch);
cusolverStatus_t
cusolverDnZheevjBatched(cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int n, cuDoubleComplex* a, int lda,
                        double* w, cuDoubleComplex* work, int lwork, int* info, syevjInfo_t, int batch);
cusolverStatus_t
cusolverDnXsyevBatched_bufferSize(cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t, cublasFillMode_t,
                                  int64_t n, cudaDataType type_a, void const* a, int64_t lda, cudaDataType type_w,
                                  void const* w, cudaDataType type, size_t* bytes_device, size_t* bytes_host,
                                  int64_t batch);
cusolverStatus_t
cusolverDnXsyevBatched(cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t, cublasFillMode_t, int64_t n,
                       cudaDataType type_a, void* a, int64_t lda, cudaDataType type_w, void* w, cudaDataType type,
                       void* work_device, size_t bytes_device, void* work_host, size_t bytes_host, int* info,
                       int64_t batch);
cusolverStatus_t
cusolverDnXsyevd_bufferSize(cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t, cublasFillMode_t, int64_t n,
                            cudaDataType type_a, void const* a, int64_t lda, cudaDataType type_w, void const* w,
                            cudaDataType type, size_t* bytes_device, size_t* bytes_host);
cusolverStatus_t
cusolverDnXsyevd(cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t, cublasFillMode_t, int64_t n,
                 cudaDataType type_a, void* a, int64_t lda, cudaDataType type_w, void* w, cudaDataType type,
                 void* work_device, size_t bytes_device, void* work_host, size_t bytes_host, int* info);

#endif
