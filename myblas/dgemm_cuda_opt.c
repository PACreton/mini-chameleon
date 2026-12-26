/**
 *
 * @file dgemm_cuda.c
 *
 * @copyright 2019-2021 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief Template to develop the CUDA version of the dgemm.
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @date 2021-09-30
 *
 */
#include "myblas.h"
#include <string.h>

extern int dgemm_cuda_opt_launch( int transA, int transB,
                              int M, int N, int K,
                              double alpha, const double *A, int lda,
                                            const double *B, int ldb,
                              double beta,        double *C, int ldc );

int dgemm_cuda_opt  ( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *A,
               const int lda, const double *B, const int ldb,
               const double beta, double *C, const int ldc )
{
    if ( layout != CblasColMajor ) {
        return ALGONUM_NOT_IMPLEMENTED;
    }

    if ( dgemm_cuda_opt_launch( transA == CblasTrans, transB == CblasTrans,
                            M, N, K, alpha, A, lda, B, ldb,
                            beta, C, ldc ) != 0 ) {
        return ALGONUM_FAIL;
    }
    return ALGONUM_SUCCESS;
}

/* To make sure we use the right prototype */
static dgemm_fct_t valid_dgemm_cuda_opt __attribute__ ((unused)) = dgemm_cuda_opt;

/* Declare the variable that will store the information about this version */
fct_list_t fct_dgemm_cuda_opt;

/**
 * @brief Registration function
 */
void dgemm_cuda_opt_init( void ) __attribute__( ( constructor ) );
void
dgemm_cuda_opt_init( void )
{
    memset( &fct_dgemm_cuda_opt, 0, sizeof( fct_list_t ) );
    fct_dgemm_cuda_opt.cuda    = 1;
    fct_dgemm_cuda_opt.tiled   = 0;
    fct_dgemm_cuda_opt.name    = "cuda-opt";
    fct_dgemm_cuda_opt.helper  = "CUDA implementation with coalesced access of the dgemm";
    fct_dgemm_cuda_opt.fctptr  = dgemm_cuda_opt;
    fct_dgemm_cuda_opt.next    = NULL;

    register_fct( &fct_dgemm_cuda_opt, ALGO_GEMM );
}
