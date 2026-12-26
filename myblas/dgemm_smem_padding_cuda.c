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

static int dgemm_cuda_block_size = -1;

extern int dgemm_smem_padding_cuda_launch( int transA, int transB,
                              int M, int N, int K,
                              double alpha, const double *A, int lda,
                                            const double *B, int ldb,
                              double beta,        double *C, int ldc, int b);

int dgemm_smem_padding_cuda  ( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *A,
               const int lda, const double *B, const int ldb,
               const double beta, double *C, const int ldc )
{
    if ( layout != CblasColMajor ) {
        return ALGONUM_NOT_IMPLEMENTED;
    }

    if ( dgemm_smem_padding_cuda_launch( transA == CblasTrans, transB == CblasTrans,
                            M, N, K, alpha, A, lda, B, ldb,
                            beta, C, ldc, dgemm_cuda_block_size) != 0 ) {
        return ALGONUM_FAIL;
    }
    return ALGONUM_SUCCESS;
}

/* To make sure we use the right prototype */
static dgemm_fct_t valid_dgemm_smem_padding_cuda __attribute__ ((unused)) = dgemm_smem_padding_cuda;

/* Declare the variable that will store the information about this version */
fct_list_t fct_dgemm_smem_padding_cuda;

/**
 * @brief Registration function
 */
void dgemm_smem_padding_cuda_init( void ) __attribute__( ( constructor ) );
void
dgemm_smem_padding_cuda_init( void )
{
    memset( &fct_dgemm_smem_padding_cuda, 0, sizeof( fct_list_t ) );
    fct_dgemm_smem_padding_cuda.cuda    = 1;
    fct_dgemm_smem_padding_cuda.tiled   = 0;
    fct_dgemm_smem_padding_cuda.name    = "cuda-smem-pad";
    fct_dgemm_smem_padding_cuda.helper  = "CUDA shared memory implementation with padding of the dgemm";
    fct_dgemm_smem_padding_cuda.fctptr  = dgemm_smem_padding_cuda;
    fct_dgemm_smem_padding_cuda.next    = NULL;

    register_fct( &fct_dgemm_smem_padding_cuda, ALGO_GEMM );

    dgemm_cuda_block_size = myblas_getenv_value_int( "BLOCKSIZE", 32 );
}
