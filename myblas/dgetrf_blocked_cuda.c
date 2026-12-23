/**
 *
 * @file dgetrf_cuda.c
 *
 * @copyright 2019-2021 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief Template to develop the CUDA version of the dgetrf.
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @date 2021-09-21
 *
 */
#include "myblas.h"
#include <string.h>

static int dgetrf_cuda_block_size = -1;

extern int dgetrf_blocked_cuda_wrapper(int M, int N, double *A, int lda, int b);

int
dgetrf_blocked_cuda( CBLAS_LAYOUT layout, int M, int N, double *A, int lda)
{
    if ( layout != CblasColMajor ) {
           return ALGONUM_NOT_IMPLEMENTED;
    }

    if ( dgetrf_blocked_cuda_wrapper( M,N, A, lda, dgetrf_cuda_block_size) != 0 ) {
        return ALGONUM_FAIL;
    }
    return ALGONUM_SUCCESS;
}

/* To make sure we use the right prototype */
static dgetrf_fct_t valid_dgetrf_blocked_cuda __attribute__ ((unused)) = dgetrf_blocked_cuda;

/* Declare the variable that will store the information about this version */
fct_list_t fct_dgetrf_blocked_cuda;

/**
 * @brief Registration function
 */
void dgetrf_blocked_cuda_init( void ) __attribute__( ( constructor ) );
void
dgetrf_blocked_cuda_init( void )
{
    memset( &fct_dgetrf_blocked_cuda, 0, sizeof( fct_list_t ) );
    fct_dgetrf_blocked_cuda.cuda   = 1;
    fct_dgetrf_blocked_cuda.tiled  = 0;
    fct_dgetrf_blocked_cuda.name   = "cuda-b";
    fct_dgetrf_blocked_cuda.helper = "CUDA blocked implementation of the dgetrf";
    fct_dgetrf_blocked_cuda.fctptr = dgetrf_blocked_cuda;
    fct_dgetrf_blocked_cuda.next   = NULL;

    register_fct( &fct_dgetrf_blocked_cuda, ALGO_GETRF );

    dgetrf_cuda_block_size = myblas_getenv_value_int( "BLOCKSIZE", 32 );
}
