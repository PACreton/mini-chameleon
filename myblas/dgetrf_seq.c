/**
 *
 * @file dgetrf_seq.c
 *
 * @copyright 2019-2021 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief Basic sequential implementation of the dgetrf.
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @date 2021-09-21
 *
 */
#include "myblas.h"
#include <assert.h>


int
dgetrf2( CBLAS_LAYOUT layout, int M, int N, double *A, int lda )
{
    int m, n, k;
    int K = ( M > N ) ? N : M;

    for( k=0; k<K; k++ ) {
        for( m=k+1; m<M; m++ ) {
            A[ lda * k + m ] = A[ lda * k + m ] / A[ lda * k + k ];
            for( n=k+1; n<N; n++ ) {
                A[ lda * n + m ] = A[ lda * n + m ] - A[ lda * k + m ] * A[ lda * n + k ];
            }
        }
    }

    return ALGONUM_SUCCESS; /* Success */
}

int
dgetrf_block( CBLAS_LAYOUT layout, int M, int N, double *A, int lda ) {
    int BLOCK_SIZE = 4;
    int m,n,k;
    int K = ( M > N ) ? N : M;

    for( k=0; k<K; k +=  BLOCK_SIZE) {
        int bk = k + BLOCK_SIZE > K ? K - k : BLOCK_SIZE;
        dgetrf2(layout, bk, bk, A + lda * k + k, lda);

        for( n=k+bk; n<N; n += BLOCK_SIZE ) {
            int bn = n + BLOCK_SIZE > N ? N - n : BLOCK_SIZE;
            dtrsm('L', 'L', 'N', 'U', bk, bn, 1, A + lda * k + k, lda, A + lda * n + k, lda);
        }

        for( m=k+bk; m<M; m += BLOCK_SIZE ) {
            int bm = m + BLOCK_SIZE > M ? M - m : BLOCK_SIZE;
            dtrsm('R', 'U', 'N', 'N', bm, bk, 1, A + lda * k + k, lda, A + lda * k + m, lda);
        }

        for( m=k+bk; m<M; m += BLOCK_SIZE )
            for( n=k+bk; n<N; n += BLOCK_SIZE ) {
                int bm = m + BLOCK_SIZE > M ? M - m : BLOCK_SIZE;
                int bn = n + BLOCK_SIZE > N ? N - n : BLOCK_SIZE;
                dgemm_seq(layout, CblasNoTrans, CblasNoTrans, bm, bn, bk, -1, A + lda * k + m, lda, A + lda * n + k, lda, 1, A + lda * n + m, lda);
            }
    }

    return ALGONUM_SUCCESS;
}


int
dgetrf_seq( CBLAS_LAYOUT layout, int M, int N, double *A, int lda )
{
    int m, n, k;
    int K = ( M > N ) ? N : M;

    for( k=0; k<K; k++ ) {
        for( m=k+1; m<M; m++ ) {
            A[ lda * k + m ] = A[ lda * k + m ] / A[ lda * k + k ];
            for( n=k+1; n<N; n++ ) {
                A[ lda * n + m ] = A[ lda * n + m ] - A[ lda * k + m ] * A[ lda * n + k ];
            }
        }
    }

    return ALGONUM_SUCCESS; /* Success */
}

/* To make sure we use the right prototype */
static dgetrf_fct_t valid_dgetrf_seq __attribute__ ((unused)) = dgetrf_seq;

/* Declare the variable that will store the information about this version */
fct_list_t fct_dgetrf_seq;
fct_list_t fct_dgetrf_block;

/**
 * @brief Registration function
 */
void dgetrf_seq_init( void ) __attribute__( ( constructor ) );
void
dgetrf_seq_init( void )
{
    fct_dgetrf_seq.mpi    = 0;
    fct_dgetrf_seq.tiled  = 0;
    fct_dgetrf_seq.starpu = 0;
    fct_dgetrf_seq.name   = "seq";
    fct_dgetrf_seq.helper = "Basic sequential implementation of the dgetrf";
    fct_dgetrf_seq.fctptr = dgetrf_seq;
    fct_dgetrf_seq.next   = NULL;

    register_fct( &fct_dgetrf_seq, ALGO_GETRF );

    fct_dgetrf_block.mpi    = 0;
    fct_dgetrf_block.tiled  = 0;
    fct_dgetrf_block.starpu = 0;
    fct_dgetrf_block.name   = "blocked";
    fct_dgetrf_block.helper = "Blocked implementation of the dgetrf";
    fct_dgetrf_block.fctptr = dgetrf_block;
    fct_dgetrf_block.next   = NULL;

    register_fct( &fct_dgetrf_block, ALGO_GETRF );
}
