/**
 *
 * @file dgemm_tiled_omp.c
 *
 * @copyright 2019-2021 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief Template to develop the OpenMP version
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @date 2021-09-30
 *
 */
#include "myblas.h"

int dgemm_conf8x6_mkblocked( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
                             CBLAS_TRANSPOSE transB, const int M, const int N,
                             const int K, const double alpha, const double *A,
                             const int lda, const double *B, const int ldb,
                             const double beta, double *C, const int ldc );
int dgemm_blocked( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
                   CBLAS_TRANSPOSE transB, const int M, const int N,
                   const int K, const double alpha, const double *A,
                   const int lda, const double *B, const int ldb,
                   const double beta, double *C, const int ldc );


int dgemm_tiled_omp( CBLAS_LAYOUT layout,
                     CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB,
                     int M, int N, int K, int b,
                     double alpha, const double **A,
                                   const double **B,
                     double beta,        double **C )
{
    (void)layout; // Tuiles et contenu des tuiles en column-major

    /* Nombre de tuiles, arrondi au superieur */
    const int MT = my_iceil( M, b );
    const int NT = my_iceil( N, b );
    const int KT = my_iceil( K, b );

    // NN : noyau 8x6 + blocage de cache. Autres cas : blocage de cache seul.
    const int is_nn = (transA == CblasNoTrans) && (transB == CblasNoTrans);
    const dgemm_fct_t kernel = is_nn ? dgemm_conf8x6_mkblocked : dgemm_blocked;

    // Tuile (m,k) de op(A) : A[m * rsA + k * csA]. Tuile (k,n) de op(B) : B[k * rsB + n * csB].
    const int rsA = (transA == CblasNoTrans) ? 1  : KT;
    const int csA = (transA == CblasNoTrans) ? MT : 1;
    const int rsB = (transB == CblasNoTrans) ? 1  : NT;
    const int csB = (transB == CblasNoTrans) ? KT : 1;

    // m et n : une tuile de C par iteration. k reste sequentiel, car tous les k
    // modifient la meme tuile de C.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int n = 0; n < NT; n++)
    {
        for (int m = 0; m < MT; m++)
        {
            const int nn = (n == NT - 1) ? N - n * b : b;
            const int mm = (m == MT - 1) ? M - m * b : b;
            double   *Cmn = C[MT * n + m];

            // K == 0 : il reste seulement C <- beta * C.
            if (KT == 0)
                kernel( CblasColMajor, transA, transB, mm, nn, 0,
                        0.0, NULL, b, NULL, b, beta, Cmn, b );

            for (int k = 0; k < KT; k++)
            {
                const int    kk    = (k == KT - 1) ? K - k * b : b;
                const double lbeta = (k == 0) ? beta : 1.0; // beta une seule fois

                kernel( CblasColMajor, transA, transB, mm, nn, kk,
                        alpha, A[m * rsA + k * csA], b,
                               B[k * rsB + n * csB], b,
                        lbeta, Cmn, b );
            }
        }
    }
    return ALGONUM_SUCCESS;
}

/* To make sure we use the right prototype */
static dgemm_tiled_fct_t valid_dgemm_tiled_omp __attribute__ ((unused)) = dgemm_tiled_omp;

/* Declare the variable that will store the information about this version */
fct_list_t fct_dgemm_tiled_omp;

/**
 * @brief Registration function
 */
void dgemm_tiled_omp_init( void ) __attribute__( ( constructor ) );
void
dgemm_tiled_omp_init( void )
{
    fct_dgemm_tiled_omp.mpi    = 0;
    fct_dgemm_tiled_omp.tiled  = 1;
    fct_dgemm_tiled_omp.starpu = 0;
    fct_dgemm_tiled_omp.name   = "omp-t";
    fct_dgemm_tiled_omp.helper = "Tiled fork-join OpenMP implementation of the dgemm (8x6 MK kernel for NN)";
    fct_dgemm_tiled_omp.fctptr = dgemm_tiled_omp;
    fct_dgemm_tiled_omp.next   = NULL;

    register_fct( &fct_dgemm_tiled_omp, ALGO_GEMM );
}
