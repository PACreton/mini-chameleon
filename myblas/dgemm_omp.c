/**
 *
 * @file dgemm_omp.c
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

/*

- openMP dgemm.
	 - 1) Toute les boucles a paralleliser ou pas?
	 - 2) Version scalaire ou bloquer?
	 - 3) Si blocker qu'elle serai la taille des blocks optimal.
- version tuiler dgemm avec starPU.
- comparaison des deux.

*/

#include "myblas.h"
#include <omp.h>
#include <stddef.h>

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


static inline void c_beta_init_helper(const int M, const int N, const double beta, const int ldc, double *C)
{
	// scale C once per element, column by column (stride 1)
	if (beta != 1 && beta != 0)
	{
		for (int j = 0; j < N; j++)
			for (int i = 0; i < M; i++)
				C[j * ldc + i] *= beta;
	}
	else if (beta == 0)
	{
		for (int j = 0; j < N; j++)
			for (int i = 0; i < M; i++)
				C[j * ldc + i] = 0;
	}
}


int dgemm_omp(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
				  CBLAS_TRANSPOSE transB, const int M, const int N,
				  const int K, const double alpha, const double *A,
				  const int lda, const double *B, const int ldb,
				  const double beta, double *C, const int ldc)
{
    (void)layout; // Column-major storage
    c_beta_init_helper(M, N, beta, ldc, C);
    if (alpha == 0.0 || K == 0)
        return ALGONUM_SUCCESS;

    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans)
        {   // NN
				#pragma omp parallel for schedule (runtime)
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    const double bval = alpha * B[j * ldb + k];
                    for(int i = 0; i < M; i++)
                    {
                        C[j * ldc + i] += A[k * lda + i] * bval;
                    }
                }
            }
        }
        else if (transB == CblasTrans)
        {   // NT
				#pragma omp parallel for schedule (runtime)
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    const double bval = alpha * B[k * ldb + j];
                    for(int i = 0; i < M; i++)
                    {
                        C[j * ldc + i] += A[k * lda + i] * bval;
                    }
                }
            }
        }
    } else if (transA == CblasTrans)
    {
        if (transB == CblasNoTrans)
        {   // TN
				#pragma omp parallel for schedule (runtime)
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    const double bval = alpha * B[j * ldb + k];
                    for(int i = 0; i < M; i++)
                    {
                        C[j * ldc + i] += A[i * lda + k] * bval;
                    }
                }
            }
        }
        else if (transB == CblasTrans)
        {   // TT
				#pragma omp parallel for schedule (runtime)
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    const double bval = alpha * B[k * ldb + j];
                    for(int i = 0; i < M; i++)
                    {
                        C[j * ldc + i] += A[i * lda + k] * bval;
                    }
                }
            }
        }
    }
    return ALGONUM_SUCCESS;
}


int dgemm_omp_opt( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *A,
               const int lda, const double *B, const int ldb,
               const double beta, double *C, const int ldc )
{
    (void)layout; // Column-major storage

    if (M == 0 || N == 0)
        return ALGONUM_SUCCESS;

    // NN : noyau 8x6 + blocage de cache. Autres cas : blocage de cache seul.
    const int is_nn = (transA == CblasNoTrans) && (transB == CblasNoTrans);

    // Un paquet de colonnes par thread, arrondi a un multiple de 6 pour le 8x6.
    const int nth = omp_get_max_threads();
    int width = (N + nth - 1) / nth;
    width = ((width + 5) / 6) * 6;

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < N; j += width)
    {
        const int nb = (N - j < width) ? N - j : width;
        const double *Bj = (transB == CblasNoTrans) ? B + (size_t)j * ldb : B + j;
        double       *Cj = C + (size_t)j * ldc;

        if (is_nn)
            dgemm_conf8x6_mkblocked( CblasColMajor, transA, transB, M, nb, K,
                                     alpha, A, lda, Bj, ldb, beta, Cj, ldc );
        else
            dgemm_blocked( CblasColMajor, transA, transB, M, nb, K,
                           alpha, A, lda, Bj, ldb, beta, Cj, ldc );
    }
    return ALGONUM_SUCCESS;
}


/**
 * @brief Registration function
 */
void dgemm_omp_init(void) __attribute__((constructor));
void dgemm_omp_init(void)
{
	static fct_list_t versions[] = {
		{
			.name = "omp",
			.helper = "Scalar OpenMP implementation of the dgemm",
			.fctptr = dgemm_omp
		},
		{
			.name = "omp_opt",
			.helper = "Vectorised 8x6 MK Blocked openMP implementation of the dgemm",
			.fctptr = dgemm_omp_opt
		}
	};

   size_t count = sizeof(versions) / sizeof(versions[0]);

	for (size_t i = 0; i < count; i++) {
		register_fct(&versions[i], ALGO_GEMM);
	}
}
