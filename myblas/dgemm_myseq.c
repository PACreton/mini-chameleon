#include "myblas.h"
#include "immintrin.h"
#include <stdlib.h>


// Exemple of ways to add additionnal parameters to your kernel
// See the registration function to change its value

// blocks for matrix A, M x K.
static int MB = -1;
static int KB = -1;
static int NB = 1;



/* -------------- Sequential different loop orders ----------------- */


static inline void c_beta_init_helper(const int M, const int N, const double beta, const int ldc, double * C)
{
    // scale C once per element, column by column (stride 1)
    if (beta != 1 && beta != 0)
    {
        for (int j = 0; j < N; j++)
            for (int i = 0; i < M; i++)
                C[(size_t)j * ldc + i] *= beta;
    } else if (beta == 0)
    {
        for (int j = 0; j < N; j++)
            for (int i = 0; i < M; i++)
                C[(size_t)j * ldc + i] = 0;
    }
} 



int dgemm_myseq1( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *restrict A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *restrict C, const int ldc )
{
    (void)layout; // Column-major storage
    c_beta_init_helper(M, N, beta, ldc, C);
    if (alpha == 0.0 || K == 0)
        return ALGONUM_SUCCESS;

    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans)
        {   // NN
            for(int i = 0; i < M; i++)
            {
                for(int j = 0; j < N; j++)
                {
                    double acc = 0.0;
                    for(int k = 0; k < K; k++)
                    {
                        acc += A[(size_t)k * lda + i] * B[(size_t)j * ldb + k];
                    }
                    C[(size_t)j * ldc + i] += alpha * acc;
                }
            }
        }
        else if (transB == CblasTrans)
        {   // NT
            for(int i = 0; i < M; i++)
            {
                for(int j = 0; j < N; j++)
                {
                    double acc = 0.0;
                    for(int k = 0; k < K; k++)
                    {
                        acc += A[(size_t)k * lda + i] * B[(size_t)k * ldb + j];
                    }
                    C[(size_t)j * ldc + i] += alpha * acc;
                }
            }
        }
    } else if (transA == CblasTrans)
    {
        if (transB == CblasNoTrans)
        {   // TN
            for(int i = 0; i < M; i++)
            {
                for(int j = 0; j < N; j++)
                {
                    double acc = 0.0;
                    for(int k = 0; k < K; k++)
                    {
                        acc += A[(size_t)i * lda + k] * B[(size_t)j * ldb + k];
                    }
                    C[(size_t)j * ldc + i] += alpha * acc;
                }
            }
        }
        else if (transB == CblasTrans)
        {   // TT
            for(int i = 0; i < M; i++)
            {
                for(int j = 0; j < N; j++)
                {
                    double acc = 0.0;
                    for(int k = 0; k < K; k++)
                    {
                        acc += A[(size_t)i * lda + k] * B[(size_t)k * ldb + j];
                    }
                    C[(size_t)j * ldc + i] += alpha * acc;
                }
            }
        }
    }
    return ALGONUM_SUCCESS;
}

// jik
int dgemm_myseq2( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *restrict A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *restrict C, const int ldc )
{
    (void)layout; // Column-major storage
    c_beta_init_helper(M, N, beta, ldc, C);
    if (alpha == 0.0 || K == 0)
        return ALGONUM_SUCCESS;

    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans)
        {   // NN
            for(int j = 0; j < N; j++)
            {
                for(int i = 0; i < M; i++)
                {
                    double acc = 0.0;
                    for(int k = 0; k < K; k++)
                    {
                        acc += A[(size_t)k * lda + i] * B[(size_t)j * ldb + k];
                    }
                    C[(size_t)j * ldc + i] += alpha * acc;
                }
            }
        }
        else if (transB == CblasTrans)
        {   // NT
            for(int j = 0; j < N; j++)
            {
                for(int i = 0; i < M; i++)
                {
                    double acc = 0.0;
                    for(int k = 0; k < K; k++)
                    {
                        acc += A[(size_t)k * lda + i] * B[(size_t)k * ldb + j];
                    }
                    C[(size_t)j * ldc + i] += alpha * acc;
                }
            }
        }
    } else if (transA == CblasTrans)
    {
        if (transB == CblasNoTrans)
        {   // TN
            for(int j = 0; j < N; j++)
            {
                for(int i = 0; i < M; i++)
                {
                    double acc = 0.0;
                    for(int k = 0; k < K; k++)
                    {
                        acc += A[(size_t)i * lda + k] * B[(size_t)j * ldb + k];
                    }
                    C[(size_t)j * ldc + i] += alpha * acc;
                }
            }
        }
        else if (transB == CblasTrans)
        {   // TT
            for(int j = 0; j < N; j++)
            {
                for(int i = 0; i < M; i++)
                {
                    double acc = 0.0;
                    for(int k = 0; k < K; k++)
                    {
                        acc += A[(size_t)i * lda + k] * B[(size_t)k * ldb + j];
                    }
                    C[(size_t)j * ldc + i] += alpha * acc;
                }
            }
        }
    }
    return ALGONUM_SUCCESS;
}


// kij
int dgemm_myseq3( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *restrict A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *restrict C, const int ldc )
{
    (void)layout; // Column-major storage
    c_beta_init_helper(M, N, beta, ldc, C);
    if (alpha == 0.0 || K == 0)
        return ALGONUM_SUCCESS;

    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans)
        {   // NN
            for(int k = 0; k < K; k++)
            {
                for(int i = 0; i < M; i++)
                {
                    const double aval = alpha * A[(size_t)k * lda + i];
                    for(int j = 0; j < N; j++)
                    {
                        C[(size_t)j * ldc + i] += aval * B[(size_t)j * ldb + k];
                    }
                }
            }
        }
        else if (transB == CblasTrans)
        {   // NT
            for(int k = 0; k < K; k++)
            {
                for(int i = 0; i < M; i++)
                {
                    const double aval = alpha * A[(size_t)k * lda + i];
                    for(int j = 0; j < N; j++)
                    {
                        C[(size_t)j * ldc + i] += aval * B[(size_t)k * ldb + j];
                    }
                }
            }
        }
    } else if (transA == CblasTrans)
    {
        if (transB == CblasNoTrans)
        {   // TN
            for(int k = 0; k < K; k++)
            {
                for(int i = 0; i < M; i++)
                {
                    const double aval = alpha * A[(size_t)i * lda + k];
                    for(int j = 0; j < N; j++)
                    {
                        C[(size_t)j * ldc + i] += aval * B[(size_t)j * ldb + k];
                    }
                }
            }
        }
        else if (transB == CblasTrans)
        {   // TT
            for(int k = 0; k < K; k++)
            {
                for(int i = 0; i < M; i++)
                {
                    const double aval = alpha * A[(size_t)i * lda + k];
                    for(int j = 0; j < N; j++)
                    {
                        C[(size_t)j * ldc + i] += aval * B[(size_t)k * ldb + j];
                    }
                }
            }
        }
    }
    return ALGONUM_SUCCESS;
}

// jki
int dgemm_myseq4( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *restrict A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *restrict C, const int ldc )
{
    (void)layout; // Column-major storage
    c_beta_init_helper(M, N, beta, ldc, C);
    if (alpha == 0.0 || K == 0)
        return ALGONUM_SUCCESS;

    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans)
        {   // NN
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    const double bval = alpha * B[(size_t)j * ldb + k];
                    for(int i = 0; i < M; i++)
                    {
                        C[(size_t)j * ldc + i] += A[(size_t)k * lda + i] * bval;
                    }
                }
            }
        }
        else if (transB == CblasTrans)
        {   // NT
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    const double bval = alpha * B[(size_t)k * ldb + j];
                    for(int i = 0; i < M; i++)
                    {
                        C[(size_t)j * ldc + i] += A[(size_t)k * lda + i] * bval;
                    }
                }
            }
        }
    } else if (transA == CblasTrans)
    {
        if (transB == CblasNoTrans)
        {   // TN
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    const double bval = alpha * B[(size_t)j * ldb + k];
                    for(int i = 0; i < M; i++)
                    {
                        C[(size_t)j * ldc + i] += A[(size_t)i * lda + k] * bval;
                    }
                }
            }
        }
        else if (transB == CblasTrans)
        {   // TT
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    const double bval = alpha * B[(size_t)k * ldb + j];
                    for(int i = 0; i < M; i++)
                    {
                        C[(size_t)j * ldc + i] += A[(size_t)i * lda + k] * bval;
                    }
                }
            }
        }
    }
    return ALGONUM_SUCCESS;
}


// Same loop selection as the original myseq_jki.
// The selected kernel applies beta to C exactly once.
int dgemm_myseq_adaptive( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
                          CBLAS_TRANSPOSE transB, const int M, const int N,
                          const int K, const double alpha, const double *restrict A,
                          const int lda, const double *restrict B, const int ldb,
                          const double beta, double *restrict C, const int ldc )
{
    // NN, NT, TT, TN: JKI
    return dgemm_myseq4(layout, transA, transB, M, N, K,
                        alpha, A, lda, B, ldb, beta, C, ldc);
}




/* ----------- Vectorised microkernels (register blocking) --------------*/




int dgemm_vseq_naive( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *restrict A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *restrict C, const int ldc )
{
    // En stockage par lignes, on utilise (A B)^T = B^T A^T.
    if(layout == CblasRowMajor)
        return dgemm_vseq_naive(CblasColMajor, transB, transA, N, M, K,
                                alpha, B, ldb, A, lda, beta, C, ldc);

    if(M == 0 || N == 0)
        return ALGONUM_SUCCESS;

    c_beta_init_helper(M, N, beta, ldc, C);
    if(alpha == 0.0 || K == 0)
        return ALGONUM_SUCCESS;

    // On traite 4 lignes de C à la fois, puis les lignes restantes en scalaire.
    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans)
        {   // NN
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    int i = 0;
                    register double bval = alpha * B[(size_t)j * ldb + k];
                    __m256d vbval = _mm256_set1_pd(bval);
                    for(; i <= M - 4; i+=4)
                    {
                        __m256d a = _mm256_loadu_pd(&A[(size_t)k * lda + i]);
                        __m256d c = _mm256_loadu_pd(&C[(size_t)j * ldc + i]);
                        c = _mm256_fmadd_pd(a, vbval, c);
                        _mm256_storeu_pd(&C[(size_t)j * ldc + i], c);
                    }
                    for(; i < M; i++)
                    {
                        C[(size_t)j * ldc + i] += A[(size_t)k * lda + i] * bval;
                    }
                }
            }
        }
        else
        {   // NT : seul l'indice de B change.
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    int i = 0;
                    register double bval = alpha * B[(size_t)k * ldb + j];
                    __m256d vbval = _mm256_set1_pd(bval);
                    for(; i <= M - 4; i+=4)
                    {
                        __m256d a = _mm256_loadu_pd(&A[(size_t)k * lda + i]);
                        __m256d c = _mm256_loadu_pd(&C[(size_t)j * ldc + i]);
                        c = _mm256_fmadd_pd(a, vbval, c);
                        _mm256_storeu_pd(&C[(size_t)j * ldc + i], c);
                    }
                    for(; i < M; i++)
                    {
                        C[(size_t)j * ldc + i] += A[(size_t)k * lda + i] * bval;
                    }
                }
            }
        }
    }
    else
    {
        if (transB == CblasNoTrans)
        {   // TN : les 4 valeurs de A sont espacées de lda.
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    int i = 0;
                    register double bval = alpha * B[(size_t)j * ldb + k];
                    __m256d vbval = _mm256_set1_pd(bval);
                    for(; i <= M - 4; i+=4)
                    {
                        __m256d a = _mm256_setr_pd(
                            A[(size_t)i       * lda + k],
                            A[(size_t)(i + 1) * lda + k],
                            A[(size_t)(i + 2) * lda + k],
                            A[(size_t)(i + 3) * lda + k]
                        );
                        __m256d c = _mm256_loadu_pd(&C[(size_t)j * ldc + i]);
                        c = _mm256_fmadd_pd(a, vbval, c);
                        _mm256_storeu_pd(&C[(size_t)j * ldc + i], c);
                    }
                    for(; i < M; i++)
                    {
                        C[(size_t)j * ldc + i] += A[(size_t)i * lda + k] * bval;
                    }
                }
            }
        }
        else
        {   // TT
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    int i = 0;
                    register double bval = alpha * B[(size_t)k * ldb + j];
                    __m256d vbval = _mm256_set1_pd(bval);
                    for(; i <= M - 4; i+=4)
                    {
                        __m256d a = _mm256_setr_pd(
                            A[(size_t)i       * lda + k],
                            A[(size_t)(i + 1) * lda + k],
                            A[(size_t)(i + 2) * lda + k],
                            A[(size_t)(i + 3) * lda + k]
                        );
                        __m256d c = _mm256_loadu_pd(&C[(size_t)j * ldc + i]);
                        c = _mm256_fmadd_pd(a, vbval, c);
                        _mm256_storeu_pd(&C[(size_t)j * ldc + i], c);
                    }
                    for(; i < M; i++)
                    {
                        C[(size_t)j * ldc + i] += A[(size_t)i * lda + k] * bval;
                    }
                }
            }
        }
    }
    return ALGONUM_SUCCESS;
}


// micro-kernel pour config 3x4
static inline void micro_dgemm_12x4(const int i, const int j, const double alpha, const int K,
                                    const double *A, const int lda, const double *B, const int ldb, 
                                    double *C, const int ldc)
{
    __m256d b;
    __m256d valpha = _mm256_set1_pd(alpha);
    // load des 12 accumulateur
    __m256d c0 = _mm256_loadu_pd(&C[j * ldc + i]);
    __m256d c1 = _mm256_loadu_pd(&C[j * ldc + (i+4)]);
    __m256d c2 = _mm256_loadu_pd(&C[j * ldc + (i+8)]);

    __m256d c3 = _mm256_loadu_pd(&C[(j+1) * ldc + i]);
    __m256d c4 = _mm256_loadu_pd(&C[(j+1) * ldc + (i+4)]);
    __m256d c5 = _mm256_loadu_pd(&C[(j+1) * ldc + (i+8)]);

    __m256d c6 = _mm256_loadu_pd(&C[(j+2) * ldc + i]);
    __m256d c7 = _mm256_loadu_pd(&C[(j+2) * ldc + (i+4)]);
    __m256d c8 = _mm256_loadu_pd(&C[(j+2) * ldc + (i+8)]);

    __m256d c9 = _mm256_loadu_pd(&C[(j+3) * ldc + i]);
    __m256d c10 = _mm256_loadu_pd(&C[(j+3) * ldc + (i+4)]);
    __m256d c11 = _mm256_loadu_pd(&C[(j+3) * ldc + (i+8)]);
    for(int k = 0; k < K; k++)
    {
        // chargement des 3 vecteur de A.
        __m256d a0 = _mm256_loadu_pd(&A[k * lda + i]);
        __m256d a1 = _mm256_loadu_pd(&A[k * lda + (i+4)]);
        __m256d a2 = _mm256_loadu_pd(&A[k * lda + (i+8)]);

        // premier broadcast de B
        b = _mm256_set1_pd(B[j * ldb + k]); // oublier de specifier mais y'a un broadcast d'un registre xmm derriere.
        b = _mm256_mul_pd(valpha, b);
        // mes FMA sur cette valeur de B
        c0 = _mm256_fmadd_pd(a0, b, c0);
        c1 = _mm256_fmadd_pd(a1, b, c1);
        c2 = _mm256_fmadd_pd(a2, b, c2);

        // deuxieme broadcast de B
        b = _mm256_set1_pd(B[(j+1) * ldb + k]);
        b = _mm256_mul_pd(valpha, b);
        // mes FMA sur cette valeur de B
        c3 = _mm256_fmadd_pd(a0, b, c3);
        c4 = _mm256_fmadd_pd(a1, b, c4);
        c5 = _mm256_fmadd_pd(a2, b, c5);

        // troisieme broadcast de B
        b = _mm256_set1_pd(B[(j+2) * ldb + k]);
        b = _mm256_mul_pd(valpha, b);
        c6 = _mm256_fmadd_pd(a0, b, c6);
        c7 = _mm256_fmadd_pd(a1, b, c7);
        c8 = _mm256_fmadd_pd(a2, b, c8);

        // quatrieme et dernier broadcast de B
        b = _mm256_set1_pd(B[(j+3) * ldb + k]);
        b = _mm256_mul_pd(valpha, b);
        c9 = _mm256_fmadd_pd(a0, b, c9);
        c10 = _mm256_fmadd_pd(a1, b, c10);
        c11 = _mm256_fmadd_pd(a2, b, c11);
    }
    // store des accumulateurs
    _mm256_storeu_pd(&C[j * ldc + i], c0);
    _mm256_storeu_pd(&C[j * ldc + (i+4)], c1);
    _mm256_storeu_pd(&C[j * ldc + (i+8)], c2);

    _mm256_storeu_pd(&C[(j+1) * ldc + i], c3);
    _mm256_storeu_pd(&C[(j+1) * ldc + (i+4)], c4);
    _mm256_storeu_pd(&C[(j+1) * ldc + (i+8)], c5);

    _mm256_storeu_pd(&C[(j+2) * ldc + i], c6);
    _mm256_storeu_pd(&C[(j+2) * ldc + (i+4)], c7);
    _mm256_storeu_pd(&C[(j+2) * ldc + (i+8)], c8);

    _mm256_storeu_pd(&C[(j+3) * ldc + i], c9);
    _mm256_storeu_pd(&C[(j+3) * ldc + (i+4)], c10);
    _mm256_storeu_pd(&C[(j+3) * ldc + (i+8)], c11);
}


static inline void store_column_12x4(double *dst,
                                     __m256d top, __m256d middle, __m256d bottom,
                                     __m256d valpha, double beta)
{
    top    = _mm256_mul_pd(valpha, top);
    middle = _mm256_mul_pd(valpha, middle);
    bottom = _mm256_mul_pd(valpha, bottom);

    // Si beta != 0, on mets a jour Cnew <- Cold * Beta + Acc (FMA).
    if (beta != 0.0) {
        const __m256d vbeta = _mm256_set1_pd(beta);
        top    = _mm256_fmadd_pd(vbeta, _mm256_loadu_pd(dst),     top);
        middle = _mm256_fmadd_pd(vbeta, _mm256_loadu_pd(dst + 4), middle);
        bottom = _mm256_fmadd_pd(vbeta, _mm256_loadu_pd(dst + 8), bottom);
    }
    _mm256_storeu_pd(dst,     top);
    _mm256_storeu_pd(dst + 4, middle);
    _mm256_storeu_pd(dst + 8, bottom);
}

static inline void micro_dgemm_12x4_optalpha(
    const int i, const int j, const double alpha, const int K,
    const double *A, const int lda, const double *B, const int ldb,
    double *C, const int ldc, const double beta)
{
    const __m256d zero = _mm256_setzero_pd();
    __m256d c0 = zero, c1  = zero, c2  = zero;
    __m256d c3 = zero, c4  = zero, c5  = zero;
    __m256d c6 = zero, c7  = zero, c8  = zero;
    __m256d c9 = zero, c10 = zero, c11 = zero;

    for (int k = 0; k < K; ++k) {
        const double *a = A + (size_t)k * lda + i;
        const __m256d a0 = _mm256_loadu_pd(a);
        const __m256d a1 = _mm256_loadu_pd(a + 4);
        const __m256d a2 = _mm256_loadu_pd(a + 8);

        __m256d b = _mm256_set1_pd(B[(size_t)j * ldb + k]);
        c0 = _mm256_fmadd_pd(a0, b, c0);
        c1 = _mm256_fmadd_pd(a1, b, c1);
        c2 = _mm256_fmadd_pd(a2, b, c2);

        b = _mm256_set1_pd(B[(size_t)(j + 1) * ldb + k]);
        c3 = _mm256_fmadd_pd(a0, b, c3);
        c4 = _mm256_fmadd_pd(a1, b, c4);
        c5 = _mm256_fmadd_pd(a2, b, c5);

        b = _mm256_set1_pd(B[(size_t)(j + 2) * ldb + k]);
        c6 = _mm256_fmadd_pd(a0, b, c6);
        c7 = _mm256_fmadd_pd(a1, b, c7);
        c8 = _mm256_fmadd_pd(a2, b, c8);

        b = _mm256_set1_pd(B[(size_t)(j + 3) * ldb + k]);
        c9  = _mm256_fmadd_pd(a0, b, c9);
        c10 = _mm256_fmadd_pd(a1, b, c10);
        c11 = _mm256_fmadd_pd(a2, b, c11);
    }

    const __m256d valpha = _mm256_set1_pd(alpha);
    double *dst = C + (size_t)j * ldc + i;
    // fonction inline, donc on peut se permetre de passer en parametre les registre
    store_column_12x4(dst + 0 * ldc, c0, c1,  c2,  valpha, beta);
    store_column_12x4(dst + 1 * ldc, c3, c4,  c5,  valpha, beta);
    store_column_12x4(dst + 2 * ldc, c6, c7,  c8,  valpha, beta);
    store_column_12x4(dst + 3 * ldc, c9, c10, c11, valpha, beta);
}


int dgemm_conf12x4(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
                   CBLAS_TRANSPOSE transB, const int M, const int N,
                   const int K, const double alpha, const double *restrict A,
                   const int lda, const double *restrict B, const int ldb,
                   const double beta, double *restrict C, const int ldc)
{
    if (layout != CblasColMajor || transA != CblasNoTrans || transB != CblasNoTrans ||
        M == 0 || N == 0 || K == 0 || alpha == 0.0)
        return dgemm_vseq_naive(layout, transA, transB, M, N, K,
                                alpha, A, lda, B, ldb, beta, C, ldc);

    int M12 = M - M % 12;
    int N4 = N - N % 4;

    for (int j = 0; j < N4; j += 4)
        for (int i = 0; i < M12; i += 12)
            micro_dgemm_12x4_optalpha(i, j, alpha, K, A, lda, B, ldb, C, ldc, beta);

    // Lignes du bas, seulement pour les N4 premières colonnes.
    if (M12 < M && N4 > 0)
        dgemm_vseq_naive(layout, transA, transB, M - M12, N4, K,
                        alpha, A + M12, lda, B, ldb, beta, C + M12, ldc);

    // Colonnes de droite, sur toute la hauteur (coin compris).
    if (N4 < N)
        dgemm_vseq_naive(layout, transA, transB, M, N - N4, K,
                        alpha, A, lda, B + (size_t)N4 * ldb, ldb,
                        beta, C + (size_t)N4 * ldc, ldc);

    return ALGONUM_SUCCESS;
}


static inline void store_column_8x6(double *dst, __m256d top, __m256d bottom,
                                    __m256d valpha, double beta)
{
    top    = _mm256_mul_pd(valpha, top);
    bottom = _mm256_mul_pd(valpha, bottom);
    // Si beta != 0, on mets a jour Cnew <- Cold * Beta + Acc (FMA).
    if (beta != 0.0) {
        const __m256d vbeta = _mm256_set1_pd(beta);
        top    = _mm256_fmadd_pd(vbeta, _mm256_loadu_pd(dst),     top);
        bottom = _mm256_fmadd_pd(vbeta, _mm256_loadu_pd(dst + 4), bottom);
    }
    _mm256_storeu_pd(dst,     top);
    _mm256_storeu_pd(dst + 4, bottom);
}


static inline void micro_dgemm_8x6_optalpha(
    const int i, const int j, const double alpha, const int K,
    const double *A, const int lda, const double *B, const int ldb,
    double *C, const int ldc, const double beta)
{
    const __m256d zero = _mm256_setzero_pd();
    __m256d c0 = zero, c1 = zero;
    __m256d c2 = zero, c3 = zero;
    __m256d c4 = zero, c5 = zero;
    __m256d c6 = zero, c7 = zero;
    __m256d c8 = zero, c9 = zero;
    __m256d c10 = zero, c11 = zero;

    for (int k = 0; k < K; ++k) {
        const double *a = A + (size_t)k * lda + i;
        const __m256d a0 = _mm256_loadu_pd(a);
        const __m256d a1 = _mm256_loadu_pd(a + 4);

        __m256d b = _mm256_set1_pd(B[(size_t)j * ldb + k]);
        c0 = _mm256_fmadd_pd(a0, b, c0);
        c1 = _mm256_fmadd_pd(a1, b, c1);

        b = _mm256_set1_pd(B[(size_t)(j + 1) * ldb + k]);
        c2 = _mm256_fmadd_pd(a0, b, c2);
        c3 = _mm256_fmadd_pd(a1, b, c3);

        b = _mm256_set1_pd(B[(size_t)(j + 2) * ldb + k]);
        c4 = _mm256_fmadd_pd(a0, b, c4);
        c5 = _mm256_fmadd_pd(a1, b, c5);

        b = _mm256_set1_pd(B[(size_t)(j + 3) * ldb + k]);
        c6 = _mm256_fmadd_pd(a0, b, c6);
        c7 = _mm256_fmadd_pd(a1, b, c7);

        b = _mm256_set1_pd(B[(size_t)(j + 4) * ldb + k]);
        c8 = _mm256_fmadd_pd(a0, b, c8);
        c9 = _mm256_fmadd_pd(a1, b, c9);

        b = _mm256_set1_pd(B[(size_t)(j + 5) * ldb + k]);
        c10 = _mm256_fmadd_pd(a0, b, c10);
        c11 = _mm256_fmadd_pd(a1, b, c11);
    }
    const __m256d valpha = _mm256_set1_pd(alpha);
    double *dst = C + (size_t)j * ldc + i;
    // fonction inline, donc on peut se permetre de passer en parametre les registre
    store_column_8x6(dst + 0 * ldc, c0,  c1,  valpha, beta);
    store_column_8x6(dst + 1 * ldc, c2,  c3,  valpha, beta);
    store_column_8x6(dst + 2 * ldc, c4,  c5,  valpha, beta);
    store_column_8x6(dst + 3 * ldc, c6,  c7,  valpha, beta);
    store_column_8x6(dst + 4 * ldc, c8,  c9,  valpha, beta);
    store_column_8x6(dst + 5 * ldc, c10, c11, valpha, beta);
}



int dgemm_conf8x6(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
                  CBLAS_TRANSPOSE transB, const int M, const int N,
                  const int K, const double alpha, const double *restrict A,
                  const int lda, const double *restrict B, const int ldb,
                  const double beta, double *restrict C, const int ldc)
{
    if (layout != CblasColMajor || transA != CblasNoTrans || transB != CblasNoTrans ||
        M == 0 || N == 0 || K == 0 || alpha == 0.0)
        return dgemm_vseq_naive(layout, transA, transB, M, N, K,
                                alpha, A, lda, B, ldb, beta, C, ldc);

    int M8 = M - M % 8;
    int N6 = N - N % 6;

    for (int j = 0; j < N6; j += 6)
        for (int i = 0; i < M8; i += 8)
            micro_dgemm_8x6_optalpha(i, j, alpha, K, A, lda, B, ldb, C, ldc, beta);

    // Lignes du bas, seulement pour les N6 premières colonnes.
    if (M8 < M && N6 > 0)
        dgemm_vseq_naive(layout, transA, transB, M - M8, N6, K,
                        alpha, A + M8, lda, B, ldb, beta, C + M8, ldc);

    // Colonnes de droite, sur toute la hauteur (coin compris).
    if (N6 < N)
        dgemm_vseq_naive(layout, transA, transB, M, N - N6, K,
                        alpha, A, lda, B + (size_t)N6 * ldb, ldb,
                        beta, C + (size_t)N6 * ldc, ldc);

    return ALGONUM_SUCCESS;
}



/* --------------- CACHE BLOCKING -------------- */




static inline int imin(int a, int b) { return a < b ? a : b; }

static inline void 
compute_block_dgemm(const int mb, const int nb, const int kb,
                    const double alpha,
                    const double *restrict A, const int rsA, const int csA,
                    const double *restrict B, const int rsB, const int csB,
                          double *restrict C, const int ldc)
{
    for(int j = 0; j < nb; j++)
    {
        for(int k = 0; k < kb; k++)
        {
            double bval = alpha * B[j * csB + k * rsB];
            if (rsA == 1) // A pas transposer
            {
                for(int i = 0 ; i < mb; i++)
                    C[j * ldc + i] += A[k * csA + i] * bval; // pas constant donc tres facilement vectorisable.
            } else 
            {
                for(int i = 0; i < mb; i++)
                    C[j * ldc + i] += A[i * rsA + k] * bval; // pas de lda, lent.
            }
        }
    }
}


int dgemm_blocked( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *restrict A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *restrict C, const int ldc )
{
    c_beta_init_helper(M, N, beta, ldc, C);
    int rsA = (transA == CblasNoTrans) ? 1 : lda;
    int csA = (transA == CblasNoTrans) ? lda : 1;
    int rsB = (transB == CblasNoTrans) ? 1 : ldb;
    int csB = (transB == CblasNoTrans) ? ldb : 1;
    for(int jj = 0; jj < N; jj += NB)
    {
        int nb = imin(NB, N - jj);
        for(int kk = 0; kk < K; kk += KB)
        {
            int kb = imin(KB, K - kk);
            for(int ii = 0; ii < M; ii += MB)
            {
                int mb = imin(MB, M - ii);
                compute_block_dgemm(mb, nb, kb, alpha,
                                    A + kk * csA + ii * rsA, rsA, csA, // debut du bloc op(A)(ii, kk) = A[kk * lda + ii] ou A[ii * lda + kk]
                                    B + jj * csB + kk * rsB, rsB, csB, // debut du block op(B)(kk, jj) = B[jj * ldb + kk] ou B[kk * ldb + jj]
                                    C + jj * ldc + ii, ldc);
            }
        }
    }

    
    return ALGONUM_SUCCESS;
}

/* -------------- Blocking + microkernel --------------- */

int dgemm_conf8x6_kblocked( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *restrict A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *restrict C, const int ldc )
{
    if (layout != CblasColMajor || transA != CblasNoTrans || transB != CblasNoTrans ||
        M == 0 || N == 0 || K == 0 || alpha == 0.0)
        return dgemm_vseq_naive(layout, transA, transB, M, N, K,
                                alpha, A, lda, B, ldb, beta, C, ldc);

    for (int kk = 0; kk < K; )
    {
        const int kb = imin(K - kk, KB);
        const double beta_local = (kk == 0) ? beta : 1.0;

        const double *A_panel = A + (size_t)kk * lda;
        const double *B_panel = B + kk;

        dgemm_conf8x6(layout, transA, transB, M, N, kb,
                      alpha, A_panel, lda, B_panel, ldb, beta_local, C, ldc);
        kk += kb;
    }
    return ALGONUM_SUCCESS;
}

int dgemm_conf8x6_mkblocked( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *restrict A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *restrict C, const int ldc )
{
    if (layout != CblasColMajor || transA != CblasNoTrans || transB != CblasNoTrans ||
        M == 0 || N == 0 || K == 0 || alpha == 0.0)
        return dgemm_vseq_naive(layout, transA, transB, M, N, K,
                                alpha, A, lda, B, ldb, beta, C, ldc);

    for(int mm = 0; mm < M; )
    {
        const int mb = imin(M - mm, MB);
        for (int kk = 0; kk < K; )
        {
            const int kb = imin(K - kk, KB);
            const double beta_local = (kk == 0) ? beta : 1.0;

            const double *A_panel = A + (size_t)kk * lda + mm;
            const double *B_panel = B + kk;
            double *C_panel = C + mm;

            dgemm_conf8x6(layout, transA, transB, mb, N, kb,
                          alpha, A_panel, lda, B_panel, ldb, beta_local, C_panel, ldc);
            kk += kb;
        }
        mm += mb;
    }
    return ALGONUM_SUCCESS;
}

int dgemm_conf8x6_kmblocked( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *restrict A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *restrict C, const int ldc )
{
    if (layout != CblasColMajor || transA != CblasNoTrans || transB != CblasNoTrans ||
        M == 0 || N == 0 || K == 0 || alpha == 0.0)
        return dgemm_vseq_naive(layout, transA, transB, M, N, K,
                                alpha, A, lda, B, ldb, beta, C, ldc);

    for (int kk = 0; kk < K; ) {
        const int kb = imin(K - kk, KB);
        const double beta_local = (kk == 0) ? beta : 1.0;
        const double *B_panel = B + kk;

        for (int mm = 0; mm < M; ) {
            const int mb = imin(M - mm, MB);

            const double *A_panel = A + (size_t)kk * lda + mm;
            double *C_panel = C + mm;

            // Les boucles j et i et les bordures sont déjà dans dgemm_conf8x6.
            dgemm_conf8x6(layout, transA, transB, mb, N, kb,
                          alpha, A_panel, lda, B_panel, ldb, beta_local, C_panel, ldc);
            mm += mb;
        }
        kk += kb;
    }
    return ALGONUM_SUCCESS;
}









/* ----------------------------- Test packing ------------------------------------ */


int dgemm_conf8x6_kmblocked_packed( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *restrict A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *restrict C, const int ldc )
{
    if (layout != CblasColMajor || transA != CblasNoTrans || transB != CblasNoTrans ||
        M == 0 || N == 0 || K == 0 || alpha == 0.0)
        return dgemm_vseq_naive(layout, transA, transB, M, N, K,
                                alpha, A, lda, B, ldb, beta, C, ldc);

    // Un seul tampon pour tous les blocs de A.
    double *A_panel = malloc((size_t)imin(M, MB) * imin(K, KB) * sizeof(double));
    if (A_panel == NULL)
        return dgemm_conf8x6_kmblocked(layout, transA, transB, M, N, K,
                                      alpha, A, lda, B, ldb, beta, C, ldc);

    for (int kk = 0; kk < K; ) {
        const int kb = imin(K - kk, KB);
        const double beta_local = (kk == 0) ? beta : 1.0;
        const double *B_panel = B + kk;

        for (int mm = 0; mm < M; ) {
            const int mb = imin(M - mm, MB);
            const double *A_src = &A[(size_t)kk * lda + mm];
            double *C_panel = C + mm;

            for (int k = 0; k < kb; k++)
            {
                for (int i = 0; i < mb; i++)
                {
                    A_panel[(size_t)k * mb + i] = A_src[(size_t)k * lda + i];
                }
            }

            dgemm_conf8x6(layout, transA, transB, mb, N, kb,
                          alpha, A_panel, mb, B_panel, ldb, beta_local, C_panel, ldc);
            mm += mb;
        }
        kk += kb;
    }
    free(A_panel);
    return ALGONUM_SUCCESS;
}



/**
 * @brief Registration function
 */
void dgemm_myseq_init( void ) __attribute__( ( constructor ) );
void
dgemm_myseq_init( void )
{
    static fct_list_t versions[] = {
        {
            .name   = "myseq_ijk",
            .helper = "Sequential DGEMM ijk",
            .fctptr = dgemm_myseq1
        },
        {
            .name   = "myseq_jik",
            .helper = "Sequential DGEMM jik",
            .fctptr = dgemm_myseq2
        },
        {
            .name   = "myseq_kij",
            .helper = "Sequential DGEMM kij",
            .fctptr = dgemm_myseq3
        },
        {
            .name   = "myseq_jki",
            .helper = "Sequential DGEMM jki",
            .fctptr = dgemm_myseq4
        },
        {
            .name   = "myseq_adaptive",
            .helper = "Sequential DGEMM adaptive (JIK for TN, JKI otherwise)",
            .fctptr = dgemm_myseq_adaptive
        },
        {
            .name   = "myseq_avx",
            .helper = "Sequential DGEMM naive AVX2",
            .fctptr = dgemm_vseq_naive
        },
        {
            .name   = "myseq_12x4",
            .helper = "Sequential DGEMM register blocking 12x4",
            .fctptr = dgemm_conf12x4
        },
        {
            .name   = "myseq_8x6",
            .helper = "Sequential DGEMM register blocking 8x6",
            .fctptr = dgemm_conf8x6
        },
        {
            .name   = "myseq_blocked",
            .helper = "Sequential DGEMM cache blocking",
            .fctptr = dgemm_blocked
        },
        {
            .name   = "myseq_8x6_kblocked",
            .helper = "Sequential DGEMM K cache blocking + register blocking 8x6",
            .fctptr = dgemm_conf8x6_kblocked
        },
        {
            .name   = "myseq_8x6_mkblocked",
            .helper = "Sequential DGEMM MK cache blocking + register blocking 8x6",
            .fctptr = dgemm_conf8x6_mkblocked
        },
        {
            .name   = "myseq_8x6_kmblocked",
            .helper = "Sequential DGEMM KM cache blocking + register blocking 8x6",
            .fctptr = dgemm_conf8x6_kmblocked
        },
        {
            .name   = "myseq_Apacked",
            .helper = "Sequential DGEMM 8x6 + A packing",
            .fctptr = dgemm_conf8x6_kmblocked_packed
        }
    };

    size_t count = sizeof(versions) / sizeof(versions[0]);

    for (size_t i = 0; i < count; i++) {
        register_fct(&versions[i], ALGO_GEMM);
    }

    /* Read the value of dgemm_block_size */
    MB = myblas_getenv_value_int( "BLOCKSIZE_MB", 32 );
    if (MB < 1 ) MB = 1;
    KB = myblas_getenv_value_int( "BLOCKSIZE_KB", 32 );
    if (KB < 1 ) KB = 1;
    NB = myblas_getenv_value_int( "BLOCKSIZE_NB", 32 );
    if (NB < 1 ) NB = 1;
    // dgemm_seq_block_size_Nb = 100;


    // printf("dgemm block size is : %d %d\n", dgemm_seq_block_size_Mb, dgemm_seq_block_size_Kb);
}
