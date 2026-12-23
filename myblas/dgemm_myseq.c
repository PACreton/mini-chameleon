#include "myblas.h"
#include "immintrin.h"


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
                C[j * ldc + i] *= beta;
    } else if (beta == 0)
    {
        for (int j = 0; j < N; j++)
            for (int i = 0; i < M; i++)
                C[j * ldc + i] = 0;
    }
} 



// ijk
int dgemm_myseq1( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *A,
               const int lda, const double *B, const int ldb,
               const double beta, double *C, const int ldc )
{
    c_beta_init_helper(M, N, beta, ldc, C);
    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans)
        {  // case 1, where A and B are not transposed
            for(int i = 0; i < M; i++)
            {
                for(int j = 0; j < N; j++)
                {
                    for(int k = 0; k < K; k++)
                    {
                        C[j * ldc + i] += alpha * A[k * lda + i] * B[j * ldb + k]; // B[j * ldb + k] => have k (K) elements in a column, and have (N) columns.
                    }
                }
            }
        } 
        else if (transB == CblasTrans)
        {   // case 2, where B only is transposed
            for(int i = 0; i < M; i++)
            {
                for(int j = 0; j < N; j++)
                {
                    for(int k = 0; k < K; k++)
                    {
                        C[j * ldc + i] += alpha * A[k * lda + i] * B[k * ldb + j]; // here K and N are inverted for B.
                    }
                }
            }
        }
    } else if (transA == CblasTrans)
    {
        if (transB == CblasNoTrans)
        {   // case 3 where A is transposed and B is not.
            for(int i = 0; i < M; i++)
            {
                for(int j = 0; j < N; j++)
                {
                    for(int k = 0; k < K; k++)
                    {
                        C[j * ldc + i] += alpha * A[i * lda + k] * B[j * ldb + k]; // here M and K are inversed for A.
                    }
                }
            }
        } 
        else if (transB == CblasTrans)
        {
            // case 4, both are transposed.
            for(int i = 0; i < M; i++)
            {
                for(int j = 0; j < N; j++)
                {
                    for(int k = 0; k < K; k++)
                    {
                        C[j * ldc + i] += alpha * A[i * lda + k] * B[k * ldb + j]; // M and K are inverted for A, K and N are inverted for B.
                    }
                }
            }
        }
    }
    return ALGONUM_SUCCESS;
}

// jik
int dgemm_myseq2( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *A,
               const int lda, const double *B, const int ldb,
               const double beta, double *C, const int ldc )
{
    c_beta_init_helper(M, N, beta, ldc, C);
    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans)
        {  // case 1, where A and B are not transposed
            for(int j = 0; j < N; j++)
            {
                for(int i = 0; i < M; i++)
                {
                    for(int k = 0; k < K; k++)
                    {
                        C[j * ldc + i] += alpha * A[k * lda + i] * B[j * ldb + k]; // B[j * ldb + k] => have k (K) elements in a column, and have (N) columns.
                    }
                }
            }
        } 
        else if (transB == CblasTrans)
        {   // case 2, where B only is transposed
            for(int j = 0; j < N; j++)
            {
                for(int i = 0; i < M; i++)
                {
                    for(int k = 0; k < K; k++)
                    {
                        C[j * ldc + i] += alpha * A[k * lda + i] * B[k * ldb + j]; // here K and N are inverted for B.
                    }
                }
            }
        }
    } else if (transA == CblasTrans)
    {
        if (transB == CblasNoTrans)
        {   // case 3 where A is transposed and B is not.
            for(int j = 0; j < N; j++)
            {
                for(int i = 0; i < M; i++)
                {
                    for(int k = 0; k < K; k++)
                    {
                        C[j * ldc + i] += alpha * A[i * lda + k] * B[j * ldb + k]; // here M and K are inversed for A.
                    }
                }
            }
        } 
        else if (transB == CblasTrans)
        {
            // case 4, both are transposed.
            for(int j = 0; j < N; j++)
            {
                for(int i = 0; i < M; i++)
                {
                    for(int k = 0; k < K; k++)
                    {
                        C[j * ldc + i] += alpha * A[i * lda + k] * B[k * ldb + j]; // M and K are inverted for A, K and N are inverted for B.
                    }
                }
            }
        }
    }
    return ALGONUM_SUCCESS;
}


// kij 
int dgemm_myseq3( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *A,
               const int lda, const double *B, const int ldb,
               const double beta, double *C, const int ldc )
{
    c_beta_init_helper(M, N, beta, ldc, C);

    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans)
        {  // case 1, where A and B are not transposed
            for(int k = 0; k < K; k++)
            {
                for(int i = 0; i < M; i++)
                {
                    for(int j = 0; j < N; j++)
                    {
                        C[j * ldc + i] += alpha * A[k * lda + i] * B[j * ldb + k]; // B[j * ldb + k] => have k (K) elements in a column, and have (N) columns.
                    }
                }
            }
        } 
        else if (transB == CblasTrans)
        {   // case 2, where B only is transposed
            for(int k = 0; k < K; k++)
            {
                for(int i = 0; i < M; i++)
                {
                    for(int j = 0; j < N; j++)
                    {
                        C[j * ldc + i] += alpha * A[k * lda + i] * B[k * ldb + j]; // here K and N are inverted for B.
                    }
                }
            }
        }
    } else if (transA == CblasTrans)
    {
        if (transB == CblasNoTrans)
        {   // case 3 where A is transposed and B is not.
            for(int k = 0; k < K; k++)
            {
                for(int i = 0; i < M; i++)
                {
                    for(int j = 0; j < N; j++)
                    {
                        C[j * ldc + i] += alpha * A[i * lda + k] * B[j * ldb + k]; // here M and K are inversed for A.
                    }
                }
            }
        } 
        else if (transB == CblasTrans)
        {
            // case 4, both are transposed.
            for(int k = 0; k < K; k++)
            {
                for(int i = 0; i < M; i++)
                {
                    for(int j = 0; j < N; j++)
                    {
                        C[j * ldc + i] += alpha * A[i * lda + k] * B[k * ldb + j]; // M and K are inverted for A, K and N are inverted for B.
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
    c_beta_init_helper(M, N, beta, ldc, C);
    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans)
        {  // case 1, where A and B are not transposed
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    register double bval = alpha * B[j * ldb + k];
                    for(int i = 0; i < M; i++)
                    {
                        C[j * ldc + i] += A[k * lda + i] * bval;
                    }
                }
            }
        } 
        else if (transB == CblasTrans)
        {   // case 2, where B only is transposed
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    double bval = alpha * B[k * ldb + j];
                    for(int i = 0; i < M; i++)
                    {
                        C[j * ldc + i] += A[k * lda + i] * bval; // here K and N are inverted for B.
                    }
                }
            }
        }
    } else if (transA == CblasTrans)
    {
        if (transB == CblasNoTrans)
        {   // case 3 where A is transposed and B is not.
            for(int j = 0; j < N; j++)
            {
                for(int i = 0; i < M; i++)
                {
                    double acc = 0;
                    for(int k = 0; k < K; k++)    
                    {
                        acc += A[i * lda + k] * B[j * ldb + k];
                    }
                    C[j * ldc + i] += alpha * acc ; // here M and K are inversed for A.
                }
            }
        } 
        else if (transB == CblasTrans)
        {
            // case 4, both are transposed.
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    double bval = alpha * B[k * ldb + j];
                    for(int i = 0; i < M; i++)
                    {
                        C[j * ldc + i] += A[i * lda + k] * bval; // M and K are inverted for A, K and N are inverted for B.
                    }
                }
            }
        }
    }
    return ALGONUM_SUCCESS;
}




/* ----------- Vectorised microkernels (register blocking) --------------*/




int dgemm_vseq_naive( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *restrict A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *restrict C, const int ldc )
{
    c_beta_init_helper(M, N, beta, ldc, C);
    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans)
        {  // case 1, where A and B are not transposed
            for(int j = 0; j < N; j++)
            {
                for(int k = 0; k < K; k++)
                {
                    int i = 0;
                    register double bval = alpha * B[j * ldb + k];
                    __m256d vbval = _mm256_set1_pd(bval);
                    for(; i + 3 < M; i+=4)
                    {
                        // C[j * ldc + i] += A[k * lda + i] * bval; // B[j * ldb + k] => have k (K) elements in a column, and have (N) columns.
                        __m256d a = _mm256_loadu_pd(&A[k * lda + i]);
                        __m256d c = _mm256_loadu_pd(&C[j * ldc + i]);
                        c = _mm256_fmadd_pd(a, vbval, c);
                        _mm256_storeu_pd(&C[j * ldc + i], c);
                    }
                    for(; i < M; i++)
                    {
                        C[j * ldc + i] += A[k * lda + i] * bval;
                    }
                }
            }
            return ALGONUM_SUCCESS;
        } else 
        {
            return ALGONUM_NOT_IMPLEMENTED;
        }
    }
    return ALGONUM_NOT_IMPLEMENTED;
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
    if (layout != CblasColMajor || transA != CblasNoTrans ||
        transB != CblasNoTrans || M % 12 != 0 || N % 4 != 0)
        return ALGONUM_NOT_IMPLEMENTED;

    if (alpha == 0.0 || K == 0) {
        if (beta != 1.0) {
            for (int j = 0; j < N; ++j) {
                for (int i = 0; i < M; ++i) {
                    const size_t p = (size_t)j * ldc + i;
                    C[p] = beta == 0.0 ? 0.0 : beta * C[p];
                }
            }
        }
        return ALGONUM_SUCCESS;
    }

    for (int j = 0; j < N; j += 4)
        for (int i = 0; i < M; i += 12)
            micro_dgemm_12x4_optalpha(i, j, alpha, K, A, lda, B, ldb, C, ldc, beta);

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
    if (layout != CblasColMajor || transA != CblasNoTrans ||
        transB != CblasNoTrans || M % 8 != 0 || N % 6 != 0)
        return ALGONUM_NOT_IMPLEMENTED;
    if (alpha == 0.0 || K == 0) {
        if (beta != 1.0) {
            for (int j = 0; j < N; ++j) {
                for (int i = 0; i < M; ++i) {
                    const size_t p = (size_t)j * ldc + i;
                    C[p] = beta == 0.0 ? 0.0 : beta * C[p];
                }
            }
        }
        return ALGONUM_SUCCESS;
    }

    for (int j = 0; j < N; j += 6)
        for (int i = 0; i < M; i += 8)
            micro_dgemm_8x6_optalpha(i, j, alpha, K, A, lda, B, ldb, C, ldc, beta);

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