#include "myblas.h"

#define LOOP_ORDERS 4

// Exemple of ways to add additionnal parameters to your kernel
// See the registration function to change its value

// blocks for matrix A, M x K.
static int dgemm_seq_block_size_Mb = -1;
static int dgemm_seq_block_size_Kb = -1;
static int dgemm_seq_block_size_Nb = 1;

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


// ijk (theoretically third fastest, striding on A + dependencies on C in innermost loop + striding on C by ldc each j)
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

// jik (theoretically second fastest, same as ijk, but stride 1 on C each j, directly next element)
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


// kij (theoretically slowest, striding on C and B, but the C's in innermost are independant so will see)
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

// jki (theoretically fastest, no innermost loop dependencies on C, C and A of strides 1, and B reused then stride 1 on k loop)
int dgemm_myseq4( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *C, const int ldc )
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
                    double bval = alpha * B[j * ldb + k];
                    for(int i = 0; i < M; i++)
                    {
                        C[j * ldc + i] += A[k * lda + i] * bval;; // B[j * ldb + k] => have k (K) elements in a column, and have (N) columns.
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
                for(int k = 0; k < K; k++)
                {
                    double bval = alpha * B[j * ldb + k];
                    for(int i = 0; i < M; i++)
                    {
                        C[j * ldc + i] += A[i * lda + k] * bval; // here M and K are inversed for A.
                    }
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


static int inline dgemm_compute_tile(const int M, const int N, const int K, const double alpha,
                                     const double *blockA, const int lda, const double *restrict blockB, const int ldb,
                                     double *blockC, const int ldc)
{
    int remainder_loop = (dgemm_seq_block_size_Mb % 4 != 0) ? dgemm_seq_block_size_Mb % 4 : 0;
    // int end_i, end_j, end_k; // to compute based on what's remaining
    // loop supposant que les block sont mutliple de taille de la matrice, donc jamais de remainder.
    for(int j = 0; j < dgemm_seq_block_size_Nb; j++)
    {
        for(int k = 0; k < dgemm_seq_block_size_Kb; k++)
        {
            double bval = alpha * blockB[j * ldb + k];
            for(int i = 0; i < dgemm_seq_block_size_Mb; i+=4)
            {
                blockC[j * ldc + i] += blockA[k * lda + i] * bval;
                blockC[j * ldc + (i+1)] += blockA[k * lda + (i+1)] *bval;
                blockC[j * ldc + (i+2)] += blockA[k * lda + (i+2)] *bval;
                blockC[j * ldc + (i+3)] += blockA[k * lda + (i+3)] *bval;
            }
            for(int i = dgemm_seq_block_size_Mb - remainder_loop; i < dgemm_seq_block_size_Mb; i++)
            {
                blockC[j * ldc + i] += blockA[k * lda + i] * bval;
            }
        }
    }
    return ALGONUM_SUCCESS;
}


int dgemm_blocked(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *C, const int ldc )
{
    c_beta_init_helper(M, N, beta, ldc, C); // keeping it like this for now.
    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans) // case 0
        {
            for(int nb = 0; nb < N; nb += dgemm_seq_block_size_Nb){
            // on suppose pour le moment que nombre de block multiple de M , N, K.
                for(int kb = 0; kb < K; kb += dgemm_seq_block_size_Kb)
                {
                    for(int mb = 0; mb < M; mb += dgemm_seq_block_size_Mb)
                    {
                        dgemm_compute_tile(M, N, K, alpha, &A[kb * lda + mb], lda, &B[nb * ldb + kb], ldb,
                        &C[nb * ldc + mb], ldc);
                    }
                }
            }
        } else // case 1
        {
            // TODO
        }
    } else 
    {
        if (transB == CblasNoTrans) // case 2
        {
            // TODO
        } else 
        { // case 3
            // TODO
        }
    }
    return ALGONUM_SUCCESS;
}


int dgemm_myseq( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *A,
               const int lda, const double *restrict B, const int ldb,
               const double beta, double *C, const int ldc )
{
    // dgemm_myseq4(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc); // version scalaire.
    dgemm_blocked(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc); // version blocker.
}


/* To make sure we use the right prototype */

// static dgemm_fct_t valid_dgemm_seq[LOOP_ORDERS] __attribute__ ((unused)) = {dgemm_myseq1, dgemm_myseq2, dgemm_myseq3, dgemm_myseq4};
static dgemm_fct_t valid_dgemm_seq __attribute__ ((unused)) = dgemm_myseq;


/* Declare the variable that will store the information about this version */
// fct_list_t fct_dgemm_myseq[LOOP_ORDERS];
fct_list_t fct_dgemm_myseq;

/**
 * @brief Registration function
 */
void dgemm_myseq_init( void ) __attribute__( ( constructor ) );
void
dgemm_myseq_init( void )
{
    fct_dgemm_myseq.mpi = 0;
    fct_dgemm_myseq.tiled = 0;
    fct_dgemm_myseq.starpu = 0;
    fct_dgemm_myseq.name = "myseq";
    fct_dgemm_myseq.helper = "Sequential DGEMM";
    fct_dgemm_myseq.fctptr = valid_dgemm_seq;
    fct_dgemm_myseq.next = NULL;
    register_fct(&fct_dgemm_myseq, ALGO_GEMM);
    // static char names[LOOP_ORDERS][16] = { "myseq_ijk", "myseq_jik",
                                        //    "myseq_kij", "myseq_jki"};
    // static char helpers[LOOP_ORDERS][64] = {
    //     "Sequential DGEMM, loop order (i,j,k)",
    //     "Sequential DGEMM, loop order (j,i,k)",
    //     "Sequential DGEMM, loop order (k,i,j)",
    //     "Sequential DGEMM, loop order (j,k,i)" };

    // for ( int i = 0; i < LOOP_ORDERS; i++ ) {
    //     fct_dgemm_myseq[i].mpi    = 0;
    //     fct_dgemm_myseq[i].tiled  = 0;
    //     fct_dgemm_myseq[i].starpu = 0;
    //     fct_dgemm_myseq[i].name   = names[i];
    //     fct_dgemm_myseq[i].helper = helpers[i];
    //     fct_dgemm_myseq[i].fctptr = valid_dgemm_seq[i];
    //     fct_dgemm_myseq[i].next   = NULL;
    //     register_fct( &fct_dgemm_myseq[i], ALGO_GEMM );
    // }
    

    /* Read the value of dgemm_block_size */
    dgemm_seq_block_size_Mb = myblas_getenv_value_int( "BLOCKSIZE_MB", 32 );
    dgemm_seq_block_size_Kb = myblas_getenv_value_int( "BLOCKSIZE_KB", 32 );
    dgemm_seq_block_size_Nb = myblas_getenv_value_int( "BLOCKSIZE_NB", 32 );
    // dgemm_seq_block_size_Nb = 100;


    // printf("dgemm block size is : %d %d\n", dgemm_seq_block_size_Mb, dgemm_seq_block_size_Kb);
}