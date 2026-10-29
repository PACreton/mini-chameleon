#include "myblas.h"

// Exemple of ways to add additionnal parameters to your kernel
// See the registration function to change its value
static int dgemm_seq_block_size = -1;


int dgemm_myseq( CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA,
               CBLAS_TRANSPOSE transB, const int M, const int N,
               const int K, const double alpha, const double *A,
               const int lda, const double *B, const int ldb,
               const double beta, double *C, const int ldc )
{
    if (transA == CblasNoTrans)
    {
        if (transB == CblasNoTrans)
        {  // case 1, where A and B are not transposed
            for(int i = 0; i < M; i++)
            {
                for(int j = 0; j < N; j++)
                {
                    C[j * ldc + i] = beta * C[j * ldc + i];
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
                    C[j * ldc + i] = beta * C[j * ldc + i];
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
                    C[j * ldc + i] = beta * C[j * ldc + i];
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
                    C[j * ldc + i] = beta * C[j * ldc + i];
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



/* To make sure we use the right prototype */
static dgemm_fct_t valid_dgemm_seq __attribute__ ((unused)) = dgemm_myseq;

/* Declare the variable that will store the information about this version */
fct_list_t fct_dgemm_myseq;

/**
 * @brief Registration function
 */
void dgemm_myseq_init( void ) __attribute__( ( constructor ) );
void
dgemm_myseq_init( void )
{
    fct_dgemm_myseq.mpi    = 0;
    fct_dgemm_myseq.tiled  = 0;
    fct_dgemm_myseq.starpu = 0;
    fct_dgemm_myseq.name   = "myseq";
    fct_dgemm_myseq.helper = "Our Sequential version of DGEMM";
    fct_dgemm_myseq.fctptr = dgemm_myseq;
    fct_dgemm_myseq.next   = NULL;

    register_fct( &fct_dgemm_myseq, ALGO_GEMM );

    /* Read the value of dgemm_block_size */
    dgemm_seq_block_size = myblas_getenv_value_int( "BLOCKSIZE", 32 );
}