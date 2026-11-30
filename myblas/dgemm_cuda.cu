#include <cuda_runtime.h>
#include <stdio.h>

#define CUDA_CHECK( _call_ )                                                \
    do {                                                                    \
        cudaError_t _err_ = (_call_);                                       \
        if ( _err_ != cudaSuccess ) {                                       \
            fprintf( stderr, "CUDA error %s:%d: %s\n",                      \
                     __FILE__, __LINE__, cudaGetErrorString( _err_ ) );     \
            return -1;                                                      \
        }                                                                   \
    } while ( 0 )

#define BLOCK_DIM 32

__global__ void
dgemm_naive_kernel( int transA, int transB,
                    int M, int N, int K,
                    double alpha, const double *A, int lda,
                                  const double *B, int ldb,
                    double beta,        double *C, int ldc )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if ( ( i >= M ) || ( j >= N ) ) {
        return;
    }

    double acc = 0.;
    for ( int k = 0; k < K; k++ ) {
        double a = transA ? A[ k + i * lda ] : A[ i + k * lda ];
        double b = transB ? B[ j + k * ldb ] : B[ k + j * ldb ];
        acc += a * b;
    }
    C[ i + j * ldc ] = alpha * acc + beta * C[ i + j * ldc ];
    
}


extern "C" int
dgemm_cuda_launch( int transA, int transB,
                   int M, int N, int K,
                   double alpha, const double *A, int lda,
                                 const double *B, int ldb,
                   double beta,        double *C, int ldc )
{
    if ( ( M == 0 ) || ( N == 0 ) ) {
        return 0;
    }

    dim3 block( BLOCK_DIM, BLOCK_DIM );
    dim3 grid( ( M + BLOCK_DIM - 1 ) / BLOCK_DIM,
               ( N + BLOCK_DIM - 1 ) / BLOCK_DIM );

    dgemm_naive_kernel<<< grid, block >>>( transA, transB, M, N, K,
                                           alpha, A, lda, B, ldb,
                                           beta,  C, ldc );

    CUDA_CHECK( cudaGetLastError() );      
    CUDA_CHECK( cudaDeviceSynchronize() ); 

    return 0;
}
