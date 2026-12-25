#include "myblas.h"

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

template <int BS>
__global__ void
dgemm_smem_padding_kernel( int transA, int transB,
                    int M, int N, int K,
                    double alpha, const double *A, int lda,
                                  const double *B, int ldb,
                    double beta,        double *C, int ldc)
{
    __shared__ double sh_A[BS][BS+1];
    __shared__ double sh_B[BS][BS+1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.x * blockDim.x + tx;
    int col = blockIdx.y * blockDim.y + ty;

    double value = 0.0;
    for (int k = 0; k < K; k += BS) {
        sh_A[ty][tx] = (row < M && k+ty < K) ? ((transA) ? A[row*lda + (k+ty)] : A[(k+ty)*lda + row]) : 0.0;
        sh_B[ty][tx] = (col < N && k+tx < K) ? ((transB) ?  B[(k+tx)*ldb + col] : B[col*ldb + (k+tx)]) : 0.0;
        __syncthreads();

        for (int i = 0; i < BS; ++i)
            value += sh_A[tx][i] * sh_B[i][ty];
        __syncthreads();
    }

    if (row < M && col < N)
        C[col*ldc + row] = alpha*value + beta*C[col*ldc + row];
}


extern "C" int
dgemm_smem_padding_cuda_launch( int transA, int transB,
                   int M, int N, int K,
                   double alpha, const double *A, int lda,
                                 const double *B, int ldb,
                   double beta,        double *C, int ldc, int b)
{
    if ( ( M == 0 ) || ( N == 0 ) ) {
        return 0;
    }

    dim3 block(b, b);
    dim3 grid( ( M + b - 1 ) / b,
               ( N + b - 1 ) / b );
    switch (b) {
        case 8:
            dgemm_smem_padding_kernel<8><<<grid, block>>>( transA, transB, M, N, K,
                                                   alpha, A, lda, B, ldb,
                                                   beta,  C, ldc);
            break;
        case 16:
            dgemm_smem_padding_kernel<16><<<grid, block>>>( transA, transB, M, N, K,
                                                   alpha, A, lda, B, ldb,
                                                   beta,  C, ldc);
            break;
        case 32:
            dgemm_smem_padding_kernel<32><<<grid, block>>>( transA, transB, M, N, K,
                                                   alpha, A, lda, B, ldb,
                                                   beta,  C, ldc);
            break;
        default:
            fprintf(stderr, "BLOCK_SIZE=%d not supported\n", b);
            return -1;
    }

    CUDA_CHECK( cudaGetLastError() );
    CUDA_CHECK( cudaDeviceSynchronize() );

    return 0;
}
