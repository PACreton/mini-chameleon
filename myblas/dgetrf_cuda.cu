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

__global__ static void dgetf2_kernel(int M, int N, double *A, int lda) {
    for (int k = 0; k < min(M,N); ++k) {
        int tx = threadIdx.x;
        for (int row = k+1+tx; row < M; row += blockDim.x) {

            A[k*lda + row] = A[k*lda + row] / A[k*lda + k];

            for (int j = k + 1; j < N; ++j) {
                A[j*lda + row] = A[j*lda+row] - A[k*lda + row] * A[j*lda + k];
            }
        }
        __syncthreads();
    }
}


extern "C" int  dgetrf_cuda_wrapper(int M, int N, double *A, int lda) {
    int nb_threads = min(M - 1, 1024);

    dgetf2_kernel<<<1, nb_threads>>>(M, N, A, lda);

    CUDA_CHECK( cudaGetLastError() );
    CUDA_CHECK( cudaDeviceSynchronize() );

    return 0;
}
