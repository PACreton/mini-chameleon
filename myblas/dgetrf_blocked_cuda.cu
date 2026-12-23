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

__global__ void trsm_lower_left(int M, int N, double *A, double *L, int lda) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    // TRSM en ligne car on connaît le triangle inférieur
    for (int j = 0; j < N; ++j) {
        for (int i = j + 1; i < M; ++i) {
            A[col*lda + i] = A[col*lda + i] - L[j*lda + i] * A[col*lda + j];
        }
    }
}

__global__ void trsm_upper_right(int M, int N, double *A, double * U, int lda) {
        int row = blockIdx.x * blockDim.x + threadIdx.x;
        // TRSM en colonne car on connait le triangle supérieur
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < j; ++k) {
                A[j*lda + row] = A[j*lda + row] - A[k*lda + row] * U[j*lda + k];
            }
            A[j*lda + row] = A[j*lda+row] / U[j*lda + j];
        }
}

extern "C" int  dgetrf_blocked_cuda_wrapper(int M, int N, double *A, int lda, int b) {
    for (int k = 0; k < min(M,N); k += b) {
        int ib  = min(b, min(M,N) - k);
        int nb_threads_dgetf2 = min(ib-1, 1024);
        // dgetf2 va commencer à A + k*b*lda + k*b
        if (ib > 1)
            dgetf2_kernel<<<1, nb_threads_dgetf2>>>(ib, ib, A + k*lda + k, lda);

        // Pour trsm_lower_left, on a b ligne et on commence à A + (k+1)*b*lda + k*b
        int n = N - (k + ib);
        if (n > 0) {
            int nb_threads_trsm_ll = min(n,256);
            dim3 grid = (n + nb_threads_trsm_ll - 1) / nb_threads_trsm_ll;
            trsm_lower_left<<<grid, nb_threads_trsm_ll>>>(ib, n, A + (k + ib) * lda + k, A + k * lda + k, lda);
        }
        // Pour trsm_upper_right, on a b colonne et on commence à A + k*b*lda + (k+1)*b
        int m  = M - (k + ib);
        if (m > 0) {
            int nb_threads_trsm_ur = min(m, 256);
            dim3 grid = (m + nb_threads_trsm_ur - 1) / nb_threads_trsm_ur;
            trsm_upper_right<<<grid, nb_threads_trsm_ur>>>(m, ib, A + k*lda + k + ib, A + k * lda + k, lda);
        }
        // Pour gemm, on commence à A + (k+1)*b*lda + (k+1)*b

    }
    CUDA_CHECK( cudaGetLastError() );
    CUDA_CHECK( cudaDeviceSynchronize() );

    return 0;
}
