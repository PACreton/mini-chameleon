#include "myblas.h"

#include <cuda_runtime.h>
#include <stdio.h>

#define CUDA_CHECK(_call_)                                                     \
  do {                                                                         \
    cudaError_t _err_ = (_call_);                                              \
    if (_err_ != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,            \
              cudaGetErrorString(_err_));                                      \
      return -1;                                                               \
    }                                                                          \
  } while (0)

#define RT_LAUNCH(BS, RT)                                                      \
  if constexpr (sizeof(double) * BS * (RT * (2 * BS + 1) + 1) <= 48 * 1024) {  \
    if (b == BS && rt == RT) {                                                 \
      dgemm_rt_2D_kernel<BS, RT><<<grid, block>>>(                             \
          transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);       \
      CUDA_CHECK(cudaGetLastError());                                          \
      CUDA_CHECK(cudaDeviceSynchronize());                                     \
      return 0;                                                                \
    }                                                                          \
  }

#define BS_LAUNCH(X)                                                           \
  RT_LAUNCH(X, 1)                                                              \
  RT_LAUNCH(X, 2)                                                              \
  RT_LAUNCH(X, 3)                                                              \
  RT_LAUNCH(X, 4)                                                              \
  RT_LAUNCH(X, 5)                                                              \
  RT_LAUNCH(X, 6)                                                              \
  RT_LAUNCH(X, 7)                                                              \
  RT_LAUNCH(X, 8)

template <int BS, int RT>
__global__ void dgemm_rt_2D_kernel(int transA, int transB, int M, int N, int K,
                                   double alpha, const double *A, int lda,
                                   const double *B, int ldb, double beta,
                                   double *C, int ldc) {
  __shared__ double sh_A[BS * RT][BS + 1];
  __shared__ double sh_B[BS][(BS * RT) + 1];

  int tx = threadIdx.x;
  int ty = threadIdx.y;

  int row = blockIdx.x * (blockDim.x * RT) + tx;
  int col = blockIdx.y * (blockDim.y * RT) + ty;

  double value[RT][RT];
  for (int rrow = 0; rrow < RT; ++rrow)
      for (int rcol = 0; rcol < RT; ++rcol)
          value[rrow][rcol] = 0.0;

  for (int k = 0; k < K; k += BS) {
    for (int r = 0; r < RT; ++r) {
      sh_A[tx + (r * BS)][ty] =
          (row + (r * BS) < M && k + ty < K)
              ? ((transA) ? A[(row + (r * BS)) * lda + (k + ty)]
                          : A[(k + ty) * lda + row + (r * BS)])
              : 0.0;
      sh_B[tx][ty + (r * BS)] =
          (col + (r * BS) < N && (k + tx) < K)
              ? ((transB) ? B[(k + tx) * ldb + col + (r * BS)]
                          : B[(col + (r * BS)) * ldb + (k + tx)])
              : 0.0;
    }
    __syncthreads();

    for (int i = 0; i < BS; ++i) {
        for (int rrow = 0; rrow < RT; ++rrow)
            for (int rcol = 0; rcol < RT; ++rcol)
                value[rrow][rcol] += sh_A[tx + (rrow * BS)][i] * sh_B[i][ty + (rcol * BS)];
    }
    __syncthreads();
  }

  for (int rrow = 0; rrow < RT; ++rrow) {
      for (int rcol = 0; rcol < RT; ++rcol){
    if (row + (rrow * BS) < M && (col + (rcol * BS) < N))
      C[(col + (rcol * BS)) * ldc + row + (rrow * BS)] =
          alpha * value[rrow][rcol] + beta * C[(col + (rcol * BS)) * ldc + row + (rrow * BS)];
      }
  }
}

extern "C" int dgemm_rt_2D_cuda_launch(int transA, int transB, int M, int N,
                                       int K, double alpha, const double *A,
                                       int lda, const double *B, int ldb,
                                       double beta, double *C, int ldc, int b,
                                       int rt) {
  if ((M == 0) || (N == 0)) {
    return 0;
  }

  dim3 block(b, b);

  dim3 grid((M + b * rt - 1) / (b * rt), (N + b * rt - 1) / (b * rt));

  BS_LAUNCH(8)
  BS_LAUNCH(16)
  BS_LAUNCH(32)

#undef BS_LAUNCH
#undef RT_LAUNCH

  fprintf(stderr, "Wrong configuration\n");
  return -1;
}
