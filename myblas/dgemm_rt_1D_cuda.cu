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
  if constexpr (sizeof(double) * BS * (BS * (1 + RT) + 2) <= 48 * 1024) {      \
    if (b == BS && rt == RT) {                                                 \
      dgemm_rt_1D_kernel<BS, RT><<<grid, block>>>(                             \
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
__global__ void dgemm_rt_1D_kernel(int transA, int transB, int M, int N, int K,
                                   double alpha, const double *A, int lda,
                                   const double *B, int ldb, double beta,
                                   double *C, int ldc) {
  __shared__ double sh_A[BS][BS + 1];
  __shared__ double sh_B[BS][(BS * RT) + 1];

  int tx = threadIdx.x;
  int ty = threadIdx.y;

  int row = blockIdx.x * blockDim.x + tx;
  int col = blockIdx.y * (blockDim.y * RT) + ty;

  double value[RT];
  for (int r = 0; r < RT; ++r)
    value[r] = 0.0;

  for (int k = 0; k < K; k += BS) {
    sh_A[tx][ty] =
        (row < M && k + ty < K)
            ? ((transA) ? A[row * lda + (k + ty)] : A[(k + ty) * lda + row])
            : 0.0;
    for (int r = 0; r < RT; ++r)
      sh_B[tx][ty + (r*BS)] =
          ( col + (r*BS) < N && (k + tx) < K)
              ? ((transB) ? B[(k + tx) * ldb + col + (r*BS)] : B[(col + (r*BS))* ldb + (k + tx)])
              : 0.0;
    __syncthreads();

    for (int i = 0; i < BS; ++i) {
      double a = sh_A[tx][i];
      for (int r = 0; r < RT; ++r)
        value[r] += a * sh_B[i][ty + (r * BS)];
    }
    __syncthreads();
  }

    for (int r = 0; r < RT; ++r) {
      if (row < M && (col + (r * BS) < N))
          C[(col + (r*BS)) * ldc + row] = alpha * value[r] + beta * C[(col + (r*BS)) * ldc + row];
  }
}

extern "C" int dgemm_rt_1D_cuda_launch(int transA, int transB, int M, int N,
                                       int K, double alpha, const double *A,
                                       int lda, const double *B, int ldb,
                                       double beta, double *C, int ldc, int b,
                                       int rt) {
  if ((M == 0) || (N == 0)) {
    return 0;
  }

  dim3 block(b, b);

  dim3 grid((M + b - 1) / b, (N + b * rt - 1) / (b * rt));

  BS_LAUNCH(8)
  BS_LAUNCH(16)
  BS_LAUNCH(32)

#undef BS_LAUNCH
#undef RT_LAUNCH

  fprintf(stderr, "Wrong configuration\n");
  return -1;
}
