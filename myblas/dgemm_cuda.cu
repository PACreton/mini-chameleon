#include <cuda.h>
#include <cuda_runtime.h>
#include <helper_cuda.h>

__global__ void dgemm() {

}

extern  "C" void dgemm_wrapper() 
{
    dgemm<<<1,1>>>();
}