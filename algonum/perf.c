/**
 *
 * @file perf.c
 *
 * @copyright 2019-2021 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief Performance measurement subroutines
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @author Emmanuel Agullo
 * @date 2021-09-30
 *
 */
#include "algonum.h"
#include "perf.h"
#include <stdio.h>
#include <stdlib.h>
#if defined(ENABLE_MPI)
#include <mpi.h>
#endif

/* TODO : move that into common.c when common.c will be moved to algonum lib */
option_t global_options = {
    .fct     = NULL,
    .P       = 1,
    .Q       = 1,
    .N       = 100,
    .M       = -'N',
    .K       = -'N',
    .b       = 320,
    .iter    = 1,
    .mpirank = 0,
    .mpisize = 1,
    .transA  = CblasNoTrans,
    .transB  = CblasNoTrans,
    .check   = 0
};

void perf(perf_t *p)
{
#if defined(ENABLE_MPI)
    MPI_Barrier( MPI_COMM_WORLD );
#endif
    // gettimeofday( p, NULL );
    clock_gettime(CLOCK_MONOTONIC, p);
}

void perf_diff(const perf_t *begin, perf_t *end)
{
    end->tv_sec  = end->tv_sec  - begin->tv_sec;
    end->tv_nsec = end->tv_nsec - begin->tv_nsec;
    if (end->tv_nsec < 0)
    {
        (end->tv_sec)--;
        end->tv_nsec += 1000000000L;
    }

    if ( (end->tv_sec  == 0) &&
         (end->tv_nsec == 0) )
    {
        end->tv_nsec = 1;
    }
}

void perf_printh(const perf_t *p)
{
    long m = p->tv_sec / 60;
    long s = p->tv_sec % 60; // seconds left over after removing whole minutes.
    long ms = p->tv_nsec / 1000000;
    long micros = (p->tv_nsec / 1000) % 1000;
    printf("%ld:%ld:%ld:%ld\n", m, s, ms, micros);
}

void perf_printmicro(const perf_t *p)
{
    /* total duration in microseconds: 1 s = 1e6 us, 1 ns = 1e-3 us */
    printf("%le\n", p->tv_sec * 1.e6 + p->tv_nsec * 1.e-3);
}

double perf_mflops(const perf_t *p, const double nb_op)
{
    // return nb_op / (p->tv_sec * 1.e6 + p->tv_usec);
    return (nb_op / ((p->tv_sec + (p->tv_nsec * 1e-9))*1e6));
}

double perf_gflops(const perf_t *p, const double nb_op)
{
    // return (nb_op / (p->tv_sec * 1.e6 + p->tv_usec)) * 1.e-3;
    return (nb_op / ((p->tv_sec + (p->tv_nsec * 1e-9))*1e9));
}

#if defined(ENABLE_CUDA)

cublasHandle_t my_cublas_handle;

void myCublasInit()
{
    cublasCreate(&my_cublas_handle);
}

void myCublasDestroy()
{
    cublasDestroy(my_cublas_handle);
}

#else
void myCublasInit()
{
}

void myCublasDestroy()
{
}
#endif
