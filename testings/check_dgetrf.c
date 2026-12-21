/**
 *
 * @file check_dgetrf.c
 *
 * @copyright 2019-2021 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief Binary checking the numerical validity of the dgetrf function
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @date 2021-09-30
 *
 */
#include <stdlib.h>
#include <stdio.h>
#include "algonum.h"

int main( int argc, char **argv )
{
    dplrnt_tiled_fct_t tested_tiled_dplrnt = dplrnt_tiled;
    option_t *options = &global_options;

    algonum_init( argc, argv, options, ALGO_GETRF );

#if defined(ENABLE_STARPU)
    if ( options->fct->starpu ) {
        tested_tiled_dplrnt = dplrnt_tiled_starpu;
    }
#endif

    if ( options->fct->tiled ) {
        testall_dgetrf_tiled( tested_tiled_dplrnt,
                              options->fct->fctptr );
    }
#if defined(ENABLE_CUDA)
    else if ( options->fct->cuda ) {
        testall_dgetrf_cuda( options->fct->fctptr );
    }
#endif
    else {
        testall_dgetrf( options->fct->fctptr );
    }

    algonum_exit( options, ALGO_GETRF );

    return EXIT_SUCCESS;
}
