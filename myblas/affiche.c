#include "myblas.h"


void affiche(int M, int N, const double *A, int lda, FILE* flux)
{
    for(int i = 0; i < M; i++)
    {
        for(int j = 0; j < N; j++)
        {
            fprintf(flux, "%lf ", A[j * lda + i]);
        }
        fprintf(flux, "\n");
    }
}