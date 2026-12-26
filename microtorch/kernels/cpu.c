// File for cpu kernels for computations.
#include <stdio.h>

void add(float* a, float* b, float* out, size_t size) {
    for (size_t i=0; i<size; i++) {
        out[i] = a[i] + b[i];
    }    
}
