// File for cpu kernels for computations.
#include <stdio.h>
#include <string.h>

void mt_add(float* a, float* b, float* out, size_t size) {
    for (size_t i=0; i<size; i++) {
        out[i] = a[i] + b[i];
    }    
}

void mt_fill(float* a, float value, size_t size) { // Manual, iteration, as fast as memset and not limited to bytes.
    for (size_t i=0; i<size; i++) {
        a[i] = value;
    }
}