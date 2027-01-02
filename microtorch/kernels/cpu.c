// File for cpu kernels for computations.
#include <stdio.h>

void mt_add(const float* a, const float* b, float* out, size_t size) { // Added const before a and b to indicate that they shouldnt be changed in this function here.
    for (size_t i=0; i<size; i++) {
        out[i] = a[i] + b[i];
    }    
}

void mt_fill(float* a, float value, size_t size) { // Manual, iteration, as fast as memset and not limited to bytes.
    for (size_t i=0; i<size; i++) {
        a[i] = value;
    }
}

void mt_mul(const float *a, const float *b, float *out, size_t size) { // Added const before a and b to indicate that they shouldnt be changed in this function here.
   for (size_t i = 0; i < size; i++) {
      out[i] = a[i] * b[i];
   }
}

void mt_div(const float *a, const float *b, float *out, size_t size) { // Added const before a and b to indicate that they shouldnt be changed in this function here.
   for (size_t i = 0; i < size; i++) {
      out[i] = a[i] / b[i];
   }
}

void mt_sum(const float*a, float* out, size_t n_out, size_t n_in) {
    for (size_t j=0; j< n_out; j++) {
        double temp = 0.0;
        for (size_t i=0; i < n_in; i++) {
           temp += a[i + j * n_in];
        }
        out[j] = temp; // avoid memory access to out[j], and allows double precision all along the sum.
    }
}


void mt_matmul(const float *a, const float *b, float*out, size_t left, size_t mid, size_t right) {
    for (size_t i=0; i < left; i++) {
        for (size_t j=0; j<right; j++) {
            out[i * right + j] = 0;
        }
    } // No necessary since we call this kernel with out being 0, but for extra safety whichis negligeable time compared to the rest of the OP.
    for (size_t i=0; i < left; i++){
        for (size_t k=0; k< mid; k++) {
            for (size_t j=0; j< right; j++){
               out[i * right + j] += a[i * mid + k] * b[k * right + j];
            }
        }
    }
}