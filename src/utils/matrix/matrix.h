#ifndef MATRIX_H
#define MATRIX_H

#include "tensor/tensor.h"

int matrix_mul(const Tensor *A, const Tensor *B, Tensor *C);

Tensor* matrix_mul_alloc(const Tensor *A, const Tensor *B);

int matrix_mul_transB(const Tensor *A, const Tensor *B, Tensor *C);

int matrix_mul_transA(const Tensor *A, const Tensor *B, Tensor *C);

Tensor* matrix_transpose(const Tensor *A);

int matrix_transpose_inplace(Tensor *A);

int matrix_add(const Tensor *A, const Tensor *B, Tensor *C);

int matrix_sub(const Tensor *A, const Tensor *B, Tensor *C);

int matrix_add_bias(Tensor *A, const Tensor *bias);

void matrix_print(const Tensor *A, const char *name, int max_rows, int max_cols);

#endif