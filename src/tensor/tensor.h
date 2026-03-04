#ifndef TENSOR_H
#define TENSOR_H

#include <stddef.h>
#include <stdio.h>

#define TENSOR_MAX_DIMS 4

typedef struct {
    float  *data;
    int     dims[TENSOR_MAX_DIMS];
    int     ndim;
    size_t  size;
} Tensor;

Tensor* tensor_create(int *dims, int ndim);

Tensor* tensor_create_like(const Tensor *t);

void tensor_free(Tensor *t);

#define TENSOR_AT4(t, n, c, h, w) \
    (t)->data[(n)*((t)->dims[1]*(t)->dims[2]*(t)->dims[3]) + \
              (c)*((t)->dims[2]*(t)->dims[3]) + \
              (h)*((t)->dims[3]) + (w)]

#define TENSOR_AT2(t, row, col) \
    (t)->data[(row)*((t)->dims[1]) + (col)]

#define TENSOR_AT1(t, i) \
    (t)->data[(i)]

void tensor_fill(Tensor *t, float value);

int tensor_copy_data(Tensor *dst, const Tensor *src);

int tensor_add_inplace(Tensor *a, const Tensor *b);

void tensor_scale(Tensor *t, float scalar);

void tensor_clip(Tensor *t, float min_val, float max_val);

void tensor_init_random_uniform(Tensor *t, float min_val, float max_val);

void tensor_init_he(Tensor *t, int fan_in);

void tensor_init_xavier(Tensor *t, int fan_in, int fan_out);

int tensor_save(const Tensor *t, FILE *file);

Tensor* tensor_load(FILE *file);

void tensor_print_shape(const Tensor *t, const char *name);

void tensor_print_data(const Tensor *t, const char *name, int max_elements);

float tensor_sum(const Tensor *t);

float tensor_max(const Tensor *t);

#endif