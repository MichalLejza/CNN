#include "tensor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <time.h>


static size_t compute_size(const int *dims, const int ndim) {
    size_t size = 1;
    for (int i = 0; i < ndim; i++) {
        assert(dims[i] > 0 && "Każdy wymiar musi być > 0");
        size *= (size_t)dims[i];
    }
    return size;
}

static float rand_float(void) {
    return (float) rand() / ((float)RAND_MAX + 1.0f);
}

static float rand_normal(void) {
    const float u1 = rand_float() + 1e-10f;
    const float u2 = rand_float();
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
}

Tensor* tensor_create(int *dims, const int ndim) {
    if (!dims || ndim <= 0 || ndim > TENSOR_MAX_DIMS) {
        fprintf(stderr, "[tensor_create] Błąd: nieprawidłowe dims lub ndim=%d\n", ndim);
        return NULL;
    }

    Tensor *t = (Tensor *) malloc(sizeof(Tensor));
    if (!t) {
        fprintf(stderr, "[tensor_create] Błąd: nie można zaalokować struktury Tensor\n");
        return NULL;
    }

    t->ndim = ndim;
    for (int i = 0; i < ndim; i++)
        t -> dims[i] = dims[i];

    for (int i = ndim; i < TENSOR_MAX_DIMS; i++)
        if (i < TENSOR_MAX_DIMS)
            t -> dims[i] = 1;


    t -> size = compute_size(dims, ndim);
    t -> data = (float*) calloc(t->size, sizeof(float));
    if (!t->data) {
        fprintf(stderr, "[tensor_create] Błąd: nie można zaalokować danych (%zu floatów)\n", t->size);
        free(t);
        return NULL;
    }

    return t;
}

Tensor* tensor_create_like(const Tensor *t) {
    if (!t) {
        fprintf(stderr, "[tensor_create_like] Błąd: wskaźnik NULL\n");
        return NULL;
    }
    return tensor_create((int*)t->dims, t->ndim);
}

void tensor_free(Tensor *t) {
    if (!t) return;
    free(t->data);
    t->data = NULL;
    free(t);
}

void tensor_fill(Tensor *t, const float value) {
    assert(t && t->data && "tensor_fill: tensor nie może być NULL");
    for (size_t i = 0; i < t->size; i++)
        t->data[i] = value;
}

int tensor_copy_data(Tensor *dst, const Tensor *src) {
    if (!dst || !src) {
        fprintf(stderr, "[tensor_copy_data] Błąd: NULL wskaźnik\n");
        return -1;
    }
    if (dst->size != src->size) {
        fprintf(stderr, "[tensor_copy_data] Błąd: rozmiary nie pasują (%zu != %zu)\n", dst->size, src->size);
        return -1;
    }
    memcpy(dst->data, src->data, src->size * sizeof(float));
    return 0;
}

int tensor_add_inplace(Tensor *a, const Tensor *b) {
    if (!a || !b) {
        fprintf(stderr, "[tensor_add_inplace] Błąd: NULL wskaźnik\n");
        return -1;
    }
    if (a->size != b->size) {
        fprintf(stderr, "[tensor_add_inplace] Błąd: rozmiary nie pasują (%zu != %zu)\n", a->size, b->size);
        return -1;
    }
    for (size_t i = 0; i < a->size; i++) {
        a->data[i] += b->data[i];
    }
    return 0;
}

void tensor_scale(Tensor *t, const float scalar) {
    assert(t && t->data && "tensor_scale: tensor nie może być NULL");
    for (size_t i = 0; i < t->size; i++)
        t->data[i] *= scalar;
}

void tensor_clip(Tensor *t, const float min_val, const float max_val) {
    assert(t && t->data && "tensor_clip: tensor nie może być NULL");
    assert(min_val <= max_val && "tensor_clip: min_val musi być <= max_val");
    for (size_t i = 0; i < t->size; i++) {
        if      (t->data[i] < min_val) t->data[i] = min_val;
        else if (t->data[i] > max_val) t->data[i] = max_val;
    }
}

void tensor_init_random_uniform(Tensor *t, float min_val, float max_val) {
    assert(t && t->data && "tensor_init_random_uniform: tensor nie może być NULL");
    assert(min_val < max_val && "tensor_init_random_uniform: min musi być < max");

    float range = max_val - min_val;
    for (size_t i = 0; i < t->size; i++) {
        t->data[i] = min_val + rand_float() * range;
    }
}

void tensor_init_he(Tensor *t, int fan_in) {
    assert(t && t->data && "tensor_init_he: tensor nie może być NULL");
    assert(fan_in > 0 && "tensor_init_he: fan_in musi być > 0");

    float std = sqrtf(2.0f / (float)fan_in);
    for (size_t i = 0; i < t->size; i++) {
        t->data[i] = rand_normal() * std;
    }
}

void tensor_init_xavier(Tensor *t, int fan_in, int fan_out) {
    assert(t && t->data && "tensor_init_xavier: tensor nie może być NULL");
    assert(fan_in > 0 && fan_out > 0 && "tensor_init_xavier: fan_in i fan_out muszą być > 0");

    float limit = sqrtf(6.0f / (float)(fan_in + fan_out));
    for (size_t i = 0; i < t->size; i++) {
        t->data[i] = -limit + rand_float() * 2.0f * limit;
    }
}

int tensor_save(const Tensor *t, FILE *file) {
    if (!t || !file) {
        fprintf(stderr, "[tensor_save] Błąd: NULL wskaźnik\n");
        return -1;
    }

    if (fwrite(&t->ndim, sizeof(int), 1, file) != 1) goto write_error;
    if (fwrite(t->dims, sizeof(int), TENSOR_MAX_DIMS, file) != TENSOR_MAX_DIMS) goto write_error;
    if (fwrite(&t->size, sizeof(size_t), 1, file) != 1) goto write_error;
    if (fwrite(t->data, sizeof(float), t->size, file) != t->size) goto write_error;

    return 0;

write_error:
    fprintf(stderr, "[tensor_save] Błąd zapisu do pliku\n");
    return -1;
}

Tensor* tensor_load(FILE *file) {
    if (!file) {
        fprintf(stderr, "[tensor_load] Błąd: NULL wskaźnik pliku\n");
        return NULL;
    }

    int ndim;
    int dims[TENSOR_MAX_DIMS];
    size_t size;

    if (fread(&ndim, sizeof(int), 1, file) != 1) goto read_error;
    if (fread(dims,  sizeof(int), TENSOR_MAX_DIMS, file) != TENSOR_MAX_DIMS) goto read_error;
    if (fread(&size, sizeof(size_t), 1, file) != 1) goto read_error;

    Tensor *t = tensor_create(dims, ndim);
    if (!t) return NULL;

    if (t->size != size) {
        fprintf(stderr, "[tensor_load] Błąd: niezgodność rozmiaru (%zu != %zu)\n",
                t->size, size);
        tensor_free(t);
        return NULL;
    }

    if (fread(t->data, sizeof(float), t->size, file) != t->size) {
        tensor_free(t);
        goto read_error;
    }

    return t;

read_error:
    fprintf(stderr, "[tensor_load] Błąd odczytu z pliku\n");
    return NULL;
}

void tensor_print_shape(const Tensor *t, const char *name) {
    if (!t) {
        printf("[%s] NULL\n", name ? name : "Tensor");
        return;
    }

    printf("[%s] shape: (", name ? name : "Tensor");
    for (int i = 0; i < t->ndim; i++) {
        printf("%d", t->dims[i]);
        if (i < t->ndim - 1) printf(", ");
    }
    printf("), size: %zu\n", t->size);
}

void tensor_print_data(const Tensor *t, const char *name, const int max_elements) {
    if (!t || !t->data) {
        printf("[%s] NULL lub brak danych\n", name ? name : "Tensor");
        return;
    }

    tensor_print_shape(t, name);

    const int count = (int)t->size < max_elements ? (int)t->size : max_elements;
    printf("  Dane [pierwsze %d]: ", count);
    for (int i = 0; i < count; i++) {
        printf("%.4f ", t->data[i]);
    }
    if ((size_t)count < t->size) printf("...");
    printf("\n");
}

float tensor_sum(const Tensor *t) {
    assert(t && t->data && "tensor_sum: tensor nie może być NULL");
    double sum = 0.0;
    for (size_t i = 0; i < t->size; i++)
        sum += t->data[i];
    return (float)sum;
}

float tensor_max(const Tensor *t) {
    assert(t && t->data && t->size > 0 && "tensor_max: tensor nie może być NULL ani pusty");
    float max = t->data[0];
    for (size_t i = 1; i < t->size; i++)
        if (t->data[i] > max)
            max = t->data[i];
    return max;
}