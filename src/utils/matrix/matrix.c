#include "matrix.h"
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>

static int check_2d(const Tensor *t, const char *func_name) {
    if (!t || !t->data) {
        fprintf(stderr, "[%s] Błąd: NULL wskaźnik\n", func_name);
        return 0;
    }
    if (t->ndim != 2) {
        fprintf(stderr, "[%s] Błąd: oczekiwano tensora 2D, otrzymano %dD\n",
                func_name, t->ndim);
        return 0;
    }
    return 1;
}

#define ROWS(t) ((t)->dims[0])
#define COLS(t) ((t)->dims[1])

int matrix_mul(const Tensor *A, const Tensor *B, Tensor *C) {
    if (!check_2d(A, "matrix_mul")) return -1;
    if (!check_2d(B, "matrix_mul")) return -1;
    if (!check_2d(C, "matrix_mul")) return -1;

    const int M = ROWS(A);
    const int K = COLS(A);
    const int K2 = ROWS(B);
    const int N = COLS(B);

    if (K != K2) {
        fprintf(stderr, "[matrix_mul] Błąd: niezgodne wymiary (%d×%d) @ (%d×%d)\n",
                M, K, K2, N);
        return -1;
    }
    if (ROWS(C) != M || COLS(C) != N) {
        fprintf(stderr, "[matrix_mul] Błąd: macierz C ma zły kształt (%d×%d), oczekiwano (%d×%d)\n",
                ROWS(C), COLS(C), M, N);
        return -1;
    }

    tensor_fill(C, 0.0f);

    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            const float a_ik = TENSOR_AT2(A, i, k);
            for (int j = 0; j < N; j++) {
                TENSOR_AT2(C, i, j) += a_ik * TENSOR_AT2(B, k, j);
            }
        }
    }

    return 0;
}

Tensor* matrix_mul_alloc(const Tensor *A, const Tensor *B) {
    if (!check_2d(A, "matrix_mul_alloc")) return NULL;
    if (!check_2d(B, "matrix_mul_alloc")) return NULL;

    if (COLS(A) != ROWS(B)) {
        fprintf(stderr, "[matrix_mul_alloc] Błąd: niezgodne wymiary (%d×%d) @ (%d×%d)\n",
                ROWS(A), COLS(A), ROWS(B), COLS(B));
        return NULL;
    }

    int dims[] = {ROWS(A), COLS(B)};
    Tensor *C = tensor_create(dims, 2);
    if (!C) return NULL;

    if (matrix_mul(A, B, C) != 0) {
        tensor_free(C);
        return NULL;
    }

    return C;
}

int matrix_mul_transB(const Tensor *A, const Tensor *B, Tensor *C) {
    if (!check_2d(A, "matrix_mul_transB")) return -1;
    if (!check_2d(B, "matrix_mul_transB")) return -1;
    if (!check_2d(C, "matrix_mul_transB")) return -1;

    const int M = ROWS(A);
    const int K = COLS(A);
    const int N = ROWS(B);
    const int K2 = COLS(B);

    if (K != K2) {
        fprintf(stderr, "[matrix_mul_transB] Błąd: niezgodne wymiary A(%d×%d) @ B^T(%d×%d)\n",
                M, K, K2, N);
        return -1;
    }
    if (ROWS(C) != M || COLS(C) != N) {
        fprintf(stderr, "[matrix_mul_transB] Błąd: macierz C ma zły kształt\n");
        return -1;
    }

    tensor_fill(C, 0.0f);

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += TENSOR_AT2(A, i, k) * TENSOR_AT2(B, j, k);
            }
            TENSOR_AT2(C, i, j) = sum;
        }
    }

    return 0;
}

int matrix_mul_transA(const Tensor *A, const Tensor *B, Tensor *C) {
    if (!check_2d(A, "matrix_mul_transA")) return -1;
    if (!check_2d(B, "matrix_mul_transA")) return -1;
    if (!check_2d(C, "matrix_mul_transA")) return -1;

    int K = ROWS(A), M = COLS(A);
    int K2 = ROWS(B), N = COLS(B);

    if (K != K2) {
        fprintf(stderr, "[matrix_mul_transA] Błąd: niezgodne wymiary A^T(%d×%d) @ B(%d×%d)\n",
                M, K, K2, N);
        return -1;
    }
    if (ROWS(C) != M || COLS(C) != N) {
        fprintf(stderr, "[matrix_mul_transA] Błąd: macierz C ma zły kształt\n");
        return -1;
    }

    tensor_fill(C, 0.0f);

    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            float a_ki = TENSOR_AT2(A, k, i);  /* A^T[i][k] = A[k][i] */
            for (int j = 0; j < N; j++) {
                TENSOR_AT2(C, i, j) += a_ki * TENSOR_AT2(B, k, j);
            }
        }
    }

    return 0;
}

Tensor* matrix_transpose(const Tensor *A) {
    if (!check_2d(A, "matrix_transpose")) return NULL;

    int M = ROWS(A), N = COLS(A);

    int dims[] = {N, M};
    Tensor *T = tensor_create(dims, 2);
    if (!T) return NULL;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            /* T[j][i] = A[i][j] */
            TENSOR_AT2(T, j, i) = TENSOR_AT2(A, i, j);
        }
    }

    return T;
}

int matrix_transpose_inplace(Tensor *A) {
    if (!check_2d(A, "matrix_transpose_inplace")) return -1;

    if (ROWS(A) != COLS(A)) {
        fprintf(stderr, "[matrix_transpose_inplace] Błąd: działa tylko dla macierzy kwadratowych (%d×%d)\n",
                ROWS(A), COLS(A));
        return -1;
    }

    int N = ROWS(A);

    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            float tmp = TENSOR_AT2(A, i, j);
            TENSOR_AT2(A, i, j) = TENSOR_AT2(A, j, i);
            TENSOR_AT2(A, j, i) = tmp;
        }
    }

    return 0;
}

int matrix_add(const Tensor *A, const Tensor *B, Tensor *C) {
    if (!check_2d(A, "matrix_add")) return -1;
    if (!check_2d(B, "matrix_add")) return -1;
    if (!check_2d(C, "matrix_add")) return -1;

    if (ROWS(A) != ROWS(B) || COLS(A) != COLS(B)) {
        fprintf(stderr, "[matrix_add] Błąd: niezgodne wymiary (%d×%d) + (%d×%d)\n",
                ROWS(A), COLS(A), ROWS(B), COLS(B));
        return -1;
    }
    if (ROWS(C) != ROWS(A) || COLS(C) != COLS(A)) {
        fprintf(stderr, "[matrix_add] Błąd: macierz C ma zły kształt\n");
        return -1;
    }

    for (size_t i = 0; i < A->size; i++) {
        C->data[i] = A->data[i] + B->data[i];
    }

    return 0;
}

int matrix_sub(const Tensor *A, const Tensor *B, Tensor *C) {
    if (!check_2d(A, "matrix_sub")) return -1;
    if (!check_2d(B, "matrix_sub")) return -1;
    if (!check_2d(C, "matrix_sub")) return -1;

    if (ROWS(A) != ROWS(B) || COLS(A) != COLS(B)) {
        fprintf(stderr, "[matrix_sub] Błąd: niezgodne wymiary (%d×%d) - (%d×%d)\n",
                ROWS(A), COLS(A), ROWS(B), COLS(B));
        return -1;
    }
    if (ROWS(C) != ROWS(A) || COLS(C) != COLS(A)) {
        fprintf(stderr, "[matrix_sub] Błąd: macierz C ma zły kształt\n");
        return -1;
    }

    for (size_t i = 0; i < A->size; i++) {
        C->data[i] = A->data[i] - B->data[i];
    }

    return 0;
}

int matrix_add_bias(Tensor *A, const Tensor *bias) {
    if (!A || !bias) {
        fprintf(stderr, "[matrix_add_bias] Błąd: NULL wskaźnik\n");
        return -1;
    }
    if (A->ndim != 2) {
        fprintf(stderr, "[matrix_add_bias] Błąd: A musi być 2D\n");
        return -1;
    }

    int rows = ROWS(A);
    int cols = COLS(A);

    int bias_size = (int)bias->size;
    if (bias_size != cols) {
        fprintf(stderr, "[matrix_add_bias] Błąd: rozmiar biasu (%d) != liczba kolumn A (%d)\n",
                bias_size, cols);
        return -1;
    }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            TENSOR_AT2(A, i, j) += bias->data[j];
        }
    }

    return 0;
}

void matrix_print(const Tensor *A, const char *name, const int max_rows, const int max_cols) {
    if (!A || !A->data) {
        printf("[%s] NULL\n", name ? name : "Matrix");
        return;
    }
    if (A->ndim != 2) {
        printf("[%s] Nie jest macierzą 2D (ndim=%d)\n", name ? name : "Matrix", A->ndim);
        return;
    }

    const int rows = (max_rows > 0 && max_rows < ROWS(A)) ? max_rows : ROWS(A);
    const int cols = (max_cols > 0 && max_cols < COLS(A)) ? max_cols : COLS(A);

    printf("[%s] (%d×%d):\n", name ? name : "Matrix", ROWS(A), COLS(A));
    for (int i = 0; i < rows; i++) {
        printf("  [ ");
        for (int j = 0; j < cols; j++) {
            printf("%7.4f ", TENSOR_AT2(A, i, j));
        }
        if (cols < COLS(A)) printf("...");
        printf("]\n");
    }
    if (rows < ROWS(A)) printf("  ...\n");
}