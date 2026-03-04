#include "unity.h"
#include "tensor/tensor.h"
#include "utils/matrix/matrix.h"

#include <math.h>

/* =============================================================================
 * SETUP I TEARDOWN
 * ========================================================================== */

void setUp(void) {}
void tearDown(void) {}

#define FLOAT_EPS 1e-4f

/* =============================================================================
 * HELPER — tworzy macierz 2D i wypełnia ją podanymi wartościami
 * ========================================================================== */

static Tensor* make_matrix(int rows, int cols, float *values) {
    int dims[] = {rows, cols};
    Tensor *t = tensor_create(dims, 2);
    if (!t) return NULL;
    for (int i = 0; i < rows * cols; i++) {
        t->data[i] = values[i];
    }
    return t;
}

/* =============================================================================
 * TESTY: matrix_mul
 * ========================================================================== */

void test_matrix_mul_basic(void) {
    /*
     * A = [[1, 2],    B = [[5, 6],    C = A @ B = [[19, 22],
     *      [3, 4]]         [7, 8]]                  [43, 50]]
     */
    float va[] = {1, 2, 3, 4};
    float vb[] = {5, 6, 7, 8};
    Tensor *A = make_matrix(2, 2, va);
    Tensor *B = make_matrix(2, 2, vb);
    int dims_c[] = {2, 2};
    Tensor *C = tensor_create(dims_c, 2);

    int result = matrix_mul(A, B, C);

    TEST_ASSERT_EQUAL_INT(0, result);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 19.0f, TENSOR_AT2(C, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 22.0f, TENSOR_AT2(C, 0, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 43.0f, TENSOR_AT2(C, 1, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 50.0f, TENSOR_AT2(C, 1, 1));

    tensor_free(A); tensor_free(B); tensor_free(C);
}

void test_matrix_mul_rectangular(void) {
    /*
     * A (2×3) @ B (3×2) = C (2×2)
     * A = [[1, 2, 3],   B = [[7,  8],    C = [[58,  64],
     *      [4, 5, 6]]        [9,  10],         [139, 154]]
     *                        [11, 12]]
     */
    float va[] = {1, 2, 3, 4, 5, 6};
    float vb[] = {7, 8, 9, 10, 11, 12};
    Tensor *A = make_matrix(2, 3, va);
    Tensor *B = make_matrix(3, 2, vb);
    int dims_c[] = {2, 2};
    Tensor *C = tensor_create(dims_c, 2);

    int result = matrix_mul(A, B, C);

    TEST_ASSERT_EQUAL_INT(0, result);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS,  58.0f, TENSOR_AT2(C, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS,  64.0f, TENSOR_AT2(C, 0, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 139.0f, TENSOR_AT2(C, 1, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 154.0f, TENSOR_AT2(C, 1, 1));

    tensor_free(A); tensor_free(B); tensor_free(C);
}

void test_matrix_mul_identity(void) {
    /*
     * Mnożenie przez macierz jednostkową nie zmienia macierzy:
     * A @ I = A
     */
    float va[] = {1, 2, 3, 4};
    float vi[] = {1, 0, 0, 1};  /* macierz jednostkowa 2×2 */
    Tensor *A = make_matrix(2, 2, va);
    Tensor *I = make_matrix(2, 2, vi);
    int dims_c[] = {2, 2};
    Tensor *C = tensor_create(dims_c, 2);

    matrix_mul(A, I, C);

    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 1.0f, TENSOR_AT2(C, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 2.0f, TENSOR_AT2(C, 0, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 3.0f, TENSOR_AT2(C, 1, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 4.0f, TENSOR_AT2(C, 1, 1));

    tensor_free(A); tensor_free(I); tensor_free(C);
}

void test_matrix_mul_dimension_mismatch(void) {
    /* A (2×3) @ B (2×2) — niezgodne wymiary, powinno zwrócić -1 */
    float va[] = {1, 2, 3, 4, 5, 6};
    float vb[] = {1, 2, 3, 4};
    Tensor *A = make_matrix(2, 3, va);
    Tensor *B = make_matrix(2, 2, vb);
    int dims_c[] = {2, 2};
    Tensor *C = tensor_create(dims_c, 2);

    int result = matrix_mul(A, B, C);
    TEST_ASSERT_EQUAL_INT(-1, result);

    tensor_free(A); tensor_free(B); tensor_free(C);
}

void test_matrix_mul_alloc(void) {
    /* Wersja z automatyczną alokacją wyniku */
    float va[] = {1, 2, 3, 4};
    float vb[] = {5, 6, 7, 8};
    Tensor *A = make_matrix(2, 2, va);
    Tensor *B = make_matrix(2, 2, vb);

    Tensor *C = matrix_mul_alloc(A, B);

    TEST_ASSERT_NOT_NULL(C);
    TEST_ASSERT_EQUAL_INT(2, C->dims[0]);
    TEST_ASSERT_EQUAL_INT(2, C->dims[1]);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 19.0f, TENSOR_AT2(C, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 50.0f, TENSOR_AT2(C, 1, 1));

    tensor_free(A); tensor_free(B); tensor_free(C);
}

/* =============================================================================
 * TESTY: matrix_mul_transB (C = A @ B^T)
 * ========================================================================== */

void test_matrix_mul_transB_basic(void) {
    /*
     * A = [[1, 2],   B = [[1, 2],   B^T = [[1, 3],
     *      [3, 4]]        [3, 4]]           [2, 4]]
     *
     * C = A @ B^T = [[1*1+2*2, 1*3+2*4],   = [[5,  11],
     *                [3*1+4*2, 3*3+4*4]]       [11, 25]]
     */
    float va[] = {1, 2, 3, 4};
    float vb[] = {1, 2, 3, 4};
    Tensor *A = make_matrix(2, 2, va);
    Tensor *B = make_matrix(2, 2, vb);
    int dims_c[] = {2, 2};
    Tensor *C = tensor_create(dims_c, 2);

    int result = matrix_mul_transB(A, B, C);

    TEST_ASSERT_EQUAL_INT(0, result);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS,  5.0f, TENSOR_AT2(C, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 11.0f, TENSOR_AT2(C, 0, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 11.0f, TENSOR_AT2(C, 1, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 25.0f, TENSOR_AT2(C, 1, 1));

    tensor_free(A); tensor_free(B); tensor_free(C);
}

void test_matrix_mul_transB_equals_mul_transpose(void) {
    /*
     * Weryfikacja: A @ B^T powinno dawać ten sam wynik co A @ transpose(B)
     */
    float va[] = {1, 2, 3, 4, 5, 6};
    float vb[] = {7, 8, 9, 10, 11, 12};
    Tensor *A = make_matrix(2, 3, va);
    Tensor *B = make_matrix(2, 3, vb);  /* B jest (2×3), B^T będzie (3×2) */

    /* Metoda 1: matrix_mul_transB */
    int dims_c1[] = {2, 2};
    Tensor *C1 = tensor_create(dims_c1, 2);
    matrix_mul_transB(A, B, C1);

    /* Metoda 2: fizyczna transpozycja + matrix_mul */
    Tensor *BT = matrix_transpose(B);  /* (3×2) */
    Tensor *C2 = matrix_mul_alloc(A, BT);

    TEST_ASSERT_NOT_NULL(C2);
    for (size_t i = 0; i < C1->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, C1->data[i], C2->data[i]);
    }

    tensor_free(A); tensor_free(B); tensor_free(BT);
    tensor_free(C1); tensor_free(C2);
}

/* =============================================================================
 * TESTY: matrix_mul_transA (C = A^T @ B)
 * ========================================================================== */

void test_matrix_mul_transA_basic(void) {
    /*
     * A = [[1, 2],   A^T = [[1, 3],   B = [[1, 0],
     *      [3, 4]]           [2, 4]]        [0, 1]]
     *
     * C = A^T @ B = A^T @ I = A^T = [[1, 3],
     *                                 [2, 4]]
     */
    float va[] = {1, 2, 3, 4};
    float vb[] = {1, 0, 0, 1};  /* macierz jednostkowa */
    Tensor *A = make_matrix(2, 2, va);
    Tensor *B = make_matrix(2, 2, vb);
    int dims_c[] = {2, 2};
    Tensor *C = tensor_create(dims_c, 2);

    int result = matrix_mul_transA(A, B, C);

    TEST_ASSERT_EQUAL_INT(0, result);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 1.0f, TENSOR_AT2(C, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 3.0f, TENSOR_AT2(C, 0, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 2.0f, TENSOR_AT2(C, 1, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 4.0f, TENSOR_AT2(C, 1, 1));

    tensor_free(A); tensor_free(B); tensor_free(C);
}

void test_matrix_mul_transA_equals_mul_transpose(void) {
    /*
     * Weryfikacja: A^T @ B powinno dawać ten sam wynik co transpose(A) @ B
     */
    float va[] = {1, 2, 3, 4, 5, 6};
    float vb[] = {1, 2, 3, 4, 5, 6};
    Tensor *A = make_matrix(3, 2, va);  /* (3×2), A^T będzie (2×3) */
    Tensor *B = make_matrix(3, 2, vb);  /* (3×2) */

    /* Metoda 1: matrix_mul_transA */
    int dims_c1[] = {2, 2};
    Tensor *C1 = tensor_create(dims_c1, 2);
    matrix_mul_transA(A, B, C1);

    /* Metoda 2: fizyczna transpozycja + matrix_mul */
    Tensor *AT = matrix_transpose(A);  /* (2×3) */
    Tensor *C2 = matrix_mul_alloc(AT, B);

    TEST_ASSERT_NOT_NULL(C2);
    for (size_t i = 0; i < C1->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, C1->data[i], C2->data[i]);
    }

    tensor_free(A); tensor_free(B); tensor_free(AT);
    tensor_free(C1); tensor_free(C2);
}

/* =============================================================================
 * TESTY: matrix_transpose
 * ========================================================================== */

void test_matrix_transpose_basic(void) {
    /*
     * A = [[1, 2, 3],   A^T = [[1, 4],
     *      [4, 5, 6]]           [2, 5],
     *                           [3, 6]]
     */
    float va[] = {1, 2, 3, 4, 5, 6};
    Tensor *A = make_matrix(2, 3, va);

    Tensor *T = matrix_transpose(A);

    TEST_ASSERT_NOT_NULL(T);
    TEST_ASSERT_EQUAL_INT(3, T->dims[0]);
    TEST_ASSERT_EQUAL_INT(2, T->dims[1]);

    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 1.0f, TENSOR_AT2(T, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 4.0f, TENSOR_AT2(T, 0, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 2.0f, TENSOR_AT2(T, 1, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 5.0f, TENSOR_AT2(T, 1, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 3.0f, TENSOR_AT2(T, 2, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 6.0f, TENSOR_AT2(T, 2, 1));

    tensor_free(A); tensor_free(T);
}

void test_matrix_transpose_double_transpose(void) {
    /* Podwójna transpozycja powinna dać oryginalną macierz */
    float va[] = {1, 2, 3, 4, 5, 6};
    Tensor *A  = make_matrix(2, 3, va);
    Tensor *T  = matrix_transpose(A);
    Tensor *TT = matrix_transpose(T);

    TEST_ASSERT_EQUAL_INT(A->dims[0], TT->dims[0]);
    TEST_ASSERT_EQUAL_INT(A->dims[1], TT->dims[1]);
    for (size_t i = 0; i < A->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, A->data[i], TT->data[i]);
    }

    tensor_free(A); tensor_free(T); tensor_free(TT);
}

void test_matrix_transpose_inplace_square(void) {
    /*
     * A = [[1, 2],   A^T = [[1, 3],
     *      [3, 4]]           [2, 4]]
     */
    float va[] = {1, 2, 3, 4};
    Tensor *A = make_matrix(2, 2, va);

    int result = matrix_transpose_inplace(A);

    TEST_ASSERT_EQUAL_INT(0, result);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 1.0f, TENSOR_AT2(A, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 3.0f, TENSOR_AT2(A, 0, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 2.0f, TENSOR_AT2(A, 1, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 4.0f, TENSOR_AT2(A, 1, 1));

    tensor_free(A);
}

void test_matrix_transpose_inplace_non_square(void) {
    /* Dla macierzy niekwadratowej powinno zwrócić -1 */
    float va[] = {1, 2, 3, 4, 5, 6};
    Tensor *A = make_matrix(2, 3, va);

    int result = matrix_transpose_inplace(A);
    TEST_ASSERT_EQUAL_INT(-1, result);

    tensor_free(A);
}

/* =============================================================================
 * TESTY: matrix_add i matrix_sub
 * ========================================================================== */

void test_matrix_add_basic(void) {
    float va[] = {1, 2, 3, 4};
    float vb[] = {5, 6, 7, 8};
    Tensor *A = make_matrix(2, 2, va);
    Tensor *B = make_matrix(2, 2, vb);
    int dims[] = {2, 2};
    Tensor *C = tensor_create(dims, 2);

    int result = matrix_add(A, B, C);

    TEST_ASSERT_EQUAL_INT(0, result);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS,  6.0f, TENSOR_AT2(C, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS,  8.0f, TENSOR_AT2(C, 0, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 10.0f, TENSOR_AT2(C, 1, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 12.0f, TENSOR_AT2(C, 1, 1));

    tensor_free(A); tensor_free(B); tensor_free(C);
}

void test_matrix_sub_basic(void) {
    float va[] = {5, 6, 7, 8};
    float vb[] = {1, 2, 3, 4};
    Tensor *A = make_matrix(2, 2, va);
    Tensor *B = make_matrix(2, 2, vb);
    int dims[] = {2, 2};
    Tensor *C = tensor_create(dims, 2);

    int result = matrix_sub(A, B, C);

    TEST_ASSERT_EQUAL_INT(0, result);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 4.0f, TENSOR_AT2(C, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 4.0f, TENSOR_AT2(C, 0, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 4.0f, TENSOR_AT2(C, 1, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 4.0f, TENSOR_AT2(C, 1, 1));

    tensor_free(A); tensor_free(B); tensor_free(C);
}

void test_matrix_add_dimension_mismatch(void) {
    float va[] = {1, 2, 3, 4};
    float vb[] = {1, 2, 3, 4, 5, 6};
    Tensor *A = make_matrix(2, 2, va);
    Tensor *B = make_matrix(2, 3, vb);
    int dims[] = {2, 2};
    Tensor *C = tensor_create(dims, 2);

    int result = matrix_add(A, B, C);
    TEST_ASSERT_EQUAL_INT(-1, result);

    tensor_free(A); tensor_free(B); tensor_free(C);
}

void test_matrix_sub_gives_zeros(void) {
    /* A - A powinno dać macierz zerową */
    float va[] = {3, 1, 4, 1, 5, 9};
    Tensor *A = make_matrix(2, 3, va);
    Tensor *B = make_matrix(2, 3, va);  /* identyczna kopia */
    int dims[] = {2, 3};
    Tensor *C = tensor_create(dims, 2);

    matrix_sub(A, B, C);

    for (size_t i = 0; i < C->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 0.0f, C->data[i]);
    }

    tensor_free(A); tensor_free(B); tensor_free(C);
}

/* =============================================================================
 * TESTY: matrix_add_bias
 * ========================================================================== */

void test_matrix_add_bias_basic(void) {
    /*
     * Symulacja dodawania biasów w Dense:
     * A (2×3) — output batcha (2 próbki, 3 neurony)
     * bias (3) — jeden bias per neuron
     */
    float va[]    = {1, 2, 3,
                     4, 5, 6};
    float vbias[] = {10, 20, 30};
    Tensor *A    = make_matrix(2, 3, va);
    int dims_b[] = {3};
    Tensor *bias = tensor_create(dims_b, 1);
    bias->data[0] = 10; bias->data[1] = 20; bias->data[2] = 30;

    int result = matrix_add_bias(A, bias);

    TEST_ASSERT_EQUAL_INT(0, result);
    /* Wiersz 0: [1+10, 2+20, 3+30] = [11, 22, 33] */
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 11.0f, TENSOR_AT2(A, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 22.0f, TENSOR_AT2(A, 0, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 33.0f, TENSOR_AT2(A, 0, 2));
    /* Wiersz 1: [4+10, 5+20, 6+30] = [14, 25, 36] */
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 14.0f, TENSOR_AT2(A, 1, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 25.0f, TENSOR_AT2(A, 1, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 36.0f, TENSOR_AT2(A, 1, 2));

    tensor_free(A); tensor_free(bias);
}

void test_matrix_add_bias_size_mismatch(void) {
    float va[] = {1, 2, 3, 4};
    Tensor *A = make_matrix(2, 2, va);
    int dims_b[] = {3};  /* bias ma 3 elementy, a A ma 2 kolumny */
    Tensor *bias = tensor_create(dims_b, 1);
    tensor_fill(bias, 1.0f);

    int result = matrix_add_bias(A, bias);
    TEST_ASSERT_EQUAL_INT(-1, result);

    tensor_free(A); tensor_free(bias);
}

void test_matrix_add_bias_zero_bias(void) {
    /* Dodanie zerowego biasu nie powinno zmienić macierzy */
    float va[] = {1, 2, 3, 4};
    Tensor *A = make_matrix(2, 2, va);
    int dims_b[] = {2};
    Tensor *bias = tensor_create(dims_b, 1);
    tensor_fill(bias, 0.0f);

    matrix_add_bias(A, bias);

    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 1.0f, TENSOR_AT2(A, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 2.0f, TENSOR_AT2(A, 0, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 3.0f, TENSOR_AT2(A, 1, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 4.0f, TENSOR_AT2(A, 1, 1));

    tensor_free(A); tensor_free(bias);
}

/* =============================================================================
 * MAIN
 * ========================================================================== */

int main(void) {
    UNITY_BEGIN();

    /* matrix_mul */
    RUN_TEST(test_matrix_mul_basic);
    RUN_TEST(test_matrix_mul_rectangular);
    RUN_TEST(test_matrix_mul_identity);
    RUN_TEST(test_matrix_mul_dimension_mismatch);
    RUN_TEST(test_matrix_mul_alloc);

    /* matrix_mul_transB */
    RUN_TEST(test_matrix_mul_transB_basic);
    RUN_TEST(test_matrix_mul_transB_equals_mul_transpose);

    /* matrix_mul_transA */
    RUN_TEST(test_matrix_mul_transA_basic);
    RUN_TEST(test_matrix_mul_transA_equals_mul_transpose);

    /* matrix_transpose */
    RUN_TEST(test_matrix_transpose_basic);
    RUN_TEST(test_matrix_transpose_double_transpose);
    RUN_TEST(test_matrix_transpose_inplace_square);
    RUN_TEST(test_matrix_transpose_inplace_non_square);

    /* matrix_add / matrix_sub */
    RUN_TEST(test_matrix_add_basic);
    RUN_TEST(test_matrix_sub_basic);
    RUN_TEST(test_matrix_add_dimension_mismatch);
    RUN_TEST(test_matrix_sub_gives_zeros);

    /* matrix_add_bias */
    RUN_TEST(test_matrix_add_bias_basic);
    RUN_TEST(test_matrix_add_bias_size_mismatch);
    RUN_TEST(test_matrix_add_bias_zero_bias);

    return UNITY_END();
}