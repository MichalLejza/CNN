#include "unity.h"
#include "tensor/tensor.h"
#include <math.h>


void setUp(void) {}
void tearDown(void) {}

#define FLOAT_EPS 1e-5f

void test_tensor_create_4d(void) {
    int dims[] = {2, 1, 3, 3};
    Tensor *t = tensor_create(dims, 4);

    TEST_ASSERT_NOT_NULL(t);
    TEST_ASSERT_NOT_NULL(t->data);
    TEST_ASSERT_EQUAL_INT(4, t->ndim);
    TEST_ASSERT_EQUAL_INT(2, t->dims[0]);
    TEST_ASSERT_EQUAL_INT(1, t->dims[1]);
    TEST_ASSERT_EQUAL_INT(3, t->dims[2]);
    TEST_ASSERT_EQUAL_INT(3, t->dims[3]);
    TEST_ASSERT_EQUAL_size_t(18, t->size);  /* 2*1*3*3 = 18 */

    tensor_free(t);
}

void test_tensor_create_1d(void) {
    int dims[] = {10};
    Tensor *t = tensor_create(dims, 1);

    TEST_ASSERT_NOT_NULL(t);
    TEST_ASSERT_EQUAL_INT(1, t->ndim);
    TEST_ASSERT_EQUAL_INT(10, t->dims[0]);
    TEST_ASSERT_EQUAL_size_t(10, t->size);

    tensor_free(t);
}

void test_tensor_create_zeroed(void) {
    int dims[] = {4, 4};
    Tensor *t = tensor_create(dims, 2);

    TEST_ASSERT_NOT_NULL(t);
    for (size_t i = 0; i < t->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 0.0f, t->data[i]);
    }

    tensor_free(t);
}

void test_tensor_create_null_dims(void) {
    const Tensor *t = tensor_create(NULL, 4);
    TEST_ASSERT_NULL(t);
}

void test_tensor_create_like(void) {
    int dims[] = {2, 3, 4};
    Tensor *original = tensor_create(dims, 3);
    tensor_fill(original, 99.0f);

    Tensor *copy = tensor_create_like(original);

    TEST_ASSERT_NOT_NULL(copy);
    TEST_ASSERT_EQUAL_INT(original->ndim, copy->ndim);
    TEST_ASSERT_EQUAL_size_t(original->size, copy->size);

    for (int i = 0; i < original->ndim; i++) {
        TEST_ASSERT_EQUAL_INT(original->dims[i], copy->dims[i]);
    }

    for (size_t i = 0; i < copy->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 0.0f, copy->data[i]);
    }

    tensor_free(original);
    tensor_free(copy);
}

void test_tensor_fill_positive(void) {
    int dims[] = {3, 3};
    Tensor *t = tensor_create(dims, 2);
    tensor_fill(t, 7.5f);

    for (size_t i = 0; i < t->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 7.5f, t->data[i]);
    }

    tensor_free(t);
}

void test_tensor_fill_zero(void) {
    int dims[] = {5};
    Tensor *t = tensor_create(dims, 1);
    tensor_fill(t, 1.0f);
    tensor_fill(t, 0.0f);

    for (size_t i = 0; i < t->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 0.0f, t->data[i]);
    }

    tensor_free(t);
}

void test_tensor_fill_negative(void) {
    int dims[] = {4};
    Tensor *t = tensor_create(dims, 1);
    tensor_fill(t, -3.14f);

    for (size_t i = 0; i < t->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, -3.14f, t->data[i]);
    }

    tensor_free(t);
}

void test_tensor_at4_read_write(void) {
    int dims[] = {2, 1, 3, 3};
    Tensor *t = tensor_create(dims, 4);

    TENSOR_AT4(t, 0, 0, 0, 0) = 1.0f;
    TENSOR_AT4(t, 0, 0, 1, 1) = 2.0f;
    TENSOR_AT4(t, 1, 0, 2, 2) = 3.0f;

    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 1.0f, TENSOR_AT4(t, 0, 0, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 2.0f, TENSOR_AT4(t, 0, 0, 1, 1));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 3.0f, TENSOR_AT4(t, 1, 0, 2, 2));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 0.0f, TENSOR_AT4(t, 0, 0, 0, 1));

    tensor_free(t);
}

void test_tensor_at2_read_write(void) {
    int dims[] = {3, 4};
    Tensor *t = tensor_create(dims, 2);

    TENSOR_AT2(t, 0, 0) = 10.0f;
    TENSOR_AT2(t, 1, 2) = 20.0f;
    TENSOR_AT2(t, 2, 3) = 30.0f;

    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 10.0f, TENSOR_AT2(t, 0, 0));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 20.0f, TENSOR_AT2(t, 1, 2));
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 30.0f, TENSOR_AT2(t, 2, 3));

    tensor_free(t);
}

void test_tensor_at1_read_write(void) {
    int dims[] = {5};
    Tensor *t = tensor_create(dims, 1);

    for (int i = 0; i < 5; i++) {
        TENSOR_AT1(t, i) = (float)i * 2.0f;
    }

    for (int i = 0; i < 5; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, (float)i * 2.0f, TENSOR_AT1(t, i));
    }

    tensor_free(t);
}

void test_tensor_copy_data_basic(void) {
    int dims[] = {3};
    Tensor *src = tensor_create(dims, 1);
    Tensor *dst = tensor_create(dims, 1);

    src->data[0] = 1.0f;
    src->data[1] = 2.0f;
    src->data[2] = 3.0f;

    const int result = tensor_copy_data(dst, src);

    TEST_ASSERT_EQUAL_INT(0, result);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 1.0f, dst->data[0]);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 2.0f, dst->data[1]);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 3.0f, dst->data[2]);

    tensor_free(src);
    tensor_free(dst);
}

void test_tensor_copy_data_size_mismatch(void) {
    int dims_a[] = {3};
    int dims_b[] = {5};
    Tensor *a = tensor_create(dims_a, 1);
    Tensor *b = tensor_create(dims_b, 1);

    const int result = tensor_copy_data(a, b);
    TEST_ASSERT_EQUAL_INT(-1, result);

    tensor_free(a);
    tensor_free(b);
}

void test_tensor_add_inplace_basic(void) {
    int dims[] = {4};
    Tensor *a = tensor_create(dims, 1);
    Tensor *b = tensor_create(dims, 1);

    tensor_fill(a, 3.0f);
    tensor_fill(b, 2.0f);

    const int result = tensor_add_inplace(a, b);

    TEST_ASSERT_EQUAL_INT(0, result);
    for (size_t i = 0; i < a->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 5.0f, a->data[i]);
    }
    for (size_t i = 0; i < b->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 2.0f, b->data[i]);
    }

    tensor_free(a);
    tensor_free(b);
}

void test_tensor_add_inplace_size_mismatch(void) {
    int dims_a[] = {3};
    int dims_b[] = {4};
    Tensor *a = tensor_create(dims_a, 1);
    Tensor *b = tensor_create(dims_b, 1);

    const int result = tensor_add_inplace(a, b);
    TEST_ASSERT_EQUAL_INT(-1, result);

    tensor_free(a);
    tensor_free(b);
}

void test_tensor_scale_basic(void) {
    int dims[] = {4};
    Tensor *t = tensor_create(dims, 1);
    tensor_fill(t, 3.0f);
    tensor_scale(t, 2.0f);

    for (size_t i = 0; i < t->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 6.0f, t->data[i]);
    }

    tensor_free(t);
}

void test_tensor_scale_by_zero(void) {
    int dims[] = {4};
    Tensor *t = tensor_create(dims, 1);
    tensor_fill(t, 99.0f);
    tensor_scale(t, 0.0f);

    for (size_t i = 0; i < t->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 0.0f, t->data[i]);
    }

    tensor_free(t);
}

void test_tensor_scale_negative(void) {
    int dims[] = {3};
    Tensor *t = tensor_create(dims, 1);
    tensor_fill(t, 4.0f);
    tensor_scale(t, -0.5f);

    for (size_t i = 0; i < t->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, -2.0f, t->data[i]);
    }

    tensor_free(t);
}

void test_tensor_clip_basic(void) {
    int dims[] = {5};
    Tensor *t = tensor_create(dims, 1);

    t->data[0] = -10.0f;
    t->data[1] =  -1.0f;
    t->data[2] =   0.5f;
    t->data[3] =   1.0f;
    t->data[4] =  10.0f;

    tensor_clip(t, -1.0f, 1.0f);

    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, -1.0f, t->data[0]);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, -1.0f, t->data[1]);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS,  0.5f, t->data[2]);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS,  1.0f, t->data[3]);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS,  1.0f, t->data[4]);

    tensor_free(t);
}

void test_tensor_sum_basic(void) {
    int dims[] = {4};
    Tensor *t = tensor_create(dims, 1);

    t->data[0] = 1.0f;
    t->data[1] = 2.0f;
    t->data[2] = 3.0f;
    t->data[3] = 4.0f;

    TEST_ASSERT_FLOAT_WITHIN(1e-4f, 10.0f, tensor_sum(t));

    tensor_free(t);
}

void test_tensor_sum_zeros(void) {
    int dims[] = {100};
    Tensor *t = tensor_create(dims, 1);
    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 0.0f, tensor_sum(t));
    tensor_free(t);
}

void test_tensor_max_basic(void) {
    int dims[] = {5};
    Tensor *t = tensor_create(dims, 1);

    t->data[0] =  1.0f;
    t->data[1] =  5.0f;
    t->data[2] = -3.0f;
    t->data[3] =  2.0f;
    t->data[4] =  4.0f;

    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, 5.0f, tensor_max(t));

    tensor_free(t);
}

void test_tensor_max_all_negative(void) {
    int dims[] = {3};
    Tensor *t = tensor_create(dims, 1);

    t->data[0] = -5.0f;
    t->data[1] = -1.0f;
    t->data[2] = -3.0f;

    TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, -1.0f, tensor_max(t));

    tensor_free(t);
}

void test_tensor_init_he_range(void) {
    int dims[] = {1000};
    Tensor *t = tensor_create(dims, 1);
    const int fan_in = 32;
    tensor_init_he(t, fan_in);

    const float expected_std = sqrtf(2.0f / (float)fan_in);
    const float limit = 5.0f * expected_std;

    for (size_t i = 0; i < t->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(limit, 0.0f, t->data[i]);
    }

    tensor_free(t);
}

void test_tensor_init_xavier_range(void) {
    int dims[] = {1000};
    Tensor *t = tensor_create(dims, 1);
    const int fan_in = 16;
    const int fan_out = 16;
    tensor_init_xavier(t, fan_in, fan_out);

    const float limit = sqrtf(6.0f / (float)(fan_in + fan_out));

    for (size_t i = 0; i < t->size; i++) {
        TEST_ASSERT_GREATER_OR_EQUAL(-limit - FLOAT_EPS, t->data[i]);
        TEST_ASSERT_LESS_OR_EQUAL(limit + FLOAT_EPS, t->data[i]);
    }

    tensor_free(t);
}

void test_tensor_init_uniform_range(void) {
    int dims[] = {500};
    Tensor *t = tensor_create(dims, 1);
    tensor_init_random_uniform(t, -1.0f, 1.0f);

    for (size_t i = 0; i < t->size; i++) {
        TEST_ASSERT_GREATER_OR_EQUAL(-1.0f - FLOAT_EPS, t->data[i]);
        TEST_ASSERT_LESS_OR_EQUAL(1.0f + FLOAT_EPS, t->data[i]);
    }

    tensor_free(t);
}

void test_tensor_save_load_roundtrip(void) {
    int dims[] = {2, 3};
    Tensor *original = tensor_create(dims, 2);

    original->data[0] = 1.1f;
    original->data[1] = 2.2f;
    original->data[2] = 3.3f;
    original->data[3] = 4.4f;
    original->data[4] = 5.5f;
    original->data[5] = 6.6f;

    FILE *f = fopen("test_roundtrip.bin", "wb");
    TEST_ASSERT_NOT_NULL_MESSAGE(f, "Nie mozna otworzyc pliku do zapisu");
    const int save_result = tensor_save(original, f);
    fclose(f);
    TEST_ASSERT_EQUAL_INT(0, save_result);

    f = fopen("test_roundtrip.bin", "rb");
    TEST_ASSERT_NOT_NULL_MESSAGE(f, "Nie mozna otworzyc pliku do odczytu");
    Tensor *loaded = tensor_load(f);
    fclose(f);

    TEST_ASSERT_NOT_NULL(loaded);

    TEST_ASSERT_EQUAL_INT(original->ndim, loaded->ndim);
    TEST_ASSERT_EQUAL_size_t(original->size, loaded->size);
    for (int i = 0; i < original->ndim; i++) {
        TEST_ASSERT_EQUAL_INT(original->dims[i], loaded->dims[i]);
    }

    for (size_t i = 0; i < original->size; i++) {
        TEST_ASSERT_FLOAT_WITHIN(FLOAT_EPS, original->data[i], loaded->data[i]);
    }

    tensor_free(original);
    tensor_free(loaded);
}

int main(void) {
    UNITY_BEGIN();

    RUN_TEST(test_tensor_create_4d);
    RUN_TEST(test_tensor_create_1d);
    RUN_TEST(test_tensor_create_zeroed);
    RUN_TEST(test_tensor_create_null_dims);
    RUN_TEST(test_tensor_create_like);

    RUN_TEST(test_tensor_fill_positive);
    RUN_TEST(test_tensor_fill_zero);
    RUN_TEST(test_tensor_fill_negative);

    RUN_TEST(test_tensor_at4_read_write);
    RUN_TEST(test_tensor_at2_read_write);
    RUN_TEST(test_tensor_at1_read_write);

    RUN_TEST(test_tensor_copy_data_basic);
    RUN_TEST(test_tensor_copy_data_size_mismatch);

    RUN_TEST(test_tensor_add_inplace_basic);
    RUN_TEST(test_tensor_add_inplace_size_mismatch);

    RUN_TEST(test_tensor_scale_basic);
    RUN_TEST(test_tensor_scale_by_zero);
    RUN_TEST(test_tensor_scale_negative);

    RUN_TEST(test_tensor_clip_basic);

    RUN_TEST(test_tensor_sum_basic);
    RUN_TEST(test_tensor_sum_zeros);
    RUN_TEST(test_tensor_max_basic);
    RUN_TEST(test_tensor_max_all_negative);

    RUN_TEST(test_tensor_init_he_range);
    RUN_TEST(test_tensor_init_xavier_range);
    RUN_TEST(test_tensor_init_uniform_range);

    RUN_TEST(test_tensor_save_load_roundtrip);

    return UNITY_END();
}