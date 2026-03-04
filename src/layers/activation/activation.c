#include "activation.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>


void relu_forward(Tensor *x) {
    assert(x && x->data && "relu_forward: tensor nie może być NULL");

    for (size_t i = 0; i < x->size; i++) {
        if (x->data[i] < 0.0f) {
            x->data[i] = 0.0f;
        }
    }
}

void relu_backward(const Tensor *x, Tensor *grad_output) {
    assert(x && x->data           && "relu_backward: x nie może być NULL");
    assert(grad_output && grad_output->data && "relu_backward: grad nie może być NULL");
    assert(x->size == grad_output->size    && "relu_backward: rozmiary muszą być równe");

    for (size_t i = 0; i < x->size; i++)
        if (x->data[i] <= 0.0f)
            grad_output->data[i] = 0.0f;
}

void softmax_forward(Tensor *x) {
    assert(x && x->data && "softmax_forward: tensor nie może być NULL");
    assert(x->ndim == 2  && "softmax_forward: oczekiwano tensora 2D (batch, classes)");

    int batch_size  = x->dims[0];
    int num_classes = x->dims[1];

    for (int b = 0; b < batch_size; b++) {
        float *row = &x->data[b * num_classes];

        float max_val = row[0];
        for (int i = 1; i < num_classes; i++)
            if (row[i] > max_val) max_val = row[i];

        float sum = 0.0f;
        for (int i = 0; i < num_classes; i++) {
            row[i] = expf(row[i] - max_val);
            sum += row[i];
        }

        for (int i = 0; i < num_classes; i++)
            row[i] /= sum;
    }
}

int softmax_backward(const Tensor *softmax_out, const Tensor *grad_output, Tensor *grad_input) {
    if (!softmax_out || !grad_output || !grad_input) {
        fprintf(stderr, "[softmax_backward] Błąd: NULL wskaźnik\n");
        return -1;
    }
    if (softmax_out->ndim != 2 || grad_output->ndim != 2 || grad_input->ndim != 2) {
        fprintf(stderr, "[softmax_backward] Błąd: wszystkie tensory muszą być 2D\n");
        return -1;
    }
    if (softmax_out->size != grad_output->size ||
        softmax_out->size != grad_input->size) {
        fprintf(stderr, "[softmax_backward] Błąd: niezgodne rozmiary tensorów\n");
        return -1;
    }

    int batch_size  = softmax_out->dims[0];
    int num_classes = softmax_out->dims[1];

    for (int b = 0; b < batch_size; b++) {
        const float *s = &softmax_out->data[b * num_classes];
        const float *dout = &grad_output->data[b * num_classes];
        float *din  = &grad_input->data[b * num_classes];

        float dot = 0.0f;
        for (int j = 0; j < num_classes; j++)
            dot += dout[j] * s[j];

        for (int i = 0; i < num_classes; i++)
            din[i] = s[i] * (dout[i] - dot);
    }

    return 0;
}

void activation_forward(Tensor *x, const char *name) {
    if (!name || strcmp(name, "none") == 0) return;

    if (strcmp(name, "relu") == 0) {
        relu_forward(x);
        return;
    }

    if (strcmp(name, "softmax") == 0) {
        softmax_forward(x);
        return;
    }

    fprintf(stderr, "[activation_forward] Ostrzeżenie: nieznana aktywacja '%s'\n", name);
}