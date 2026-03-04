#ifndef ACTIVATION_H
#define ACTIVATION_H

#include "tensor/tensor.h"


void relu_forward(Tensor *x);

void relu_backward(const Tensor *x, Tensor *grad_output);

void softmax_forward(Tensor *x);

int softmax_backward(const Tensor *softmax_out, const Tensor *grad_output, Tensor *grad_input);

void activation_forward(Tensor *x, const char *name);

#endif