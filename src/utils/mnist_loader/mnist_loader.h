#ifndef MNIST_LOADER_H
#define MNIST_LOADER_H

#include "tensor/tensor.h"


#define MNIST_IMAGE_MAGIC  0x00000803
#define MNIST_LABEL_MAGIC  0x00000801
#define MNIST_IMAGE_ROWS   28
#define MNIST_IMAGE_COLS   28
#define MNIST_NUM_CLASSES  10


typedef struct {
    Tensor *images;
    int *labels;
    int count;
} MnistDataset;


MnistDataset* mnist_load(const char *images_path, const char *labels_path);

void mnist_free(MnistDataset *dataset);

void mnist_print_info(const MnistDataset *dataset, const char *name);

void mnist_print_ascii(const MnistDataset *dataset, int index);

int mnist_get_batch(const MnistDataset *dataset, int start_idx, int batch_size, Tensor *batch_images, int *batch_labels);

void mnist_shuffle(MnistDataset *dataset);

#endif