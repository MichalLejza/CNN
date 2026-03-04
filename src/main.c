#include "utils/mnist_loader/mnist_loader.h"

int main(void) {
    MnistDataset *train = mnist_load(
        "../data/train-images.idx3-ubyte",
        "../data/train-labels.idx1-ubyte"
    );
    if (!train) return 1;

    mnist_print_info(train, "train");
    mnist_print_ascii(train, 0);   /* pierwszy obraz */
    mnist_print_ascii(train, 7);   /* losowy obraz   */

    mnist_free(train);
    return 0;
}