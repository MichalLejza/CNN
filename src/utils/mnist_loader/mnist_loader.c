#include "mnist_loader.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>


static unsigned int read_uint32_be(FILE *f) {
    unsigned char bytes[4];
    if (fread(bytes, 1, 4, f) != 4) return 0;
    return ((unsigned int)bytes[0] << 24) |
           ((unsigned int)bytes[1] << 16) |
           ((unsigned int)bytes[2] <<  8) |
           ((unsigned int)bytes[3]);
}


static Tensor* load_images(const char *path, int *out_count) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[mnist] Błąd: nie można otworzyć '%s'\n", path);
        return NULL;
    }

    unsigned int magic = read_uint32_be(f);
    if (magic != MNIST_IMAGE_MAGIC) {
        fprintf(stderr, "[mnist] Błąd: nieprawidłowy magic number w '%s' "
                "(oczekiwano 0x%08X, otrzymano 0x%08X)\n",
                path, MNIST_IMAGE_MAGIC, magic);
        fclose(f);
        return NULL;
    }

    unsigned int num_images = read_uint32_be(f);
    unsigned int num_rows   = read_uint32_be(f);
    unsigned int num_cols   = read_uint32_be(f);

    printf("[mnist] Wczytuję obrazy: %u próbek, %ux%u pikseli\n",
           num_images, num_rows, num_cols);

    if (num_rows != MNIST_IMAGE_ROWS || num_cols != MNIST_IMAGE_COLS) {
        fprintf(stderr, "[mnist] Ostrzeżenie: nieoczekiwany rozmiar obrazu %ux%u\n",
                num_rows, num_cols);
    }

    /* Alokujemy tensor (N, 1, H, W) */
    int dims[] = {(int)num_images, 1, (int)num_rows, (int)num_cols};
    Tensor *images = tensor_create(dims, 4);
    if (!images) {
        fclose(f);
        return NULL;
    }

    /* Wczytujemy piksele po jednym bajcie i normalizujemy do [0, 1] */
    unsigned char pixel;
    for (unsigned int i = 0; i < num_images * num_rows * num_cols; i++) {
        if (fread(&pixel, 1, 1, f) != 1) {
            fprintf(stderr, "[mnist] Błąd: nieoczekiwany koniec pliku obrazów\n");
            tensor_free(images);
            fclose(f);
            return NULL;
        }
        images->data[i] = (float)pixel / 255.0f;
    }

    fclose(f);
    *out_count = (int)num_images;
    return images;
}

/*
 * load_labels — wczytuje plik z etykietami MNIST.
 * Zwraca tablicę N etykiet (liczby 0–9).
 */
static int* load_labels(const char *path, int expected_count) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[mnist] Błąd: nie można otworzyć '%s'\n", path);
        return NULL;
    }

    /* Nagłówek pliku etykiet */
    unsigned int magic      = read_uint32_be(f);
    unsigned int num_labels = read_uint32_be(f);

    if (magic != MNIST_LABEL_MAGIC) {
        fprintf(stderr, "[mnist] Błąd: nieprawidłowy magic number w '%s' "
                "(oczekiwano 0x%08X, otrzymano 0x%08X)\n",
                path, MNIST_LABEL_MAGIC, magic);
        fclose(f);
        return NULL;
    }

    printf("[mnist] Wczytuję etykiety: %u sztuk\n", num_labels);

    if ((int)num_labels != expected_count) {
        fprintf(stderr, "[mnist] Błąd: liczba etykiet (%u) != liczba obrazów (%d)\n",
                num_labels, expected_count);
        fclose(f);
        return NULL;
    }

    /* Alokujemy tablicę etykiet */
    int *labels = (int*)malloc(num_labels * sizeof(int));
    if (!labels) {
        fprintf(stderr, "[mnist] Błąd: brak pamięci na etykiety\n");
        fclose(f);
        return NULL;
    }

    /* Wczytujemy etykiety — każda to 1 bajt (wartość 0–9) */
    unsigned char label;
    for (unsigned int i = 0; i < num_labels; i++) {
        if (fread(&label, 1, 1, f) != 1) {
            fprintf(stderr, "[mnist] Błąd: nieoczekiwany koniec pliku etykiet\n");
            free(labels);
            fclose(f);
            return NULL;
        }
        labels[i] = (int)label;
    }

    fclose(f);
    return labels;
}

/* =============================================================================
 * API PUBLICZNE
 * ========================================================================== */

MnistDataset* mnist_load(const char *images_path, const char *labels_path) {
    if (!images_path || !labels_path) {
        fprintf(stderr, "[mnist_load] Błąd: NULL ścieżka\n");
        return NULL;
    }

    MnistDataset *dataset = (MnistDataset*)calloc(1, sizeof(MnistDataset));
    if (!dataset) {
        fprintf(stderr, "[mnist_load] Błąd: brak pamięci\n");
        return NULL;
    }

    /* Wczytaj obrazy */
    dataset->images = load_images(images_path, &dataset->count);
    if (!dataset->images) {
        free(dataset);
        return NULL;
    }

    /* Wczytaj etykiety */
    dataset->labels = load_labels(labels_path, dataset->count);
    if (!dataset->labels) {
        tensor_free(dataset->images);
        free(dataset);
        return NULL;
    }

    return dataset;
}

void mnist_free(MnistDataset *dataset) {
    if (!dataset) return;
    tensor_free(dataset->images);
    free(dataset->labels);
    free(dataset);
}

void mnist_print_info(const MnistDataset *dataset, const char *name) {
    if (!dataset) {
        printf("[mnist] NULL dataset\n");
        return;
    }
    printf("[%s] %d próbek | obrazy: (%d, 1, %d, %d) | etykiety: [0–9]\n",
           name ? name : "mnist",
           dataset->count,
           dataset->count,
           MNIST_IMAGE_ROWS,
           MNIST_IMAGE_COLS);
}

void mnist_print_ascii(const MnistDataset *dataset, int index) {
    if (!dataset || index < 0 || index >= dataset->count) {
        fprintf(stderr, "[mnist_print_ascii] Błąd: nieprawidłowy indeks %d\n", index);
        return;
    }

    int label = dataset->labels[index];
    printf("\n[Obraz #%d — etykieta: %d]\n", index, label);

    /*
     * Skala szarości ASCII od ciemnego do jasnego:
     * Każdy znak reprezentuje przedział jasności 0.0–1.0.
     * Im jaśniejszy piksel, tym "gęstszy" znak.
     */
    const char *shades = " .:-=+*#%@";
    int num_shades = 10;

    for (int row = 0; row < MNIST_IMAGE_ROWS; row++) {
        for (int col = 0; col < MNIST_IMAGE_COLS; col++) {
            float pixel = TENSOR_AT4(dataset->images, index, 0, row, col);

            /* Mapujemy wartość [0,1] na indeks w tablicy znaków */
            int shade_idx = (int)(pixel * (num_shades - 1));
            if (shade_idx < 0)            shade_idx = 0;
            if (shade_idx >= num_shades)  shade_idx = num_shades - 1;

            /* Każdy piksel wypisujemy dwa razy — obrazy ASCII są wąskie */
            char c = shades[shade_idx];
            printf("%c%c", c, c);
        }
        printf("\n");
    }
    printf("\n");
}

int mnist_get_batch(const MnistDataset *dataset,
                    int start_idx, int batch_size,
                    Tensor *batch_images, int *batch_labels) {
    if (!dataset || !batch_images || !batch_labels) {
        fprintf(stderr, "[mnist_get_batch] Błąd: NULL wskaźnik\n");
        return 0;
    }

    int actual_size = batch_size;
    if (start_idx + batch_size > dataset->count) {
        actual_size = dataset->count - start_idx;
    }
    if (actual_size <= 0) return 0;

    int H = MNIST_IMAGE_ROWS;
    int W = MNIST_IMAGE_COLS;
    int pixels_per_image = H * W;

    for (int i = 0; i < actual_size; i++) {
        int src_idx = start_idx + i;

        float *src = &dataset->images->data[src_idx * pixels_per_image];
        float *dst = &batch_images->data[i * pixels_per_image];
        memcpy(dst, src, pixels_per_image * sizeof(float));

        batch_labels[i] = dataset->labels[src_idx];
    }

    return actual_size;
}

void mnist_shuffle(MnistDataset *dataset) {
    if (!dataset || dataset->count <= 1) return;

    int N = dataset->count;
    int pixels_per_image = MNIST_IMAGE_ROWS * MNIST_IMAGE_COLS;

    float *tmp_image = (float*)malloc(pixels_per_image * sizeof(float));
    if (!tmp_image) {
        fprintf(stderr, "[mnist_shuffle] Błąd: brak pamięci na bufor tymczasowy\n");
        return;
    }

    for (int i = N - 1; i > 0; i--) {
        int j = rand() % (i + 1);

        float *img_i = &dataset->images->data[i * pixels_per_image];
        float *img_j = &dataset->images->data[j * pixels_per_image];
        memcpy(tmp_image, img_i, pixels_per_image * sizeof(float));
        memcpy(img_i,     img_j, pixels_per_image * sizeof(float));
        memcpy(img_j, tmp_image, pixels_per_image * sizeof(float));

        int tmp_label      = dataset->labels[i];
        dataset->labels[i] = dataset->labels[j];
        dataset->labels[j] = tmp_label;
    }

    free(tmp_image);
}