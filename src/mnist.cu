#include "mnist.h"

#include <cstdio>
#include <cstdlib>

// IDX files store their header integers in big-endian byte order.
static uint32_t read_be_u32(FILE* f) {
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) {
        fprintf(stderr, "mnist: unexpected EOF reading header\n");
        exit(EXIT_FAILURE);
    }
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) |
           ((uint32_t)b[2] << 8) | (uint32_t)b[3];
}

static FILE* open_or_die(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr,
                "mnist: cannot open '%s'.\n"
                "Run ./download_mnist.sh first to fetch the dataset.\n",
                path);
        exit(EXIT_FAILURE);
    }
    return f;
}

Dataset mnist_load(const char* image_path, const char* label_path) {
    FILE* fimg = open_or_die(image_path);
    FILE* flab = open_or_die(label_path);

    uint32_t img_magic = read_be_u32(fimg);
    uint32_t n_images  = read_be_u32(fimg);
    uint32_t rows      = read_be_u32(fimg);
    uint32_t cols      = read_be_u32(fimg);
    if (img_magic != 0x00000803) {
        fprintf(stderr, "mnist: bad image magic 0x%08x in %s\n", img_magic,
                image_path);
        exit(EXIT_FAILURE);
    }

    uint32_t lab_magic = read_be_u32(flab);
    uint32_t n_labels  = read_be_u32(flab);
    if (lab_magic != 0x00000801 || n_labels != n_images) {
        fprintf(stderr, "mnist: label/image count mismatch in %s\n",
                label_path);
        exit(EXIT_FAILURE);
    }

    Dataset d;
    d.n = (int)n_images;
    d.dim = (int)(rows * cols);
    d.images = (float*)malloc((size_t)d.n * d.dim * sizeof(float));
    d.labels = (int*)malloc((size_t)d.n * sizeof(int));

    // Read raw uint8 pixels and rescale to [0,1].
    unsigned char* raw =
        (unsigned char*)malloc((size_t)d.n * d.dim * sizeof(unsigned char));
    if (fread(raw, 1, (size_t)d.n * d.dim, fimg) != (size_t)d.n * d.dim) {
        fprintf(stderr, "mnist: truncated image data\n");
        exit(EXIT_FAILURE);
    }
    for (size_t i = 0; i < (size_t)d.n * d.dim; ++i)
        d.images[i] = raw[i] / 255.0f;
    free(raw);

    unsigned char* labs =
        (unsigned char*)malloc((size_t)d.n * sizeof(unsigned char));
    if (fread(labs, 1, (size_t)d.n, flab) != (size_t)d.n) {
        fprintf(stderr, "mnist: truncated label data\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < d.n; ++i) d.labels[i] = (int)labs[i];
    free(labs);

    fclose(fimg);
    fclose(flab);
    printf("Loaded %d samples (%dx%d) from %s\n", d.n, (int)rows, (int)cols,
           image_path);
    return d;
}

void mnist_free(Dataset* d) {
    free(d->images);
    free(d->labels);
    d->images = nullptr;
    d->labels = nullptr;
    d->n = 0;
}
