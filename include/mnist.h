#ifndef MNIST_H
#define MNIST_H

#include <cstdint>

// A set of MNIST images flattened to (n, 784) with pixels scaled to [0,1],
// plus int labels in [0,9]. Host-side storage.
struct Dataset {
    int n;            // number of samples
    int dim;          // 784
    float* images;    // host buffer, n*dim floats (owned)
    int*   labels;    // host buffer, n ints (owned)
};

// Load an IDX image file + IDX label file into a Dataset. Exits on failure.
Dataset mnist_load(const char* image_path, const char* label_path);

void mnist_free(Dataset* d);

#endif // MNIST_H
