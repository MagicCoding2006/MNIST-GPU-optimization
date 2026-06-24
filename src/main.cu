#include "common.cuh"
#include "mlp.cuh"
#include "mnist.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

// Hyper-parameters (overridable via argv: epochs batch lr)
struct Config {
    int epochs = 3;
    int batch = 64;
    float lr = 0.1f;
    int hidden = 256;
};

static const char* TRAIN_IMG = "data/train-images-idx3-ubyte";
static const char* TRAIN_LAB = "data/train-labels-idx1-ubyte";
static const char* TEST_IMG  = "data/t10k-images-idx3-ubyte";
static const char* TEST_LAB  = "data/t10k-labels-idx1-ubyte";

// Evaluate accuracy over an entire dataset in mini-batches.
static float evaluate(MLP* m, const Dataset& d, float* d_x, int* d_y,
                      int batch) {
    int correct = 0;
    for (int start = 0; start < d.n; start += batch) {
        int B = std::min(batch, d.n - start);
        CUDA_CHECK(cudaMemcpy(d_x, d.images + (size_t)start * d.dim,
                              (size_t)B * d.dim * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_y, d.labels + start, B * sizeof(int),
                              cudaMemcpyHostToDevice));
        correct += mlp_num_correct(m, d_x, d_y, B);
    }
    return 100.0f * correct / d.n;
}

int main(int argc, char** argv) {
    Config cfg;
    if (argc > 1) cfg.epochs = atoi(argv[1]);
    if (argc > 2) cfg.batch = atoi(argv[2]);
    if (argc > 3) cfg.lr = atof(argv[3]);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (sm_%d%d, %.1f GB)\n", prop.name, prop.major,
           prop.minor, prop.totalGlobalMem / 1e9);
    printf("Config: epochs=%d batch=%d lr=%.3f hidden=%d\n\n", cfg.epochs,
           cfg.batch, cfg.lr, cfg.hidden);

    Dataset train = mnist_load(TRAIN_IMG, TRAIN_LAB);
    Dataset test  = mnist_load(TEST_IMG, TEST_LAB);

    MLP m;
    mlp_init(&m, train.dim, cfg.hidden, 10, cfg.batch, 1234u);

    // Reusable device batch buffers.
    float* d_x;
    int* d_y;
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)cfg.batch * train.dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)cfg.batch * sizeof(int)));

    // Shuffle order, reused per epoch.
    std::vector<int> order(train.n);
    std::iota(order.begin(), order.end(), 0);
    unsigned int rng = 777u;
    auto rnd = [&rng]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };

    // Staging buffers for one shuffled batch on the host.
    std::vector<float> hx((size_t)cfg.batch * train.dim);
    std::vector<int> hy(cfg.batch);

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    printf("Initial test accuracy: %.2f%%\n\n",
           evaluate(&m, test, d_x, d_y, cfg.batch));

    int steps_per_epoch = train.n / cfg.batch;
    for (int epoch = 0; epoch < cfg.epochs; ++epoch) {
        // Fisher-Yates shuffle of the sample order.
        for (int i = train.n - 1; i > 0; --i) {
            int j = rnd() % (i + 1);
            std::swap(order[i], order[j]);
        }

        double running_loss = 0.0;
        CUDA_CHECK(cudaEventRecord(ev_start));
        for (int step = 0; step < steps_per_epoch; ++step) {
            int base = step * cfg.batch;
            // Gather a shuffled batch into contiguous host staging buffers.
            for (int b = 0; b < cfg.batch; ++b) {
                int idx = order[base + b];
                memcpy(&hx[(size_t)b * train.dim],
                       train.images + (size_t)idx * train.dim,
                       train.dim * sizeof(float));
                hy[b] = train.labels[idx];
            }
            CUDA_CHECK(cudaMemcpy(d_x, hx.data(),
                                  (size_t)cfg.batch * train.dim * sizeof(float),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_y, hy.data(), cfg.batch * sizeof(int),
                                  cudaMemcpyHostToDevice));

            mlp_forward(&m, d_x, cfg.batch);
            running_loss += mlp_loss_backward_output(&m, d_y, cfg.batch);
            mlp_backward(&m, d_x, cfg.batch);
            mlp_update(&m, cfg.lr);
        }
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));

        float test_acc = evaluate(&m, test, d_x, d_y, cfg.batch);
        double imgs = (double)steps_per_epoch * cfg.batch;
        printf("epoch %d/%d  loss=%.4f  test_acc=%.2f%%  "
               "train_time=%.1fms  (%.0f img/s)\n",
               epoch + 1, cfg.epochs, running_loss / steps_per_epoch,
               test_acc, ms, imgs / (ms / 1000.0));
    }

    printf("\nFinal test accuracy: %.2f%%\n",
           evaluate(&m, test, d_x, d_y, cfg.batch));

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaFree(d_x);
    cudaFree(d_y);
    mlp_free(&m);
    mnist_free(&train);
    mnist_free(&test);
    return 0;
}
