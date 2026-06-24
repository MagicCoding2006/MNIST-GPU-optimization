#include "common.cuh"
#include "kernels.cuh"
#include "mlp.cuh"

#include <cmath>
#include <cstdlib>
#include <vector>

// Launch geometry helpers.
static dim3 tiled_grid(int cols, int rows) {
    return dim3((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
}
static const dim3 BLOCK2D(TILE, TILE);

// He-style initialisation: weights ~ N(0, sqrt(2 / fan_in)), biases = 0.
// Done on the host with a simple Box-Muller draw, then copied to the device.
static void init_layer(float* d_W, float* d_b, int fan_in, int fan_out,
                       unsigned int& state) {
    std::vector<float> hW((size_t)fan_in * fan_out);
    std::vector<float> hb(fan_out, 0.0f);
    float std = sqrtf(2.0f / (float)fan_in);

    auto next = [&state]() {
        // xorshift32 -> uniform in (0,1)
        state ^= state << 13; state ^= state >> 17; state ^= state << 5;
        return (state & 0xFFFFFF) / (float)0x1000000 + 1e-7f;
    };
    for (size_t i = 0; i < hW.size(); ++i) {
        float u1 = next(), u2 = next();
        float g = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);  // N(0,1)
        hW[i] = g * std;
    }
    CUDA_CHECK(cudaMemcpy(d_W, hW.data(), hW.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, hb.data(), hb.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
}

void mlp_init(MLP* m, int in_dim, int hidden, int out_dim, int max_batch,
              unsigned int seed) {
    m->in_dim = in_dim;
    m->hidden = hidden;
    m->out_dim = out_dim;
    m->max_batch = max_batch;

    CUDA_CHECK(cudaMalloc(&m->W1, (size_t)in_dim * hidden * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m->b1, hidden * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m->W2, (size_t)hidden * out_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m->b2, out_dim * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&m->dW1, (size_t)in_dim * hidden * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m->db1, hidden * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m->dW2, (size_t)hidden * out_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m->db2, out_dim * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&m->z1, (size_t)max_batch * hidden * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m->a1, (size_t)max_batch * hidden * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m->z2, (size_t)max_batch * out_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m->dz2, (size_t)max_batch * out_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m->da1, (size_t)max_batch * hidden * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m->dz1, (size_t)max_batch * hidden * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&m->loss, (size_t)max_batch * sizeof(float)));

    unsigned int state = seed ? seed : 1u;
    init_layer(m->W1, m->b1, in_dim, hidden, state);
    init_layer(m->W2, m->b2, hidden, out_dim, state);
}

void mlp_free(MLP* m) {
    cudaFree(m->W1); cudaFree(m->b1); cudaFree(m->W2); cudaFree(m->b2);
    cudaFree(m->dW1); cudaFree(m->db1); cudaFree(m->dW2); cudaFree(m->db2);
    cudaFree(m->z1); cudaFree(m->a1); cudaFree(m->z2);
    cudaFree(m->dz2); cudaFree(m->da1); cudaFree(m->dz1); cudaFree(m->loss);
}

void mlp_forward(MLP* m, const float* x_dev, int B) {
    // Layer 1: a1 = ReLU(x @ W1 + b1). Fused matmul + bias + ReLU.
    linear_forward_tiled<<<tiled_grid(m->hidden, B), BLOCK2D>>>(
        x_dev, m->W1, m->b1, m->a1, B, m->in_dim, m->hidden, /*relu=*/1);
    CUDA_CHECK_KERNEL();

    // We also need z1 (pre-activation) for the backward pass, but since ReLU's
    // derivative only depends on the sign and a1 = max(z1,0) preserves the sign
    // information (a1>0 iff z1>0), we use a1 itself as the mask source below.

    // Layer 2: z2 = a1 @ W2 + b2   (no activation; logits feed softmax)
    linear_forward_tiled<<<tiled_grid(m->out_dim, B), BLOCK2D>>>(
        m->a1, m->W2, m->b2, m->z2, B, m->hidden, m->out_dim, /*relu=*/0);
    CUDA_CHECK_KERNEL();
}

float mlp_loss_backward_output(MLP* m, const int* labels_dev, int B) {
    int threads = 256;
    int blocks = (B + threads - 1) / threads;
    softmax_xent<<<blocks, threads>>>(m->z2, labels_dev, m->dz2, m->loss,
                                      B, m->out_dim);
    CUDA_CHECK_KERNEL();

    // Reduce the per-sample loss on the host (B floats is trivial to copy).
    std::vector<float> hloss(B);
    CUDA_CHECK(cudaMemcpy(hloss.data(), m->loss, B * sizeof(float),
                          cudaMemcpyDeviceToHost));
    double s = 0.0;
    for (int i = 0; i < B; ++i) s += hloss[i];
    return (float)(s / B);
}

void mlp_backward(MLP* m, const float* x_dev, int B) {
    // dW2 = a1^T @ dz2     (hidden, out)
    matmul_AT_B<<<tiled_grid(m->out_dim, m->hidden), BLOCK2D>>>(
        m->a1, m->dz2, m->dW2, m->hidden, m->out_dim, B);
    CUDA_CHECK_KERNEL();

    // db2 = sum_b dz2
    bias_backward<<<(m->out_dim + 255) / 256, 256>>>(m->dz2, m->db2, B,
                                                     m->out_dim);
    CUDA_CHECK_KERNEL();

    // da1 = dz2 @ W2^T     (B, hidden)
    matmul_A_BT<<<tiled_grid(m->hidden, B), BLOCK2D>>>(
        m->dz2, m->W2, m->da1, B, m->hidden, m->out_dim);
    CUDA_CHECK_KERNEL();

    // dz1 = da1 * (a1 > 0)   -- a1 carries ReLU's sign mask
    int n = B * m->hidden;
    relu_backward<<<(n + 255) / 256, 256>>>(m->da1, m->a1, m->dz1, n);
    CUDA_CHECK_KERNEL();

    // dW1 = x^T @ dz1      (in, hidden)
    matmul_AT_B<<<tiled_grid(m->hidden, m->in_dim), BLOCK2D>>>(
        x_dev, m->dz1, m->dW1, m->in_dim, m->hidden, B);
    CUDA_CHECK_KERNEL();

    // db1 = sum_b dz1
    bias_backward<<<(m->hidden + 255) / 256, 256>>>(m->dz1, m->db1, B,
                                                    m->hidden);
    CUDA_CHECK_KERNEL();
}

void mlp_update(MLP* m, float lr) {
    int n1 = m->in_dim * m->hidden;
    int n2 = m->hidden * m->out_dim;
    sgd_update<<<(n1 + 255) / 256, 256>>>(m->W1, m->dW1, lr, n1);
    sgd_update<<<(m->hidden + 255) / 256, 256>>>(m->b1, m->db1, lr, m->hidden);
    sgd_update<<<(n2 + 255) / 256, 256>>>(m->W2, m->dW2, lr, n2);
    sgd_update<<<(m->out_dim + 255) / 256, 256>>>(m->b2, m->db2, lr, m->out_dim);
    CUDA_CHECK_KERNEL();
}

int mlp_num_correct(MLP* m, const float* x_dev, const int* labels_dev, int B) {
    mlp_forward(m, x_dev, B);
    int* d_correct;
    CUDA_CHECK(cudaMalloc(&d_correct, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_correct, 0, sizeof(int)));
    int threads = 256;
    accuracy_kernel<<<(B + threads - 1) / threads, threads>>>(
        m->z2, labels_dev, d_correct, B, m->out_dim);
    CUDA_CHECK_KERNEL();
    int h_correct = 0;
    CUDA_CHECK(cudaMemcpy(&h_correct, d_correct, sizeof(int),
                          cudaMemcpyDeviceToHost));
    cudaFree(d_correct);
    return h_correct;
}
