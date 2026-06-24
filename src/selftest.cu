#include "common.cuh"
#include "mlp.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Correctness self-test. The course recommends writing the same computation on
// the CPU and checking the GPU matches element-wise. We build a tiny MLP, run
// the GPU forward+backward, and compare the logits and every parameter
// gradient against a from-scratch CPU reference.

static float max_abs_diff(const std::vector<float>& a,
                          const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

int main() {
    const int IN = 8, H = 6, OUT = 4, B = 5;

    MLP m;
    mlp_init(&m, IN, H, OUT, B, 42u);

    // Pull the GPU-initialised weights down so the CPU uses identical params.
    std::vector<float> W1(IN * H), b1(H), W2(H * OUT), b2(OUT);
    CUDA_CHECK(cudaMemcpy(W1.data(), m.W1, W1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b1.data(), m.b1, b1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(W2.data(), m.W2, W2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b2.data(), m.b2, b2.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Deterministic pseudo-random input and labels.
    std::vector<float> x(B * IN);
    std::vector<int> y(B);
    unsigned int s = 99u;
    auto nrand = [&s]() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return (s & 0xFFFF) / 32768.0f - 1.0f; };
    for (auto& v : x) v = nrand();
    for (int b = 0; b < B; ++b) y[b] = (s >> 3) % OUT, s = s * 1664525u + 1013904223u;

    float* d_x; int* d_y;
    CUDA_CHECK(cudaMalloc(&d_x, x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, y.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y.data(), y.size() * sizeof(int), cudaMemcpyHostToDevice));

    // GPU pass.
    mlp_forward(&m, d_x, B);
    std::vector<float> gpu_z2(B * OUT);
    CUDA_CHECK(cudaMemcpy(gpu_z2.data(), m.z2, gpu_z2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    mlp_loss_backward_output(&m, d_y, B);
    mlp_backward(&m, d_x, B);

    std::vector<float> g_dW1(IN * H), g_db1(H), g_dW2(H * OUT), g_db2(OUT);
    CUDA_CHECK(cudaMemcpy(g_dW1.data(), m.dW1, g_dW1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_db1.data(), m.db1, g_db1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dW2.data(), m.dW2, g_dW2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_db2.data(), m.db2, g_db2.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // CPU reference.
    std::vector<float> z1(B * H), a1(B * H), z2(B * OUT);
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < H; ++h) {
            float acc = b1[h];
            for (int i = 0; i < IN; ++i) acc += x[b * IN + i] * W1[i * H + h];
            z1[b * H + h] = acc;
            a1[b * H + h] = fmaxf(acc, 0.0f);
        }
    for (int b = 0; b < B; ++b)
        for (int o = 0; o < OUT; ++o) {
            float acc = b2[o];
            for (int h = 0; h < H; ++h) acc += a1[b * H + h] * W2[h * OUT + o];
            z2[b * OUT + o] = acc;
        }

    std::vector<float> dz2(B * OUT);
    for (int b = 0; b < B; ++b) {
        float mx = z2[b * OUT];
        for (int o = 1; o < OUT; ++o) mx = fmaxf(mx, z2[b * OUT + o]);
        float sum = 0.0f;
        for (int o = 0; o < OUT; ++o) sum += expf(z2[b * OUT + o] - mx);
        for (int o = 0; o < OUT; ++o) {
            float p = expf(z2[b * OUT + o] - mx) / sum;
            dz2[b * OUT + o] = (p - (o == y[b] ? 1.0f : 0.0f)) / B;
        }
    }
    std::vector<float> dW2(H * OUT, 0), db2(OUT, 0), da1(B * H, 0), dz1(B * H, 0),
        dW1(IN * H, 0), db1(H, 0);
    for (int h = 0; h < H; ++h)
        for (int o = 0; o < OUT; ++o) {
            float acc = 0;
            for (int b = 0; b < B; ++b) acc += a1[b * H + h] * dz2[b * OUT + o];
            dW2[h * OUT + o] = acc;
        }
    for (int o = 0; o < OUT; ++o)
        for (int b = 0; b < B; ++b) db2[o] += dz2[b * OUT + o];
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < H; ++h) {
            float acc = 0;
            for (int o = 0; o < OUT; ++o) acc += dz2[b * OUT + o] * W2[h * OUT + o];
            da1[b * H + h] = acc;
            dz1[b * H + h] = (z1[b * H + h] > 0.0f) ? acc : 0.0f;
        }
    for (int i = 0; i < IN; ++i)
        for (int h = 0; h < H; ++h) {
            float acc = 0;
            for (int b = 0; b < B; ++b) acc += x[b * IN + i] * dz1[b * H + h];
            dW1[i * H + h] = acc;
        }
    for (int h = 0; h < H; ++h)
        for (int b = 0; b < B; ++b) db1[h] += dz1[b * H + h];

    // Compare.
    struct Check { const char* name; float diff; };
    Check checks[] = {
        {"logits z2", max_abs_diff(gpu_z2, z2)},
        {"dW1",       max_abs_diff(g_dW1, dW1)},
        {"db1",       max_abs_diff(g_db1, db1)},
        {"dW2",       max_abs_diff(g_dW2, dW2)},
        {"db2",       max_abs_diff(g_db2, db2)},
    };
    const float tol = 1e-4f;
    bool ok = true;
    printf("GPU vs CPU reference (tol=%.0e):\n", tol);
    for (auto& c : checks) {
        bool pass = c.diff < tol;
        ok &= pass;
        printf("  %-10s max|diff| = %.3e  [%s]\n", c.name, c.diff,
               pass ? "PASS" : "FAIL");
    }

    cudaFree(d_x); cudaFree(d_y);
    mlp_free(&m);
    printf("\n%s\n", ok ? "ALL CHECKS PASSED" : "SELF-TEST FAILED");
    return ok ? 0 : 1;
}
