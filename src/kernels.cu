#include "common.cuh"
#include "kernels.cuh"

// out = relu?(in @ W + bias). Classic 2D shared-memory tiled GEMM: each block
// computes a TILE x TILE patch of the output and streams the K dimension (IN)
// through shared memory in TILE-wide chunks, so each global element is loaded
// once per block instead of once per output it feeds -> much less bandwidth.
__global__ void linear_forward_tiled(const float* in, const float* W,
                                     const float* bias, float* out,
                                     int M, int IN, int OUT, int apply_relu) {
    __shared__ float in_s[TILE][TILE];
    __shared__ float W_s[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;  // sample index   [0, M)
    int col = blockIdx.x * TILE + threadIdx.x;  // output feature [0, OUT)

    float acc = 0.0f;
    int n_tiles = (IN + TILE - 1) / TILE;
    for (int t = 0; t < n_tiles; ++t) {
        int in_col = t * TILE + threadIdx.x;    // column of `in`  / row of `W`
        int w_row  = t * TILE + threadIdx.y;

        // Coalesced loads: threads with consecutive threadIdx.x read
        // consecutive addresses of `in` and `W`.
        in_s[threadIdx.y][threadIdx.x] =
            (row < M && in_col < IN) ? in[row * IN + in_col] : 0.0f;
        W_s[threadIdx.y][threadIdx.x] =
            (w_row < IN && col < OUT) ? W[w_row * OUT + col] : 0.0f;

        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += in_s[threadIdx.y][k] * W_s[k][threadIdx.x];
        __syncthreads();
    }

    if (row < M && col < OUT) {
        acc += bias[col];
        if (apply_relu) acc = fmaxf(acc, 0.0f);
        out[row * OUT + col] = acc;
    }
}

// C = A^T @ B, contracting over R:  C[i][j] = sum_r A[r][i] * B[r][j].
// Tiled over R. A is read transposed, but consecutive threadIdx.x still maps to
// consecutive output rows i, so A[r*IN + i] stays coalesced across the warp.
__global__ void matmul_AT_B(const float* A, const float* B, float* C,
                            int IN, int OUT, int R) {
    __shared__ float A_s[TILE][TILE];
    __shared__ float B_s[TILE][TILE];

    int i = blockIdx.y * TILE + threadIdx.y;  // output row    [0, IN)
    int j = blockIdx.x * TILE + threadIdx.x;  // output col    [0, OUT)

    float acc = 0.0f;
    int n_tiles = (R + TILE - 1) / TILE;
    for (int t = 0; t < n_tiles; ++t) {
        int rA = t * TILE + threadIdx.x;   // contraction index for A load
        int rB = t * TILE + threadIdx.y;   // contraction index for B load

        // A_s[ty][tx] holds A[rA][i] where i = blockIdx.y*TILE + ty.
        A_s[threadIdx.y][threadIdx.x] =
            (i < IN && rA < R) ? A[rA * IN + i] : 0.0f;
        B_s[threadIdx.y][threadIdx.x] =
            (j < OUT && rB < R) ? B[rB * OUT + j] : 0.0f;

        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += A_s[threadIdx.y][k] * B_s[k][threadIdx.x];
        __syncthreads();
    }

    if (i < IN && j < OUT) C[i * OUT + j] = acc;
}

// C = A @ W^T, contracting over OUT:  C[b][i] = sum_o A[b][o] * W[i][o].
// W is read transposed; the W_s load maps consecutive threadIdx.x to
// consecutive output columns i (W[i*OUT + o]), so the warp stays coalesced.
__global__ void matmul_A_BT(const float* A, const float* W, float* C,
                            int M, int IN, int OUT) {
    __shared__ float A_s[TILE][TILE];
    __shared__ float W_s[TILE][TILE];

    int b = blockIdx.y * TILE + threadIdx.y;  // sample index [0, M)
    int i = blockIdx.x * TILE + threadIdx.x;  // input feature [0, IN)

    float acc = 0.0f;
    int n_tiles = (OUT + TILE - 1) / TILE;
    for (int t = 0; t < n_tiles; ++t) {
        int oA = t * TILE + threadIdx.x;   // contraction index for A
        int oW = t * TILE + threadIdx.y;   // contraction index for W

        A_s[threadIdx.y][threadIdx.x] =
            (b < M && oA < OUT) ? A[b * OUT + oA] : 0.0f;
        // W_s[ty][tx] holds W[i][oW] where i = blockIdx.x*TILE + tx.
        W_s[threadIdx.y][threadIdx.x] =
            (i < IN && oW < OUT) ? W[i * OUT + oW] : 0.0f;

        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += A_s[threadIdx.y][k] * W_s[k][threadIdx.x];
        __syncthreads();
    }

    if (b < M && i < IN) C[b * IN + i] = acc;
}

// db[j] = sum over batch of d_out[b][j]. One thread per output feature j,
// accumulating over the batch. OUT is small (256 / 10) so this is plenty.
__global__ void bias_backward(const float* d_out, float* db, int B, int OUT) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= OUT) return;
    float s = 0.0f;
    for (int b = 0; b < B; ++b) s += d_out[b * OUT + j];
    db[j] = s;
}

// dz = (preact > 0) ? da : 0   (elementwise ReLU backward)
__global__ void relu_backward(const float* da, const float* preact, float* dz,
                              int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dz[idx] = (preact[idx] > 0.0f) ? da[idx] : 0.0f;
}

// One thread per sample row: numerically stable softmax (subtract row max),
// then write the cross-entropy gradient w.r.t. the logits directly. The
// (p - onehot)/B form is the standard simplification of d(CE(softmax(z)))/dz,
// already averaged over the batch.
__global__ void softmax_xent(const float* logits, const int* labels,
                             float* d_logits, float* loss, int B, int OUT) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    const float* row = logits + b * OUT;
    float* drow = d_logits + b * OUT;

    float maxv = row[0];
    for (int j = 1; j < OUT; ++j) maxv = fmaxf(maxv, row[j]);

    float sum = 0.0f;
    for (int j = 0; j < OUT; ++j) sum += expf(row[j] - maxv);

    int label = labels[b];
    float inv_sum = 1.0f / sum;
    for (int j = 0; j < OUT; ++j) {
        float p = expf(row[j] - maxv) * inv_sum;
        float target = (j == label) ? 1.0f : 0.0f;
        drow[j] = (p - target) / (float)B;
    }
    float p_label = expf(row[label] - maxv) * inv_sum;
    loss[b] = -logf(fmaxf(p_label, 1e-12f));
}

// param -= lr * grad   (elementwise SGD update)
__global__ void sgd_update(float* param, const float* grad, float lr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) param[idx] -= lr * grad[idx];
}

// argmax over each row, atomically counting matches with the label.
__global__ void accuracy_kernel(const float* logits, const int* labels,
                                int* correct, int B, int OUT) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* row = logits + b * OUT;
    int best = 0;
    float bestv = row[0];
    for (int j = 1; j < OUT; ++j)
        if (row[j] > bestv) { bestv = row[j]; best = j; }
    if (best == labels[b]) atomicAdd(correct, 1);
}
