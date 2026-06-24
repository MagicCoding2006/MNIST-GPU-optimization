#ifndef KERNELS_CUH
#define KERNELS_CUH

// GPU kernels for the MLP. Every matmul is shared-memory tiled to cut global
// memory traffic, and the launch geometry keeps consecutive threads touching
// consecutive addresses (coalesced access). See README for how each course
// optimization concept maps onto these kernels.

// out = relu_optional(in @ W + bias)
//   in:   (M, IN)     row-major
//   W:    (IN, OUT)   row-major
//   bias: (OUT,)
//   out:  (M, OUT)
// Fuses the matmul, bias add, and ReLU into one kernel (kernel fusion) so the
// (M, OUT) activation is written to global memory exactly once.
__global__ void linear_forward_tiled(const float* in, const float* W,
                                     const float* bias, float* out,
                                     int M, int IN, int OUT, int apply_relu);

// C = A^T @ B    -- used for weight gradients dW = input^T @ d_output
//   A: (R, IN)   B: (R, OUT)   C: (IN, OUT)    R is the contraction dim (batch)
__global__ void matmul_AT_B(const float* A, const float* B, float* C,
                            int IN, int OUT, int R);

// C = A @ W^T    -- used to backprop into activations: d_in = d_out @ W^T
//   A: (M, OUT)  W: (IN, OUT)  C: (M, IN)       OUT is the contraction dim
__global__ void matmul_A_BT(const float* A, const float* W, float* C,
                            int M, int IN, int OUT);

// db[j] = sum_b d_out[b, j]      bias gradient (reduction over the batch)
__global__ void bias_backward(const float* d_out, float* db, int B, int OUT);

// dz[i] = (preact[i] > 0) ? da[i] : 0     ReLU backward (elementwise)
__global__ void relu_backward(const float* da, const float* preact, float* dz,
                              int n);

// Fused softmax + cross-entropy. For each row (sample):
//   probs <- softmax(logits) is implied; we write the gradient directly:
//   d_logits[b, j] = (softmax(logits)[b, j] - onehot(label)[b, j]) / B
//   loss[b]        = -log(softmax(logits)[b, label[b]])
// Doing softmax and its gradient together avoids materialising the full
// probability matrix just to read it back.
__global__ void softmax_xent(const float* logits, const int* labels,
                             float* d_logits, float* loss, int B, int OUT);

// param[i] -= lr * grad[i]      SGD update (elementwise)
__global__ void sgd_update(float* param, const float* grad, float lr, int n);

// Counts correct predictions (argmax over each row == label) into *correct.
__global__ void accuracy_kernel(const float* logits, const int* labels,
                                int* correct, int B, int OUT);

#endif // KERNELS_CUH
