# MNIST MLP in CUDA — Final Project

A from-scratch, GPU-accelerated 2-layer neural network that trains on MNIST
using only hand-written CUDA kernels (no cuBLAS, cuDNN, or PyTorch). This is the
capstone of the CUDA course: it pulls together the kernel-writing and
optimization concepts from modules 5–7 into one working training system.

```
X (B, 1, 28, 28)
  └─ Flatten ──────────────► (B, 784)
       └─ Linear(784, 256) + bias ─► (B, 256)
            └─ ReLU ──────────────► (B, 256)
                 └─ Linear(256, 10) + bias ─► (B, 10)   logits
                      └─ Softmax + CrossEntropy ─► loss
                           └─ Backprop (SGD) ─► weight updates
```

## Results (NVIDIA RTX 3050 Laptop, sm_86)

| Run                 | Test accuracy | Throughput      |
|---------------------|---------------|-----------------|
| 3 epochs, bs=64     | 96.5%         | ~180k img/s     |
| 10 epochs, bs=128   | 97.8%         | ~270k img/s     |

The forward + backward + update for the whole 60k-image training set runs in
~0.2–0.35 s per epoch.

## Quick start

```bash
./download_mnist.sh        # fetch the IDX files into ./data
make                       # builds build/train and build/selftest
make run-test              # verify kernels against a CPU reference
make run                   # train (3 epochs, batch 64, lr 0.1)
make run ARGS="10 128 0.2" # epochs, batch, lr
```

If your GPU is not Ampere, override the arch, e.g. `make ARCH=sm_75`.

## Layout

| File | Role |
|------|------|
| `include/common.cuh` | `TILE` size + `CUDA_CHECK` error macros |
| `include/kernels.cuh`, `src/kernels.cu` | all GPU kernels |
| `include/mlp.cuh`, `src/mlp.cu` | network state, forward/backward/update |
| `include/mnist.h`, `src/mnist.cu` | IDX dataset loader |
| `src/main.cu` | training loop, shuffling, timing, evaluation |
| `src/selftest.cu` | GPU-vs-CPU correctness check |

## How the course optimization concepts are applied

The course (modules 5–7) builds up matmul performance through a sequence of
techniques. Here is where each one lives in this project:

- **Shared-memory tiling** (module 7). Every matmul — the forward `Linear`
  layers and all three gradient matmuls — is tiled `TILE×TILE` in shared
  memory (`linear_forward_tiled`, `matmul_AT_B`, `matmul_A_BT` in
  [src/kernels.cu](src/kernels.cu)). Each input tile is loaded from global
  memory once per block and reused `TILE` times from on-chip shared memory,
  cutting global-memory traffic by roughly `TILE×`.

- **Memory coalescing** (modules 5 & 7). Launch geometry maps consecutive
  `threadIdx.x` to consecutive columns of the output and of every global load,
  so each warp issues coalesced 32-wide accesses. The two "transposed" gradient
  matmuls are written specifically so the transposed operand is still read
  coalesced (load comments in `matmul_AT_B` / `matmul_A_BT`).

- **Kernel fusion** (module 6, cuDNN section). `linear_forward_tiled` fuses the
  GEMM, the bias add, and the ReLU into a single kernel, so each activation is
  written to global memory exactly once instead of being re-read by separate
  bias/activation passes. `softmax_xent` fuses softmax with the cross-entropy
  gradient `(p − onehot)/B`, avoiding materializing the probability matrix just
  to read it back.

- **`#pragma unroll`** (module 7). The inner `TILE`-length accumulation loops
  are unrolled to expose more independent FMAs per iteration.

- **Occupancy-aware block size** (module 7). `TILE=16` → 256 threads/block, a
  multiple of the warp size with small shared-memory use, allowing several
  resident blocks per SM.

- **Numerically stable softmax** (standard practice). `softmax_xent` subtracts
  the row max before `expf` to avoid overflow.

- **CPU-reference verification** (module 5). The course's recommended workflow
  is to implement on CPU first and compare element-wise. `make run-test`
  rebuilds the entire forward + backward on the host and checks the logits and
  every gradient match the GPU to < 1e-4 (observed ~1e-7).

## The math (backprop)

With one-hot labels `y` and batch size `B`:

```
forward:   z1 = x·W1 + b1 ; a1 = relu(z1) ; z2 = a1·W2 + b2 ; p = softmax(z2)
output:    dz2 = (p − y) / B
layer 2:   dW2 = a1ᵀ·dz2 ;  db2 = Σ_b dz2
hidden:    da1 = dz2·W2ᵀ ;  dz1 = da1 ⊙ (z1 > 0)
layer 1:   dW1 = xᵀ·dz1 ;   db1 = Σ_b dz1
update:    W −= lr·dW ;      b −= lr·db
```

The three distinct matmul shapes (`A·B`, `Aᵀ·B`, `A·Bᵀ`) are exactly the three
tiled kernels in `src/kernels.cu`.

## Possible next steps

These map onto the rest of the course material if you want to push further:

- Swap the hand-written GEMM for **cuBLAS** (module 6) and compare TFLOPs.
- Add **vectorized (`float4`) loads** and **1D/2D block-tiling** (module 7) for
  a higher-throughput matmul.
- Overlap host→device batch copies with compute using **CUDA streams**
  (module 5) and pinned memory.
- Profile with **Nsight Compute** to confirm the kernels are memory-bandwidth
  bound, as the course predicts.
