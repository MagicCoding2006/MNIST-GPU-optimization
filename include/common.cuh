#ifndef COMMON_CUH
#define COMMON_CUH

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Tile size for shared-memory tiled matmuls. 16x16 = 256 threads/block,
// which divides evenly into the warp size and keeps shared-memory usage low
// enough to allow several resident blocks per SM (good occupancy).
#define TILE 16

// Wrap every CUDA runtime call so failures are caught at the call site instead
// of silently corrupting later results. The course stresses checking errors.
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _err = (call);                                            \
        if (_err != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(_err));                                \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// Check the most recent kernel launch (launches are async and don't return an
// error directly).
#define CUDA_CHECK_KERNEL()                                                   \
    do {                                                                      \
        cudaError_t _err = cudaGetLastError();                                \
        if (_err != cudaSuccess) {                                            \
            fprintf(stderr, "Kernel launch error %s:%d: %s\n", __FILE__,      \
                    __LINE__, cudaGetErrorString(_err));                      \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

#endif // COMMON_CUH
