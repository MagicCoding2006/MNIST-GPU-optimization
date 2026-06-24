# Matmul benchmark

Device: NVIDIA GeForce RTX 3050 Laptop GPU (sm_86), CUDA cores fp32 peak depends on clocks
CPU baseline: naive single-threaded triple loop (-O3)
All GPU kernels use 16x16 thread blocks; results verified vs CPU.

## square 128  (M=128 N=128 K=128, 0.004 GFLOP)
method             time(ms)      GFLOP/s     vs CPU max rel.diff
CPU naive             2.078          2.0       1.0x      0.0e+00
GPU naive             0.016        254.4     126.0x      7.2e-07
GPU tiled             0.015        280.1     138.8x      7.2e-07
cuBLAS                0.012        340.4     168.6x      1.1e-06
  -> tiled vs naive GPU: 1.10x faster;  tiled vs CPU: 139x faster;  cuBLAS vs tiled: 1.22x

## square 256  (M=256 N=256 K=256, 0.034 GFLOP)
method             time(ms)      GFLOP/s     vs CPU max rel.diff
CPU naive            15.577          2.2       1.0x      0.0e+00
GPU naive             0.094        356.0     165.3x      1.2e-06
GPU tiled             0.073        458.8     213.0x      1.2e-06
cuBLAS                0.020       1638.4     760.6x      2.1e-06
  -> tiled vs naive GPU: 1.29x faster;  tiled vs CPU: 213x faster;  cuBLAS vs tiled: 3.57x

## square 512  (M=512 N=512 K=512, 0.268 GFLOP)
method             time(ms)      GFLOP/s     vs CPU max rel.diff
CPU naive           133.040          2.0       1.0x      0.0e+00
GPU naive             0.721        372.2     184.5x      1.8e-06
GPU tiled             0.547        490.6     243.1x      1.8e-06
cuBLAS                0.091       2960.1    1467.1x      3.5e-06
  -> tiled vs naive GPU: 1.32x faster;  tiled vs CPU: 243x faster;  cuBLAS vs tiled: 6.03x

## square 1024  (M=1024 N=1024 K=1024, 2.147 GFLOP)
method             time(ms)      GFLOP/s     vs CPU max rel.diff
CPU naive          2177.996          1.0       1.0x      0.0e+00
GPU naive             6.160        348.6     353.6x      3.0e-06
GPU tiled             4.493        478.0     484.8x      3.0e-06
cuBLAS                0.589       3643.2    3695.0x      7.5e-06
  -> tiled vs naive GPU: 1.37x faster;  tiled vs CPU: 485x faster;  cuBLAS vs tiled: 7.62x

## square 2048  (M=2048 N=2048 K=2048, 17.180 GFLOP)
method             time(ms)      GFLOP/s     vs CPU max rel.diff
CPU naive           skipped            -          -            -
GPU naive            50.397        340.9          -      0.0e+00
GPU tiled            37.482        458.4          -      0.0e+00
cuBLAS                5.496       3125.9          -      1.7e-05
  -> tiled vs naive GPU: 1.34x faster;  cuBLAS vs tiled: 6.82x

## mnist L1 (bs=64)  (M=64 N=256 K=784, 0.026 GFLOP)
method             time(ms)      GFLOP/s     vs CPU max rel.diff
CPU naive            13.689          1.9       1.0x      0.0e+00
GPU naive             0.064        403.8     215.2x      2.0e-06
GPU tiled             0.053        484.0     257.9x      2.0e-06
cuBLAS                0.077        332.3     177.1x      4.5e-06
  -> tiled vs naive GPU: 1.20x faster;  tiled vs CPU: 258x faster;  cuBLAS vs tiled: 0.69x

## mnist L2 (bs=64)  (M=64 N=10 K=256, 0.000 GFLOP)
method             time(ms)      GFLOP/s     vs CPU max rel.diff
CPU naive             0.188          1.7       1.0x      0.0e+00
GPU naive             0.030         11.0       6.3x      8.2e-07
GPU tiled             0.034          9.8       5.6x      8.2e-07
cuBLAS                0.012         26.6      15.3x      1.3e-06
  -> tiled vs naive GPU: 0.88x faster;  tiled vs CPU: 6x faster;  cuBLAS vs tiled: 2.73x

## mnist L1 (bs=256)  (M=256 N=256 K=784, 0.103 GFLOP)
method             time(ms)      GFLOP/s     vs CPU max rel.diff
CPU naive            57.836          1.8       1.0x      0.0e+00
GPU naive             0.219        469.7     264.4x      2.3e-06
GPU tiled             0.175        586.1     329.9x      2.3e-06
cuBLAS                0.044       2355.7    1325.8x      5.0e-06
  -> tiled vs naive GPU: 1.25x faster;  tiled vs CPU: 330x faster;  cuBLAS vs tiled: 4.02x

