#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>

// Slide 38 — Off-Chip LOCAL Memory (Slow, 1-thread scope, physically in off-chip DRAM):
// A per-thread private array (localBuf[64]) indexed dynamically at runtime cannot stay
// in SM registers, so CUDA spills it to off-chip Local Memory in GPU DRAM.

__global__ void localMemKernel(const float *A, float *B, int n, int runtimeStride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float localBuf[64]; // Per-thread private array spilled to off-chip Local Memory

        float val = A[i];
        for (int step = 0; step < 64; step++) {
            val = val * 1.001f + 1.0f;
            int writeIdx = (step * runtimeStride) & 63; // Runtime index forces Local Memory
            localBuf[writeIdx] = val;
        }

        float sum = 0.0f;
        for (int step = 0; step < 64; step++) {
            int readIdx = (step * runtimeStride + 1) & 63;
            sum += localBuf[readIdx];
        }
        B[i] = sum;
    }
}

int main() {
    int n = 1000000;
    float *A, *B;

    cudaMallocManaged(&A, n * sizeof(float));
    cudaMallocManaged(&B, n * sizeof(float));

    for (int i = 0; i < n; i++) {
        A[i] = 1.0f;
    }

    // runtimeStride = 5 (odd -> visits all 64 slots cleanly, unknown at compile time)
    localMemKernel<<<3907, 256>>>(A, B, n, 5);
    cudaDeviceSynchronize();

    auto start = std::chrono::high_resolution_clock::now();
    localMemKernel<<<3907, 256>>>(A, B, n, 5);
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("Memory Space: Local Memory (Off-Chip DRAM, Slow, 1-thread scope)\n");
    printf("B[0] = %.2f, B[last] = %.2f\n", B[0], B[n - 1]);
    printf("GPU time: %f ms\n", ms);

    cudaFree(A);
    cudaFree(B);
    return 0;
}
