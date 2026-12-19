#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// Slide 38 — On-Chip SHARED Memory (Very fast, shared by all threads in a block):
// Threads load a block of data ONCE from slow Global DRAM into __shared__ memory,
// synchronize with __syncthreads(), and reuse neighboring elements on-chip.

__global__ void sharedMemStencil(const float *A, float *B, int n) {
    __shared__ float sdata[BLOCK_SIZE]; // On-chip shared memory inside the SM

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    // 1. Cooperative load from Global Memory into On-Chip Shared Memory
    sdata[tid] = (i < n) ? A[i] : 0.0f;
    __syncthreads(); // Wait until all 256 threads in the block finish loading

    // 2. Reuse neighboring values directly from fast Shared Memory
    if (i < n) {
        int left  = (tid > 0) ? (tid - 1) : tid;
        int right = (tid < BLOCK_SIZE - 1 && (i + 1) < n) ? (tid + 1) : tid;
        B[i] = (sdata[left] + sdata[tid] + sdata[right]) / 3.0f + 10.0f;
    }
}

int main() {
    int n = 1000000;
    float *A, *B;

    cudaMallocManaged(&A, n * sizeof(float));
    cudaMallocManaged(&B, n * sizeof(float));

    for (int i = 0; i < n; i++) {
        A[i] = 3.0f;
    }

    // Warm-up so Unified Memory pages reside in GPU VRAM
    sharedMemStencil<<<3907, BLOCK_SIZE>>>(A, B, n);
    cudaDeviceSynchronize();

    auto start = std::chrono::high_resolution_clock::now();
    sharedMemStencil<<<3907, BLOCK_SIZE>>>(A, B, n);
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("Memory Space: Shared Memory (On-Chip, Block scope with __syncthreads)\n");
    printf("B[0] = %.2f, B[last] = %.2f\n", B[0], B[n - 1]);
    printf("GPU time: %f ms\n", ms);

    cudaFree(A);
    cudaFree(B);
    return 0;
}
