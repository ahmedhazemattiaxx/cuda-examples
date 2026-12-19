#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>

#define TILE_SIZE 32

// Slides 46 & 47 — Matrix Multiplication WITHOUT Tiling (Global Memory Only):
// Every thread reads an entire row of A and column of B directly from slow off-chip Global DRAM.

__global__ void matMulNaive(const float *A, const float *B, float *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col]; // Repeated off-chip DRAM reads
        }
        C[row * N + col] = sum;
    }
}

int main() {
    int N = 2048; // 2048 x 2048 matrices (16 MB each -> exceeds 2 MB L2 cache)
    size_t bytes = (size_t)N * N * sizeof(float);

    float *A, *B, *C;
    cudaMallocManaged(&A, bytes);
    cudaMallocManaged(&B, bytes);
    cudaMallocManaged(&C, bytes);

    for (int i = 0; i < N * N; i++) {
        A[i] = 1.0f;
        B[i] = 2.0f;
    }

    dim3 threads(TILE_SIZE, TILE_SIZE);
    dim3 blocks((N + TILE_SIZE - 1) / TILE_SIZE, (N + TILE_SIZE - 1) / TILE_SIZE);

    // Warm-up so Unified Memory pages reside in GPU VRAM before timing
    matMulNaive<<<blocks, threads>>>(A, B, C, N);
    cudaDeviceSynchronize();

    auto start = std::chrono::high_resolution_clock::now();

    matMulNaive<<<blocks, threads>>>(A, B, C, N);
    cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("Matrix Multiplication (2048 x 2048): WITHOUT Tiling (Global Memory)\n");
    printf("C[0] = %.2f, C[last] = %.2f\n", C[0], C[N * N - 1]);
    printf("GPU time: %.3f ms\n", ms);

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    return 0;
}
