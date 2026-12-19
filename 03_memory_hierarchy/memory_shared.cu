#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__global__ void sharedMemStencil(const float *A, float *B, int n) {
    __shared__ float sdata[BLOCK_SIZE];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    sdata[tid] = (i < n) ? A[i] : 0.0f;
    __syncthreads();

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
